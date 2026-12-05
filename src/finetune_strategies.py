"""
Estratégias de Ajuste Fino (Fine-Tuning) para estudo de ablação (Bloco B):

1. `const_lr`: Ajuste fino completo com taxa de aprendizado constante (`1e-4`), sem scheduler.
2. `cosine_warmup`: Ajuste fino completo com warmup linear (10% dos passos) seguido de
   decaimento cosseno (`CosineAnnealingLR` / lambda), com LR diferenciada entre backbone e cabeça.
3. `lp_ft_or_llrd`:
   - `lp_ft` (padrão para `lp_ft_or_llrd`): Linear Probe nas primeiras `lp_epochs` épocas
     (backbone congelado para alinhar a cabeça linear sem distorcer representações pré-treinadas,
     Kumar et al., ICLR 2022) seguido de descongelamento completo com cosine warmup.
   - `llrd`: Layer-Wise Learning Rate Decay, atribuindo LRs menores às camadas iniciais e
     maiores às camadas profundas e cabeça de classificação.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.models import MedicalVisionClassifier


def _split_weight_decay(
    params: List[nn.Parameter],
    lr: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Separa parâmetros sem decay (bias e LayerNorm/BatchNorm 1D) dos demais."""
    decay, no_decay = [], []
    for p in params:
        if not p.requires_grad:
            continue
        if p.ndim <= 1:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.10,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """Cria scheduler com warmup linear + decaimento cosseno por passo de otimização."""
    total_steps = max(1, total_steps)
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 10 else 0

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


def configure_optimizer_and_scheduler(
    model: MedicalVisionClassifier,
    mode: str,
    strategy: str,
    cfg: Dict[str, Any],
    steps_per_epoch: int,
    total_epochs: int,
) -> Tuple[torch.optim.Optimizer, Optional[LambdaLR], int]:
    """
    Configura otimizador AdamW, scheduler e eventual época de descongelamento (`unfreeze_epoch`).

    Returns:
        (optimizer, scheduler, unfreeze_epoch):
        `unfreeze_epoch > 0` indica modo LP-FT, onde o backbone inicia congelado e é
        descongelado ao atingir `unfreeze_epoch`.
    """
    tr_cfg = cfg["training"]
    wd = float(tr_cfg["weight_decay"])
    warmup_ratio = float(tr_cfg["warmup_ratio"])
    min_lr_ratio = float(tr_cfg["min_lr"]) / float(tr_cfg["lr_backbone"])
    total_steps = max(1, steps_per_epoch * total_epochs)

    mode = mode.lower().strip()
    strategy = strategy.lower().strip()

    # Modo frozen: apenas cabeça linear treinável
    if mode == "frozen":
        model.set_backbone_trainable(False)
        head_params = list(model.head.parameters())
        param_groups = _split_weight_decay(head_params, lr=float(tr_cfg["lr_head_frozen"]), weight_decay=wd)
        optimizer = AdamW(param_groups)
        scheduler = build_cosine_warmup_scheduler(optimizer, total_steps, warmup_ratio, min_lr_ratio)
        return optimizer, scheduler, -1

    # Estratégia 1: Full Fine-Tuning com LR Constante
    if strategy == "const_lr":
        model.set_backbone_trainable(True)
        all_params = list(model.backbone.parameters()) + list(model.head.parameters())
        param_groups = _split_weight_decay(all_params, lr=float(tr_cfg["lr_const"]), weight_decay=wd)
        optimizer = AdamW(param_groups)
        return optimizer, None, -1

    # Estratégia 2: Full Fine-Tuning + Warmup Linear + Cosine Annealing
    if strategy == "cosine_warmup":
        model.set_backbone_trainable(True)
        param_groups = []
        param_groups.extend(
            _split_weight_decay(
                list(model.backbone.parameters()), lr=float(tr_cfg["lr_backbone"]), weight_decay=wd
            )
        )
        param_groups.extend(
            _split_weight_decay(
                list(model.head.parameters()), lr=float(tr_cfg["lr_head"]), weight_decay=wd
            )
        )
        optimizer = AdamW(param_groups)
        scheduler = build_cosine_warmup_scheduler(optimizer, total_steps, warmup_ratio, min_lr_ratio)
        return optimizer, scheduler, -1

    # Estratégia 3a: LP-FT (Linear Probe nas primeiras `lp_epochs`, depois Full Fine-Tuning)
    if strategy in {"lp_ft_or_llrd", "lp_ft"}:
        lp_epochs = min(int(tr_cfg.get("lp_epochs", 3)), max(1, total_epochs - 1))
        model.set_backbone_trainable(False)
        param_groups = _split_weight_decay(
            list(model.head.parameters()), lr=float(tr_cfg["lr_head_frozen"]), weight_decay=wd
        )
        optimizer = AdamW(param_groups)
        lp_steps = max(1, steps_per_epoch * lp_epochs)
        scheduler = build_cosine_warmup_scheduler(optimizer, lp_steps, warmup_ratio=0.1, min_lr_ratio=0.1)
        return optimizer, scheduler, lp_epochs

    # Estratégia 3b: Layer-Wise LR Decay (LLRD)
    if strategy == "llrd":
        model.set_backbone_trainable(True)
        layer_groups = model.get_backbone_layer_groups()
        decay_factor = float(tr_cfg.get("llrd_decay", 0.75))
        base_lr = float(tr_cfg["lr_backbone"])
        n_layers = len(layer_groups)

        param_groups = []
        for idx, g_params in enumerate(layer_groups):
            depth_from_top = (n_layers - 1) - idx
            layer_lr = base_lr * (decay_factor ** depth_from_top)
            param_groups.extend(_split_weight_decay(g_params, lr=layer_lr, weight_decay=wd))

        param_groups.extend(
            _split_weight_decay(
                list(model.head.parameters()), lr=float(tr_cfg["lr_head"]), weight_decay=wd
            )
        )
        optimizer = AdamW(param_groups)
        scheduler = build_cosine_warmup_scheduler(optimizer, total_steps, warmup_ratio, min_lr_ratio)
        return optimizer, scheduler, -1

    raise ValueError(
        f"Estratégia desconhecida: '{strategy}'. "
        "Use 'const_lr', 'cosine_warmup', 'lp_ft_or_llrd', 'lp_ft' ou 'llrd'."
    )


def transition_lp_to_ft(
    model: MedicalVisionClassifier,
    cfg: Dict[str, Any],
    steps_per_epoch: int,
    remaining_epochs: int,
) -> Tuple[torch.optim.Optimizer, LambdaLR]:
    """Descongela o backbone na transição LP -> FT e cria novo otimizador/scheduler cosseno."""
    tr_cfg = cfg["training"]
    wd = float(tr_cfg["weight_decay"])
    model.set_backbone_trainable(True)

    param_groups = []
    param_groups.extend(
        _split_weight_decay(
            list(model.backbone.parameters()), lr=float(tr_cfg["lr_backbone"]), weight_decay=wd
        )
    )
    param_groups.extend(
        _split_weight_decay(
            list(model.head.parameters()), lr=float(tr_cfg["lr_head"]) * 0.5, weight_decay=wd
        )
    )
    optimizer = AdamW(param_groups)
    rem_steps = max(1, steps_per_epoch * max(1, remaining_epochs))
    min_lr_ratio = float(tr_cfg["min_lr"]) / float(tr_cfg["lr_backbone"])
    scheduler = build_cosine_warmup_scheduler(
        optimizer, rem_steps, warmup_ratio=float(tr_cfg["warmup_ratio"]), min_lr_ratio=min_lr_ratio
    )
    return optimizer, scheduler
