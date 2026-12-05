"""
Wrappers unificados de modelos pré-treinados para classificação de radiografias de tórax (CXR).

Modelos obrigatórios suportados:
1. `convnext_tiny` (CNN supervisionada ImageNet via `timm`)
2. `swin_tiny_patch4_window7_224` (ViT hierárquico supervisionado ImageNet via `timm`)
3. `vit_base_patch14_dinov2` (ViT auto-supervisionado DINOv2 via `timm`, com interpolação
   de positional embeddings para a resolução de entrada)
4. `rad_dino` (`microsoft/rad-dino` via Hugging Face `transformers`, ViT treinado com
   DINOv2 exclusivamente em radiografias de tórax).

NOTA CIENTÍFICA (RAD-DINO):
O `microsoft/rad-dino` (Pérez-García et al., Nature Machine Intelligence 2025) foi
pré-treinado com aprendizado auto-supervisionado em 5 coortes públicas de CXR, incluindo
NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest e VinDr-CXR. Embora o pré-treino seja
não-supervisionado (sem rótulos de COVID-19), caso o dataset avaliado derive de NIH
ChestX-ray14 ou PadChest, deve-se documentar essa potencial sobreposição de domínio/imagens
não-rotuladas como limitação metodológica no artigo.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import timm
import torch
import torch.nn as nn
from transformers import AutoModel

logger = logging.getLogger(__name__)


class MedicalVisionClassifier(nn.Module):
    """
    Wrapper unificado backbone + cabeça linear/dropout para CNNs e ViTs médicos.
    Permite alternar facilmente entre modo `frozen` (linear probe) e `finetune`,
    além de expor grupos de camadas ordenados para Layer-Wise LR Decay (LLRD).
    """

    def __init__(
        self,
        model_key: str,
        num_classes: int,
        cfg: Dict[str, Any],
        mode: str = "finetune",
    ) -> None:
        super().__init__()
        self.model_key = model_key
        self.num_classes = num_classes
        self.mode = mode.lower().strip()

        model_cfg = cfg["models"][model_key]
        backbone_name = model_cfg["backbone"]
        source = model_cfg["source"]
        pretrained = bool(model_cfg.get("pretrained", True))
        drop_rate = float(model_cfg.get("drop_rate", 0.2))
        image_size = int(cfg["data"]["image_size"])

        self.source = source
        self.backbone_name = backbone_name

        if source == "timm":
            create_kwargs: Dict[str, Any] = {
                "pretrained": pretrained,
                "num_classes": 0,  # Retorna apenas representação pooled
            }
            if "dinov2" in model_key or "dinov2" in backbone_name:
                dinov2_size = int(cfg["data"].get("dinov2_image_size", image_size))
                create_kwargs["img_size"] = dinov2_size
                create_kwargs["dynamic_img_size"] = True

            try:
                self.backbone = timm.create_model(backbone_name, **create_kwargs)
            except TypeError:
                create_kwargs.pop("dynamic_img_size", None)
                try:
                    self.backbone = timm.create_model(backbone_name, **create_kwargs)
                except TypeError:
                    create_kwargs.pop("img_size", None)
                    self.backbone = timm.create_model(backbone_name, **create_kwargs)

            embed_dim = int(self.backbone.num_features)

        elif source == "huggingface":
            if not pretrained:
                from transformers import AutoConfig

                hf_cfg = AutoConfig.from_pretrained(backbone_name)
                self.backbone = AutoModel.from_config(hf_cfg)
            else:
                self.backbone = AutoModel.from_pretrained(backbone_name)
            embed_dim = int(self.backbone.config.hidden_size)
        else:
            raise ValueError(f"Fonte de modelo não suportada: {source}")

        self.embed_dim = embed_dim
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(p=drop_rate),
            nn.Linear(embed_dim, num_classes),
        )

        if self.mode == "frozen":
            self.set_backbone_trainable(False)
        elif self.mode == "finetune":
            self.set_backbone_trainable(True)
        else:
            raise ValueError(f"Modo inválido: '{mode}'. Use 'frozen' ou 'finetune'.")

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Congela ou descongela todos os parâmetros do backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = trainable

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extrai vetor de características (B, D) do backbone."""
        if self.source == "timm":
            return self.backbone(x)
        # Hugging Face RAD-DINO (Dinov2Model): suporta interpolação posicional dinâmica
        try:
            outputs = self.backbone(pixel_values=x, interpolate_pos_encoding=True)
        except TypeError:
            outputs = self.backbone(pixel_values=x)

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        # Token [CLS] + média dos patches (padrão DINOv2 para classificação)
        last_hidden = outputs.last_hidden_state
        return last_hidden[:, 0, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(x)
        return self.head(feats)

    def get_backbone_layer_groups(self) -> List[List[nn.Parameter]]:
        """
        Retorna parâmetros do backbone agrupados por profundidade (do mais raso ao mais profundo)
        para suportar Layer-Wise Learning Rate Decay (LLRD) de forma uniforme.
        """
        groups: List[List[nn.Parameter]] = []

        if self.source == "huggingface":
            # Dinov2Model: embeddings -> encoder.layer[0..N-1] -> layernorm
            if hasattr(self.backbone, "embeddings"):
                groups.append(list(self.backbone.embeddings.parameters()))
            if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
                for layer in self.backbone.encoder.layer:
                    groups.append(list(layer.parameters()))
            if hasattr(self.backbone, "layernorm"):
                groups.append(list(self.backbone.layernorm.parameters()))
        elif "convnext" in self.model_key:
            if hasattr(self.backbone, "stem"):
                groups.append(list(self.backbone.stem.parameters()))
            if hasattr(self.backbone, "stages"):
                for stage in self.backbone.stages:
                    groups.append(list(stage.parameters()))
            if hasattr(self.backbone, "norm_pre"):
                groups.append(list(self.backbone.norm_pre.parameters()))
            if hasattr(self.backbone, "head"):
                groups.append(list(self.backbone.head.parameters()))
        elif "swin" in self.model_key:
            if hasattr(self.backbone, "patch_embed"):
                groups.append(list(self.backbone.patch_embed.parameters()))
            if hasattr(self.backbone, "layers"):
                for layer in self.backbone.layers:
                    groups.append(list(layer.parameters()))
            if hasattr(self.backbone, "norm"):
                groups.append(list(self.backbone.norm.parameters()))
        elif "dinov2" in self.model_key or "vit" in self.model_key:
            if hasattr(self.backbone, "patch_embed"):
                groups.append(list(self.backbone.patch_embed.parameters()))
            if hasattr(self.backbone, "blocks"):
                for block in self.backbone.blocks:
                    groups.append(list(block.parameters()))
            if hasattr(self.backbone, "norm"):
                groups.append(list(self.backbone.norm.parameters()))

        # Fallback: captura quaisquer parâmetros restantes não incluídos
        covered = {id(p) for g in groups for p in g}
        remaining = [p for p in self.backbone.parameters() if id(p) not in covered]
        if remaining:
            groups.append(remaining)

        return [g for g in groups if len(g) > 0]


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Retorna (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def build_model(
    model_key: str,
    num_classes: int,
    cfg: Dict[str, Any],
    mode: str = "finetune",
) -> MedicalVisionClassifier:
    """Fábrica principal de modelos."""
    if model_key not in cfg["models"]:
        raise ValueError(
            f"Modelo '{model_key}' não configurado. Opções: {list(cfg['models'].keys())}"
        )
    model = MedicalVisionClassifier(
        model_key=model_key,
        num_classes=num_classes,
        cfg=cfg,
        mode=mode,
    )
    total_p, train_p = count_parameters(model)
    logger.info(
        "Modelo '%s' (%s) inicializado: %d parâmetros totais | %d treináveis.",
        model_key,
        mode,
        total_p,
        train_p,
    )
    return model
