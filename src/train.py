"""
Loop principal de treino e inferência com rigor experimental para GPU T4 / P100:
- Automatic Mixed Precision (FP16 AMP)
- Ponderamento de classes na CrossEntropyLoss
- Early stopping monitorando ROC-AUC na validação
- Salvamento incremental de checkpoints (`best.pt`, `last.pt`)
- Seleção de limiar ótimo (Youden's J) exclusivamente na validação
- Logs estruturados de hardware, parâmetros e tempo por época
- Exportação padronizada de predições `.parquet`
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from src.augmentations import build_transforms, generate_augmentation_grid
from src.dataset import build_dataloaders, discover_and_prepare_dataset, load_config
from src.finetune_strategies import configure_optimizer_and_scheduler, transition_lp_to_ft
from src.models import build_model, count_parameters

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Fixa seeds para reprodutibilidade máxima em PyTorch, NumPy e Python."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_roc_auc_safe(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Calcula ROC-AUC binária ou multiclasse (OVR macro) com proteção a classes ausentes."""
    num_classes = probs.shape[1]
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return 0.5
    if num_classes == 2:
        return float(roc_auc_score(y_true, probs[:, 1]))
    try:
        return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        return 0.5


def compute_youden_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Seleciona limiar ótimo na validação maximizando Youden's J = Sensibilidade + Especificidade - 1."""
    if probs.shape[1] != 2 or len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, probs[:, 1])
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    thr = float(thresholds[best_idx])
    if not np.isfinite(thr):
        return 0.5
    return float(np.clip(thr, 0.01, 0.99))


def _make_grad_scaler(use_amp: bool) -> Any:
    """Cria GradScaler compatível com PyTorch 2.1–2.5+."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def _autocast_ctx(use_amp: bool) -> Any:
    """Context manager autocast compatível com PyTorch 2.1–2.5+."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, str]]]:
    """Executa inferência em um DataLoader e retorna (y_true, probs, metas)."""
    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_metas: List[Dict[str, str]] = []

    for batch in loader:
        if len(batch) == 3:
            imgs, labels, meta = batch
            batch_size = len(labels)
            for i in range(batch_size):
                all_metas.append({k: str(meta[k][i]) for k in meta})
        else:
            imgs, labels = batch

        imgs = imgs.to(device, non_blocking=True)
        with _autocast_ctx(use_amp):
            logits = model(imgs)
            probs = torch.softmax(logits.float(), dim=1)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_labels), np.vstack(all_probs), all_metas


def train_and_evaluate(
    exp: str,
    model_key: str,
    mode: str,
    strategy: str,
    aug: str,
    seed: int,
    cfg: Dict[str, Any],
    data_dir: Optional[str] = None,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Executa treino completo, validação, early stopping e exportação de artefatos para uma seed."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["use_amp"]) and device.type == "cuda"

    df, idx_to_label, data_summary = discover_and_prepare_dataset(cfg, data_dir_override=data_dir)
    num_classes = len(idx_to_label)

    # Gera augmentation_grid.png uma vez se ainda não existir
    output_dir = Path(cfg["project"]["output_dir"])
    aug_grid_path = output_dir / "figures" / "augmentation_grid.png"
    if not aug_grid_path.exists():
        sample_imgs = df[df["split"] == "train"]["filepath"].head(3).tolist()
        if sample_imgs:
            generate_augmentation_grid(
                sample_imgs,
                output_path=aug_grid_path,
                image_size=int(cfg["data"]["image_size"]),
                seed=42,
            )

    img_size = int(cfg["data"]["image_size"])
    if "dinov2" in model_key:
        img_size = int(cfg["data"].get("dinov2_image_size", img_size))
    mean = tuple(cfg["data"]["mean"])
    std = tuple(cfg["data"]["std"])

    train_tfm = build_transforms(aug, image_size=img_size, mean=mean, std=std, to_tensor=True)
    eval_tfm = build_transforms("eval", image_size=img_size, mean=mean, std=std, to_tensor=True)

    batch_size = int(batch_size_override or cfg["training"]["batch_size"])
    loaders = build_dataloaders(
        df,
        train_transform=train_tfm,
        eval_transform=eval_tfm,
        batch_size=batch_size,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=bool(cfg["data"]["pin_memory"]) and device.type == "cuda",
    )

    train_loader = loaders["train"]
    val_loader = loaders["val"]
    eval_split = data_summary["eval_split"]
    eval_loader = loaders.get("test", val_loader) if eval_split == "test" else val_loader

    model = build_model(model_key=model_key, num_classes=num_classes, cfg=cfg, mode=mode).to(device)
    total_params, trainable_params_init = count_parameters(model)

    # Pesos de classe balanceados (inverso da frequência no treino)
    class_weights_tensor = None
    if bool(cfg["training"].get("use_class_weights", True)):
        y_tr = df[df["split"] == "train"]["label"].values
        counts = np.bincount(y_tr, minlength=num_classes).astype(np.float32)
        counts = np.maximum(counts, 1.0)
        weights = counts.sum() / (num_classes * counts)
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=float(cfg["training"].get("label_smoothing", 0.0)),
    )

    total_epochs = int(epochs_override or cfg["training"]["epochs"])
    grad_accum = int(cfg["training"].get("grad_accum_steps", 1))
    steps_per_epoch = max(1, len(train_loader) // grad_accum)

    optimizer, scheduler, unfreeze_epoch = configure_optimizer_and_scheduler(
        model=model,
        mode=mode,
        strategy=strategy,
        cfg=cfg,
        steps_per_epoch=steps_per_epoch,
        total_epochs=total_epochs,
    )
    scaler = _make_grad_scaler(use_amp)

    run_id = f"{exp}_{model_key}_{mode}_{strategy}_{aug}_seed{seed}"
    ckpt_dir = output_dir / "checkpoints" / run_id
    logs_dir = output_dir / "logs"
    pred_dir = output_dir / "predictions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    best_val_auc = -1.0
    best_epoch = -1
    best_threshold = 0.5
    patience = int(cfg["training"]["early_stopping_patience"])
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []
    epoch_times: List[float] = []

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    logger.info("Iniciando run '%s' em %s (AMP=%s)...", run_id, gpu_name, use_amp)

    for epoch in range(1, total_epochs + 1):
        # Transição LP -> FT se aplicável
        if unfreeze_epoch > 0 and epoch == unfreeze_epoch + 1:
            logger.info("[%s] Época %d: Transição LP -> FT (descongelando backbone).", run_id, epoch)
            optimizer, scheduler = transition_lp_to_ft(
                model=model,
                cfg=cfg,
                steps_per_epoch=steps_per_epoch,
                remaining_epochs=total_epochs - epoch + 1,
            )

        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"{run_id} [Ep {epoch}/{total_epochs}]", leave=False)
        for step, (imgs, labels) in enumerate(pbar, start=1):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with _autocast_ctx(use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels) / grad_accum

            scaler.scale(loss).backward()

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(cfg["training"]["max_grad_norm"])
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

            running_loss += float(loss.item()) * grad_accum
            n_batches += 1

        ep_sec = time.perf_counter() - t_ep
        epoch_times.append(ep_sec)
        train_loss = running_loss / max(1, n_batches)

        # Avaliação na validação fixa
        y_val, probs_val, _ = predict_loader(model, val_loader, device, use_amp)
        val_auc = compute_roc_auc_safe(y_val, probs_val)
        val_thr = compute_youden_threshold(y_val, probs_val)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_roc_auc": round(val_auc, 5),
                "val_threshold": round(val_thr, 4),
                "epoch_seconds": round(ep_sec, 2),
            }
        )
        logger.info(
            "[%s] Época %02d | loss=%.4f | val_auc=%.4f | thr=%.3f | %.1fs",
            run_id,
            epoch,
            train_loss,
            val_auc,
            val_thr,
            ep_sec,
        )

        # Checkpoint incremental `last.pt`
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_auc": val_auc,
                "val_threshold": val_thr,
                "model_key": model_key,
                "mode": mode,
                "num_classes": num_classes,
                "idx_to_label": idx_to_label,
            },
            ckpt_dir / "last.pt",
        )

        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_epoch = epoch
            best_threshold = val_thr
            no_improve_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auc": val_auc,
                    "val_threshold": val_thr,
                    "model_key": model_key,
                    "mode": mode,
                    "num_classes": num_classes,
                    "idx_to_label": idx_to_label,
                },
                ckpt_dir / "best.pt",
            )
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                logger.info("[%s] Early stopping acionado na época %d.", run_id, epoch)
                break

    # Carrega melhor checkpoint da validação para gerar predições finais
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    best_threshold = float(best_ckpt["val_threshold"])

    y_eval, probs_eval, metas_eval = predict_loader(model, eval_loader, device, use_amp)
    eval_auc = compute_roc_auc_safe(y_eval, probs_eval)

    if num_classes == 2:
        y_pred = (probs_eval[:, 1] >= best_threshold).astype(int)
    else:
        y_pred = probs_eval.argmax(axis=1).astype(int)

    pred_df = pd.DataFrame(
        {
            "image_id": [m["image_id"] for m in metas_eval],
            "patient_id": [m["patient_id"] for m in metas_eval],
            "split": [m["split"] for m in metas_eval],
            "y_true": y_eval.astype(int),
            "y_pred": y_pred.astype(int),
            "threshold_val": best_threshold,
            "exp": exp,
            "model": model_key,
            "mode": mode,
            "strategy": strategy,
            "aug": aug,
            "seed": int(seed),
        }
    )
    for c_idx in range(num_classes):
        pred_df[f"prob_{c_idx}"] = probs_eval[:, c_idx].astype(np.float64)

    pred_path = pred_dir / f"{run_id}.parquet"
    pred_df.to_parquet(pred_path, index=False)

    # Atualiza resumo de dataset e custo computacional
    _, trainable_params_final = count_parameters(model)
    run_summary = {
        "run_id": run_id,
        "exp": exp,
        "model": model_key,
        "mode": mode,
        "strategy": strategy,
        "aug": aug,
        "seed": int(seed),
        "gpu": gpu_name,
        "amp_fp16": use_amp,
        "image_size": img_size,
        "batch_size": batch_size,
        "total_params": total_params,
        "trainable_params_initial": trainable_params_init,
        "trainable_params_final": trainable_params_final,
        "mean_epoch_seconds": round(float(np.mean(epoch_times)), 2),
        "best_epoch": best_epoch,
        "best_val_roc_auc": round(best_val_auc, 5),
        "eval_split": eval_split,
        "eval_roc_auc": round(eval_auc, 5),
        "val_youden_threshold": round(best_threshold, 4),
        "history": history,
        "checkpoint_path": str(ckpt_dir / "best.pt"),
        "prediction_path": str(pred_path),
    }

    with open(logs_dir / f"{run_id}.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    # Consolida `dataset_and_compute_summary.json`
    master_summary_path = logs_dir / "dataset_and_compute_summary.json"
    if master_summary_path.exists():
        with open(master_summary_path, "r", encoding="utf-8") as f:
            master_summary = json.load(f)
    else:
        master_summary = {"dataset": data_summary, "runs": {}}

    master_summary["dataset"] = data_summary
    master_summary["runs"][run_id] = {
        "model": model_key,
        "mode": mode,
        "strategy": strategy,
        "aug": aug,
        "seed": seed,
        "gpu": gpu_name,
        "total_params": total_params,
        "trainable_params_initial": trainable_params_init,
        "mean_epoch_seconds": run_summary["mean_epoch_seconds"],
        "best_val_roc_auc": run_summary["best_val_roc_auc"],
        "eval_roc_auc": run_summary["eval_roc_auc"],
    }
    with open(master_summary_path, "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2, ensure_ascii=False)

    return run_summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Treino e avaliação AP2 COVID-19 CXR.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--exp", type=str, required=True, help="Ex: blocoA, blocoB, blocoC")
    parser.add_argument("--model", type=str, required=True, help="Ex: convnext_tiny, swin_tiny_patch4_window7_224, vit_base_patch14_dinov2, rad_dino")
    parser.add_argument("--mode", type=str, default="finetune", choices=["frozen", "finetune"])
    parser.add_argument("--strategy", type=str, default="cosine_warmup", choices=["const_lr", "cosine_warmup", "lp_ft_or_llrd", "lp_ft", "llrd"])
    parser.add_argument("--aug", type=str, default="principal", choices=["none", "principal", "alternativa"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = train_and_evaluate(
        exp=args.exp,
        model_key=args.model,
        mode=args.mode,
        strategy=args.strategy,
        aug=args.aug,
        seed=args.seed,
        cfg=cfg,
        data_dir=args.data_dir,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
    )
    logger.info("Concluído: %s | eval_auc=%.4f", summary["run_id"], summary["eval_roc_auc"])


if __name__ == "__main__":
    main()
