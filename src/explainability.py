"""
Módulo de Interpretabilidade (XAI) Clínica para Radiografias de Tórax (CXR):
1. Grad-CAM++ (`pytorch-grad-cam`) compatível com CNN (`convnext_tiny`) e
   ViTs (`swin_tiny_patch4_window7_224`, `vit_base_patch14_dinov2`, `rad_dino`).
2. Integrated Gradients e Oclusão (`captum`).
3. Teste de Sanidade de Adebayo et al. (NeurIPS 2018): randomização em cascata /
   camada superior e correlação de postos de Spearman entre mapas originais e randomizados.
4. Pointing Game quantitativo caso bounding boxes de opacidade estejam disponíveis
   no CSV de metadados (ex: SIIM-FISABIO-RSNA).
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients, Occlusion
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import spearmanr

from src.augmentations import build_transforms
from src.dataset import grayscale_to_rgb, load_config, read_cxr_grayscale
from src.models import MedicalVisionClassifier, build_model

logger = logging.getLogger(__name__)


class _ViTReshapeTransform:
    """Converte tokens de saída (B, 1+N, D) de ViT/DINOv2/RAD-DINO em mapa 2D (B, D, H, W)."""

    def __init__(self, has_cls_token: bool = True) -> None:
        self.has_cls_token = has_cls_token

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 4:
            # Caso Swin em formato (B, H, W, C) -> (B, C, H, W)
            return tensor.permute(0, 3, 1, 2).contiguous()
        t = tensor[:, 1:, :] if self.has_cls_token else tensor
        n_tokens = t.shape[1]
        grid = int(round(math.sqrt(n_tokens)))
        if grid * grid != n_tokens:
            # Remove eventuais register tokens no início se presentes
            grid = int(math.floor(math.sqrt(n_tokens)))
            t = t[:, -grid * grid :, :]
        result = t.reshape(t.size(0), grid, grid, t.size(2))
        return result.permute(0, 3, 1, 2).contiguous()


def _get_target_layer_and_reshape(
    model: MedicalVisionClassifier,
) -> Tuple[List[nn.Module], Optional[Callable[[torch.Tensor], torch.Tensor]]]:
    """Seleciona camada alvo e `reshape_transform` adequados à arquitetura."""
    mk = model.model_key
    if "convnext" in mk:
        # Último estágio convolucional antes do pooling global
        target = [model.backbone.stages[-1].blocks[-1]]
        return target, None

    if "swin" in mk:
        target = [model.backbone.layers[-1].blocks[-1].norm1]
        return target, _ViTReshapeTransform(has_cls_token=False)

    if model.source == "huggingface":
        # RAD-DINO (Dinov2Model)
        target = [model.backbone.encoder.layer[-1].norm1]
        return target, _ViTReshapeTransform(has_cls_token=True)

    # timm ViT / DINOv2
    target = [model.backbone.blocks[-1].norm1]
    return target, _ViTReshapeTransform(has_cls_token=True)


def _denormalize_rgb(tensor_img: torch.Tensor, mean: Tuple[float, ...], std: Tuple[float, ...]) -> np.ndarray:
    """Converte tensor (3, H, W) normalizado de volta para RGB float32 em [0, 1]."""
    arr = tensor_img.detach().cpu().numpy().transpose(1, 2, 0)
    arr = arr * np.array(std)[None, None, :] + np.array(mean)[None, None, :]
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def compute_gradcam_pp(
    model: MedicalVisionClassifier,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Gera mapa de saliência Grad-CAM++ normalizado em [0, 1] de shape (H, W)."""
    target_layers, reshape_tfm = _get_target_layer_and_reshape(model)
    cam = GradCAMPlusPlus(
        model=model,
        target_layers=target_layers,
        reshape_transform=reshape_tfm,
    )
    targets = [ClassifierOutputTarget(int(target_class))]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    cam_norm = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min() + 1e-8)
    return cam_norm.astype(np.float32)


def compute_captum_attributions(
    model: MedicalVisionClassifier,
    input_tensor: torch.Tensor,
    target_class: int,
    ig_steps: int = 32,
    occlusion_patch: int = 28,
    occlusion_stride: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula mapas 2D de Integrated Gradients e Oclusão (Captum) normalizados em [0, 1]."""
    model.eval()
    ig = IntegratedGradients(model)
    baseline = torch.zeros_like(input_tensor)
    attr_ig = ig.attribute(
        input_tensor,
        baselines=baseline,
        target=int(target_class),
        n_steps=ig_steps,
        internal_batch_size=8,
    )
    ig_map = attr_ig.squeeze(0).abs().mean(dim=0).detach().cpu().numpy()
    ig_map = (ig_map - ig_map.min()) / (ig_map.max() - ig_map.min() + 1e-8)

    occ = Occlusion(model)
    attr_occ = occ.attribute(
        input_tensor,
        strides=(3, occlusion_stride, occlusion_stride),
        target=int(target_class),
        sliding_window_shapes=(3, occlusion_patch, occlusion_patch),
        baselines=0,
    )
    occ_map = attr_occ.squeeze(0).clamp(min=0).mean(dim=0).detach().cpu().numpy()
    occ_map = (occ_map - occ_map.min()) / (occ_map.max() - occ_map.min() + 1e-8)
    return ig_map.astype(np.float32), occ_map.astype(np.float32)


# ==============================================================================
# Teste de Sanidade de Adebayo et al. (2018)
# ==============================================================================

def _randomize_module_weights(module: nn.Module, seed: int = 42) -> None:
    """Reinicializa aleatoriamente pesos de um módulo para o teste de sanidade."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for m in module.modules():
        if hasattr(m, "weight") and m.weight is not None and m.weight.ndim >= 2:
            with torch.no_grad():
                m.weight.copy_(torch.randn(m.weight.shape, generator=gen, dtype=m.weight.dtype).to(m.weight.device) * 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            with torch.no_grad():
                m.bias.zero_()


def run_adebayo_sanity_check(
    model: MedicalVisionClassifier,
    sample_tensors: List[torch.Tensor],
    target_classes: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Executa o Model Parameter Randomization Test (Adebayo et al., NeurIPS 2018):
    1. Salva mapas Grad-CAM++ do modelo treinado.
    2. Randomiza a cabeça de classificação (`head_rand`).
    3. Randomiza todo o modelo (`full_rand`).
    Calcula correlação de Spearman entre mapas originais e randomizados.
    Queda substancial na correlação confirma que as explicações dependem dos pesos aprendidos.
    """
    orig_maps = []
    for x, cls_id in zip(sample_tensors, target_classes):
        orig_maps.append(compute_gradcam_pp(model, x.to(device), cls_id))

    model_head_rand = copy.deepcopy(model).to(device)
    _randomize_module_weights(model_head_rand.head, seed=101)

    model_full_rand = copy.deepcopy(model).to(device)
    _randomize_module_weights(model_full_rand, seed=202)

    corr_head: List[float] = []
    corr_full: List[float] = []
    example_maps: Dict[str, np.ndarray] = {}

    for idx, (x, cls_id, orig) in enumerate(zip(sample_tensors, target_classes, orig_maps)):
        m_head = compute_gradcam_pp(model_head_rand, x.to(device), cls_id)
        m_full = compute_gradcam_pp(model_full_rand, x.to(device), cls_id)

        r_h = spearmanr(orig.flatten(), m_head.flatten()).statistic
        r_f = spearmanr(orig.flatten(), m_full.flatten()).statistic
        if np.isfinite(r_h):
            corr_head.append(float(r_h))
        if np.isfinite(r_f):
            corr_full.append(float(r_f))

        if idx == 0:
            example_maps = {"orig": orig, "head_rand": m_head, "full_rand": m_full}

    return {
        "n_samples": len(sample_tensors),
        "spearman_head_randomized_mean": round(float(np.mean(corr_head)) if corr_head else 0.0, 4),
        "spearman_head_randomized_std": round(float(np.std(corr_head)) if corr_head else 0.0, 4),
        "spearman_full_randomized_mean": round(float(np.mean(corr_full)) if corr_full else 0.0, 4),
        "spearman_full_randomized_std": round(float(np.std(corr_full)) if corr_full else 0.0, 4),
        "example_maps": example_maps,
    }


# ==============================================================================
# Pointing Game (se houver Bounding Boxes no dataset)
# ==============================================================================

def _parse_boxes(raw_val: Any, orig_w: int, orig_h: int, target_size: int) -> List[Tuple[float, float, float, float]]:
    """Converte coluna `boxes` (formato SIIM JSON/str) para lista (xmin, ymin, xmax, ymax) escalada."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)) or str(raw_val).strip() == "":
        return []
    raw_str = str(raw_val).strip()
    parsed = None
    try:
        parsed = json.loads(raw_str)
    except Exception:
        try:
            parsed = ast.literal_eval(raw_str)
        except Exception:
            return []
    if not isinstance(parsed, list):
        return []

    sx = target_size / max(1, orig_w)
    sy = target_size / max(1, orig_h)
    boxes = []
    for item in parsed:
        if isinstance(item, dict) and all(k in item for k in ("x", "y", "width", "height")):
            xmin = float(item["x"]) * sx
            ymin = float(item["y"]) * sy
            xmax = (float(item["x"]) + float(item["width"])) * sx
            ymax = (float(item["y"]) + float(item["height"])) * sy
            boxes.append((xmin, ymin, xmax, ymax))
    return boxes


def evaluate_pointing_game(
    model: MedicalVisionClassifier,
    df_eval: pd.DataFrame,
    eval_tfm: Any,
    image_size: int,
    device: torch.device,
    max_samples: int = 100,
) -> Dict[str, Any]:
    """Avalia Pointing Game se a coluna `boxes` com anotações (ex: SIIM train_image_level.csv) estiver disponível."""
    if "boxes" not in df_eval.columns:
        return {"bboxes_available": False, "reason": "Coluna 'boxes' ausente no dataset."}

    annotated = df_eval[df_eval["boxes"].astype(str).str.contains("width", na=False)].head(max_samples)
    if annotated.empty:
        return {"bboxes_available": False, "reason": "Nenhuma amostra com bounding boxes válidas no conjunto avaliado."}

    hits_cam = 0
    hits_ig = 0
    total = 0
    for _, row in annotated.iterrows():
        gray = read_cxr_grayscale(row["filepath"])
        orig_h, orig_w = gray.shape[:2]
        if "orig_width" in row and pd.notna(row["orig_width"]) and int(row["orig_width"]) > 0:
            orig_w = int(row["orig_width"])
        if "orig_height" in row and pd.notna(row["orig_height"]) and int(row["orig_height"]) > 0:
            orig_h = int(row["orig_height"])

        boxes = _parse_boxes(row["boxes"], orig_w, orig_h, image_size)
        if not boxes:
            continue
        rgb = grayscale_to_rgb(gray)
        x = eval_tfm(image=rgb)["image"].unsqueeze(0).to(device)
        target_cls = int(row["label"]) if "label" in row and pd.notna(row["label"]) else int(row["y_true"])

        cam_map = compute_gradcam_pp(model, x, target_cls)
        py_c, px_c = np.unravel_index(np.argmax(cam_map), cam_map.shape)
        if any(xmin <= px_c <= xmax and ymin <= py_c <= ymax for (xmin, ymin, xmax, ymax) in boxes):
            hits_cam += 1

        ig_map, _ = compute_captum_attributions(model, x, target_cls, ig_steps=16, occlusion_patch=28, occlusion_stride=28)
        py_i, px_i = np.unravel_index(np.argmax(ig_map), ig_map.shape)
        if any(xmin <= px_i <= xmax and ymin <= py_i <= ymax for (xmin, ymin, xmax, ymax) in boxes):
            hits_ig += 1

        total += 1

    return {
        "bboxes_available": True,
        "n_evaluated": total,
        "gradcam_pp_pointing_game_accuracy": round(hits_cam / max(1, total), 4),
        "integrated_gradients_pointing_game_accuracy": round(hits_ig / max(1, total), 4),
    }


# ==============================================================================
# Pipeline Principal XAI (Painéis TP/FP/FN/TN + Sanidade + Pointing Game)
# ==============================================================================

def _select_clinical_cases(df_merged: pd.DataFrame, n_samples: int = 6) -> pd.DataFrame:
    """Seleciona casos representativos (TP, FP, FN, TN) compatíveis com binário ou SIIM 4-classes."""
    df_m = df_merged.copy()
    n_unique = df_m["y_true"].nunique()
    # Em SIIM 4-classes, classe 1 ('Typical Appearance') é o achado positivo principal de COVID-19;
    # em binário, classe 1 também é positiva.
    positive_cls = 1 if (n_unique > 2 and (df_m["y_true"] == 1).any()) else int(df_m["y_true"].max())
    tp = df_m[(df_m["y_true"] == positive_cls) & (df_m["y_pred"] == positive_cls)].head(2)
    fp = df_m[(df_m["y_true"] == 0) & (df_m["y_pred"] == positive_cls)].head(1)
    fn = df_m[(df_m["y_true"] == positive_cls) & (df_m["y_pred"] != positive_cls)].head(2)
    tn = df_m[(df_m["y_true"] == 0) & (df_m["y_pred"] == 0)].head(1)
    selected = pd.concat([tp, fp, fn, tn], ignore_index=True).drop_duplicates(subset=["image_id"])
    if len(selected) < n_samples:
        extra = df_m[~df_m["image_id"].isin(selected["image_id"])].head(n_samples - len(selected))
        selected = pd.concat([selected, extra], ignore_index=True)
    return selected.head(n_samples)


def run_explainability(
    cfg: Dict[str, Any],
    checkpoint_path: Optional[str] = None,
    prediction_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Executa análise XAI completa sobre o melhor modelo treinado."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg["project"]["output_dir"])
    logs_dir = output_dir / "logs"
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Auto-seleciona melhor run caso não seja passado explicitamente
    if checkpoint_path is None or prediction_path is None:
        summary_csv = output_dir / "tables" / "main_results.csv"
        if not summary_csv.exists():
            raise FileNotFoundError("Execute evaluate_stats.py ou informe --checkpoint e --prediction.")
        df_res = pd.read_csv(summary_csv)
        dl_res = df_res[df_res["exp"] != "bloco0_tp1"].sort_values("roc_auc_mean", ascending=False)
        best = dl_res.iloc[0]
        run_prefix = f"{best['exp']}_{best['model']}_{best['mode']}_{best['strategy']}_{best['aug']}_seed42"
        checkpoint_path = str(output_dir / "checkpoints" / run_prefix / "best.pt")
        prediction_path = str(output_dir / "predictions" / f"{run_prefix}.parquet")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_key = ckpt["model_key"]
    num_classes = int(ckpt["num_classes"])
    idx_to_label = {int(k): v for k, v in ckpt["idx_to_label"].items()}

    model = build_model(model_key=model_key, num_classes=num_classes, cfg=cfg, mode="finetune").to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    img_size = int(cfg["data"]["image_size"])
    if "dinov2" in model_key:
        img_size = int(cfg["data"].get("dinov2_image_size", img_size))
    mean = tuple(cfg["data"]["mean"])
    std = tuple(cfg["data"]["std"])
    eval_tfm = build_transforms("eval", image_size=img_size, mean=mean, std=std, to_tensor=True)

    df_pred = pd.read_parquet(prediction_path)
    df_split = pd.read_csv(output_dir / "splits" / "patient_split.csv")
    df_merged = df_pred.merge(df_split, on=["image_id", "patient_id"], how="left", suffixes=("", "_meta"))

    # 1) Painel qualitativo Grad-CAM++ + IG + Occlusion (TP/FP/FN/TN)
    cases = _select_clinical_cases(df_merged, n_samples=int(cfg["xai"]["num_samples_grid"]))
    n_cases = len(cases)
    fig, axes = plt.subplots(n_cases, 4, figsize=(13, 3.1 * n_cases))
    if n_cases == 1:
        axes = np.expand_dims(axes, axis=0)

    sample_tensors: List[torch.Tensor] = []
    sample_targets: List[int] = []

    for r_idx, (_, row) in enumerate(cases.iterrows()):
        rgb = grayscale_to_rgb(read_cxr_grayscale(row["filepath"]))
        x = eval_tfm(image=rgb)["image"].unsqueeze(0).to(device)
        rgb_vis = _denormalize_rgb(x.squeeze(0), mean, std)
        target_cls = int(row["y_pred"])

        sample_tensors.append(x.cpu())
        sample_targets.append(target_cls)

        cam_map = compute_gradcam_pp(model, x, target_cls)
        cam_overlay = show_cam_on_image(rgb_vis, cam_map, use_rgb=True)
        ig_map, occ_map = compute_captum_attributions(
            model,
            x,
            target_cls,
            ig_steps=int(cfg["xai"]["ig_steps"]),
            occlusion_patch=int(cfg["xai"]["occlusion_patch"]),
            occlusion_stride=int(cfg["xai"]["occlusion_stride"]),
        )

        true_lbl = idx_to_label.get(int(row["y_true"]), str(row["y_true"]))
        pred_lbl = idx_to_label.get(int(row["y_pred"]), str(row["y_pred"]))

        axes[r_idx, 0].imshow(rgb_vis)
        axes[r_idx, 0].set_ylabel(f"GT: {true_lbl}\nPred: {pred_lbl}", fontsize=8, fontweight="bold")
        axes[r_idx, 1].imshow(cam_overlay)
        axes[r_idx, 2].imshow(rgb_vis)
        axes[r_idx, 2].imshow(ig_map, cmap="hot", alpha=0.55)
        axes[r_idx, 3].imshow(rgb_vis)
        axes[r_idx, 3].imshow(occ_map, cmap="viridis", alpha=0.55)

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    col_titles = ["CXR Original", "Grad-CAM++", "Integrated Gradients", "Oclusão (Captum)"]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=11, fontweight="bold")

    plt.tight_layout()
    panel_path = figures_dir / "xai_qualitative_panel.png"
    plt.savefig(panel_path, dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 2) Teste de Sanidade de Adebayo
    n_sanity = min(int(cfg["xai"]["sanity_check_samples"]), len(df_merged))
    sanity_rows = df_merged.head(n_sanity)
    s_tensors, s_targets = [], []
    for _, row in sanity_rows.iterrows():
        rgb = grayscale_to_rgb(read_cxr_grayscale(row["filepath"]))
        s_tensors.append(eval_tfm(image=rgb)["image"].unsqueeze(0))
        s_targets.append(int(row["y_pred"]))

    sanity_res = run_adebayo_sanity_check(model, s_tensors, s_targets, device)
    ex = sanity_res.pop("example_maps")
    if ex:
        fig_s, ax_s = plt.subplots(1, 3, figsize=(9.5, 3.2))
        for ax, (k, title) in zip(
            ax_s,
            [
                ("orig", "Modelo Treinado"),
                ("head_rand", f"Head Randomizada ($\\rho$={sanity_res['spearman_head_randomized_mean']:.2f})"),
                ("full_rand", f"Backbone Randomizado ($\\rho$={sanity_res['spearman_full_randomized_mean']:.2f})"),
            ],
        ):
            ax.imshow(ex[k], cmap="jet")
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(figures_dir / "xai_sanity_check.png", dpi=250, bbox_inches="tight")
        plt.close(fig_s)

    with open(logs_dir / "xai_sanity_check.json", "w", encoding="utf-8") as f:
        json.dump(sanity_res, f, indent=2, ensure_ascii=False)

    # 3) Pointing Game (se bboxes existirem)
    pg_res = evaluate_pointing_game(model, df_merged, eval_tfm, img_size, device)
    with open(logs_dir / "xai_pointing_game.json", "w", encoding="utf-8") as f:
        json.dump(pg_res, f, indent=2, ensure_ascii=False)

    return {
        "model": model_key,
        "panel_path": str(panel_path),
        "sanity_check": sanity_res,
        "pointing_game": pg_res,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Executa análise XAI (Grad-CAM++, Captum, Sanidade Adebayo, Pointing Game).")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--prediction", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_explainability(cfg, checkpoint_path=args.checkpoint, prediction_path=args.prediction)
    logger.info("Análise XAI concluída: %s", res)


if __name__ == "__main__":
    main()
