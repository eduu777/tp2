"""
Políticas de Data Augmentation clinicamente válidas para Radiografias de Tórax (CXR).

RESTRIÇÃO ANATÔMICA CRÍTICA:
É ESTRITAMENTE PROIBIDO aplicar espelhamento horizontal (HorizontalFlip) ou vertical
(VerticalFlip), pois isso inverte a lateralidade anatômica do tórax (posição do coração,
arco aórtico e hemitórax), gerando representações fisicamente impossíveis.

Políticas implementadas:
- `none`: Apenas redimensionamento e normalização ImageNet/RAD-DINO.
- `principal`: Transformações geométricas e fotométricas conservadoras (rotação ±10°,
  translação/escala leve via Affine sem flip, brilho/contraste ±15% e CLAHE suave)
  para preservar opacidades em vidro fosco e morfologia pulmonar.
- `alternativa`: Perturbações fotométricas e de artefatos ampliadas (GaussianBlur,
  GaussNoise, GridDistortion leve e contraste estendido) para testar robustez.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
from albumentations.pytorch import ToTensorV2

from src.dataset import grayscale_to_rgb, read_cxr_grayscale


def _safe_gauss_noise(p: float = 0.4) -> A.BasicTransform:
    """Instancia GaussNoise de forma compatível com Albumentations 1.4+ e 2.0+."""
    try:
        return A.GaussNoise(std_range=(0.02, 0.08), p=p)
    except TypeError:
        return A.GaussNoise(var_limit=(10.0, 50.0), p=p)


def _safe_grid_distortion(p: float = 0.3) -> A.BasicTransform:
    """Instancia GridDistortion de forma compatível com Albumentations 1.4+ e 2.0+."""
    try:
        return A.GridDistortion(num_steps=5, distort_limit=0.08, border_mode=cv2.BORDER_CONSTANT, p=p)
    except TypeError:
        return A.GridDistortion(num_steps=5, distort_limit=0.08, p=p)


def build_transforms(
    policy: str,
    image_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    to_tensor: bool = True,
) -> A.Compose:
    """
    Constrói pipeline Albumentations para treino ou avaliação.

    Args:
        policy: Um dentre {'none', 'principal', 'alternativa', 'eval'}.
        image_size: Resolução quadrada de entrada.
        mean: Média RGB ImageNet / RAD-DINO.
        std: Desvio-padrão RGB ImageNet / RAD-DINO.
        to_tensor: Se True, inclui Normalize + ToTensorV2.
    """
    policy_norm = policy.lower().strip()
    if policy_norm == "eval":
        policy_norm = "none"

    ops: List[Any] = [A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR)]

    if policy_norm == "none":
        pass
    elif policy_norm == "principal":
        ops.extend(
            [
                # Affine sem flip horizontal ou vertical: preserva estritamente lateralidade anatômica
                A.Affine(
                    scale=(0.92, 1.08),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-10, 10),
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.7,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.6),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
            ]
        )
    elif policy_norm == "alternativa":
        ops.extend(
            [
                A.Affine(
                    scale=(0.88, 1.12),
                    translate_percent=(-0.07, 0.07),
                    rotate=(-15, 15),
                    interpolation=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.75,
                ),
                _safe_grid_distortion(p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.7),
                A.GaussianBlur(blur_limit=(3, 5), p=0.35),
                _safe_gauss_noise(p=0.4),
            ]
        )
    else:
        raise ValueError(
            f"Política de augmentation desconhecida: '{policy}'. "
            "Use 'none', 'principal' ou 'alternativa'."
        )

    # Garantia programática de que nenhum flip esteja presente no pipeline
    for t in ops:
        t_name = t.__class__.__name__.lower()
        if "flip" in t_name:
            raise RuntimeError(f"Violação anatômica: transformação proibida detectada ({t_name}).")

    if to_tensor:
        ops.extend([A.Normalize(mean=mean, std=std), ToTensorV2()])

    return A.Compose(ops)


def generate_augmentation_grid(
    image_paths: List[str | Path],
    output_path: str | Path = "outputs/figures/augmentation_grid.png",
    image_size: int = 224,
    seed: int = 42,
) -> Path:
    """
    Gera grade visual comparando Original (`none`), Política `principal` (2 amostras)
    e Política `alternativa` (2 amostras) e salva em `outputs/figures/augmentation_grid.png`.
    """
    np.random.seed(seed)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    sample_paths = image_paths[:3]
    if not sample_paths:
        raise ValueError("Lista de imagens vazia para gerar grade de augmentation.")

    t_none = build_transforms("none", image_size=image_size, to_tensor=False)
    t_principal = build_transforms("principal", image_size=image_size, to_tensor=False)
    t_alt = build_transforms("alternativa", image_size=image_size, to_tensor=False)

    col_specs = [
        ("Original (none)", t_none),
        ("Principal #1", t_principal),
        ("Principal #2", t_principal),
        ("Alternativa #1", t_alt),
        ("Alternativa #2", t_alt),
    ]

    n_rows = len(sample_paths)
    n_cols = len(col_specs)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, img_p in enumerate(sample_paths):
        rgb = grayscale_to_rgb(read_cxr_grayscale(img_p))
        for c_idx, (title, tfm) in enumerate(col_specs):
            aug_img = tfm(image=rgb)["image"]
            ax = axes[r_idx, c_idx]
            ax.imshow(aug_img)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(title, fontsize=11, fontweight="bold")

    fig.suptitle(
        "Políticas de Data Augmentation em CXR (Sem Flip Horizontal/Vertical)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
