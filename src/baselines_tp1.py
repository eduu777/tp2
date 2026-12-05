"""
Baselines do Trabalho Prático 1 (TP1) reimplementados do zero no mesmo split oficial:
1. `dummy_trivial`: DummyClassifier(strategy="prior")
2. `classic_hog_lgbm`: Extração de características clássicas (estatísticas de intensidade,
   histograma normalizado e HOG) + LightGBM (com fallback opcional para LogisticRegression)
   com balanceamento de classes.

Salva predições em formato `.parquet` idêntico ao pipeline de Deep Learning para
comparação estatística direta (DeLong / Bootstrap em nível de paciente).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.dataset import discover_and_prepare_dataset, load_config, read_cxr_grayscale

logger = logging.getLogger(__name__)


def extract_classic_features(gray: np.ndarray, img_size: int = 128, hist_bins: int = 32) -> np.ndarray:
    """
    Extrai vetor compacto de características tabulares de uma radiografia:
    - Estatísticas de intensidade global e por quadrantes (média, desvio, quantis, assimetria).
    - Histograma normalizado de níveis de cinza (`hist_bins`).
    - Descritor de textura/bordas HOG.
    """
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
    norm = resized.astype(np.float32) / 255.0

    # Estatísticas globais
    q10, q25, q50, q75, q90 = np.percentile(norm, [10, 25, 50, 75, 90])
    global_stats = np.array(
        [
            float(np.mean(norm)),
            float(np.std(norm)),
            float(q10),
            float(q25),
            float(q50),
            float(q75),
            float(q90),
            float(q75 - q25),
        ],
        dtype=np.float32,
    )

    # Estatísticas nos 4 quadrantes anatômicos (hemitórax sup/inf esq/dir)
    mid = img_size // 2
    quad_stats: List[float] = []
    for quad in [norm[:mid, :mid], norm[:mid, mid:], norm[mid:, :mid], norm[mid:, mid:]]:
        quad_stats.extend([float(np.mean(quad)), float(np.std(quad))])

    # Histograma de intensidade
    hist, _ = np.histogram(norm, bins=hist_bins, range=(0.0, 1.0), density=False)
    hist = hist.astype(np.float32) / (hist.sum() + 1e-8)

    # HOG (Histogram of Oriented Gradients)
    hog_feats = hog(
        norm,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return np.concatenate([global_stats, np.array(quad_stats, dtype=np.float32), hist, hog_feats])


def _save_baseline_predictions(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    model_name: str,
    seed: int,
    output_dir: Path,
) -> Path:
    """Salva predições no padrão unificado `.parquet` do projeto."""
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    out_df = pd.DataFrame(
        {
            "image_id": df_eval["image_id"].astype(str).values,
            "patient_id": df_eval["patient_id"].astype(str).values,
            "split": df_eval["split"].astype(str).values,
            "y_true": df_eval["label"].astype(int).values,
            "y_pred": probs.argmax(axis=1).astype(int),
            "exp": "bloco0_tp1",
            "model": model_name,
            "mode": "baseline",
            "strategy": "none",
            "aug": "none",
            "seed": int(seed),
        }
    )
    for c_idx in range(probs.shape[1]):
        out_df[f"prob_{c_idx}"] = probs[:, c_idx].astype(np.float64)

    out_path = pred_dir / f"bloco0_{model_name}_baseline_none_none_seed{seed}.parquet"
    out_df.to_parquet(out_path, index=False)
    return out_path


def run_tp1_baselines(
    cfg: Dict[str, Any],
    data_dir: str | None = None,
    seeds: List[int] | None = None,
) -> List[Path]:
    """Treina e avalia DummyClassifier e Pipeline Clássico (HOG/Hist + LightGBM) em todas as seeds."""
    df, idx_to_label, summary = discover_and_prepare_dataset(cfg, data_dir_override=data_dir)
    eval_split = summary["eval_split"]
    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_eval = df[df["split"] == eval_split].reset_index(drop=True)
    num_classes = len(idx_to_label)

    output_dir = Path(cfg["project"]["output_dir"])
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_seeds = seeds or cfg["project"]["seeds"]
    saved_paths: List[Path] = []

    # Extração determinística de features clássicas (feita uma única vez)
    img_size = int(cfg["baselines_tp1"]["hog_image_size"])
    hist_bins = int(cfg["baselines_tp1"]["hist_bins"])

    logger.info("Extraindo features clássicas (HOG + Histograma + Estatísticas) para %d imagens...", len(df_train) + len(df_eval))
    t0 = time.perf_counter()
    X_train = np.vstack(
        [
            extract_classic_features(read_cxr_grayscale(p), img_size=img_size, hist_bins=hist_bins)
            for p in tqdm(df_train["filepath"], desc="Features Train (TP1)", leave=False)
        ]
    )
    X_eval = np.vstack(
        [
            extract_classic_features(read_cxr_grayscale(p), img_size=img_size, hist_bins=hist_bins)
            for p in tqdm(df_eval["filepath"], desc="Features Eval (TP1)", leave=False)
        ]
    )
    feat_time = time.perf_counter() - t0
    y_train = df_train["label"].values.astype(int)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_eval_scaled = scaler.transform(X_eval)

    baseline_logs: List[Dict[str, Any]] = []

    for seed in run_seeds:
        # 1) Baseline Trivial: DummyClassifier(strategy="prior")
        t_dummy = time.perf_counter()
        dummy = DummyClassifier(strategy="prior", random_state=seed)
        dummy.fit(X_train_scaled, y_train)
        probs_dummy = dummy.predict_proba(X_eval_scaled)
        # Garante shape (N, num_classes) caso alguma classe falte no treino
        if probs_dummy.shape[1] != num_classes:
            full_probs = np.zeros((len(df_eval), num_classes), dtype=np.float64)
            for i, cls_id in enumerate(dummy.classes_):
                full_probs[:, int(cls_id)] = probs_dummy[:, i]
            probs_dummy = full_probs
        p_dummy = _save_baseline_predictions(df_eval, probs_dummy, "dummy_trivial", seed, output_dir)
        saved_paths.append(p_dummy)
        baseline_logs.append(
            {"model": "dummy_trivial", "seed": seed, "fit_seconds": round(time.perf_counter() - t_dummy, 3)}
        )

        # 2) Melhor Clássico TP1: HOG/Histograma + LightGBM (com fallback para LogisticRegression)
        t_lgb = time.perf_counter()
        try:
            from lightgbm import LGBMClassifier

            clf = LGBMClassifier(
                n_estimators=int(cfg["baselines_tp1"]["lgbm_n_estimators"]),
                learning_rate=float(cfg["baselines_tp1"]["lgbm_learning_rate"]),
                num_leaves=int(cfg["baselines_tp1"]["lgbm_num_leaves"]),
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(X_train_scaled, y_train)
            probs_cls = clf.predict_proba(X_eval_scaled)
            used_clf = "lightgbm"
        except Exception as exc:
            logger.warning("LightGBM falhou (%s); utilizando LogisticRegression balanceada.", exc)
            clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
            clf.fit(X_train_scaled, y_train)
            probs_cls = clf.predict_proba(X_eval_scaled)
            used_clf = "logreg"

        p_cls = _save_baseline_predictions(df_eval, probs_cls, "classic_hog_lgbm", seed, output_dir)
        saved_paths.append(p_cls)
        baseline_logs.append(
            {
                "model": "classic_hog_lgbm",
                "backend": used_clf,
                "seed": seed,
                "feature_dim": int(X_train.shape[1]),
                "feature_extraction_seconds": round(feat_time, 3),
                "fit_seconds": round(time.perf_counter() - t_lgb, 3),
            }
        )

    with open(logs_dir / "baselines_tp1_summary.json", "w", encoding="utf-8") as f:
        json.dump(baseline_logs, f, indent=2, ensure_ascii=False)

    return saved_paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Executa baselines do TP1 no split oficial.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = run_tp1_baselines(cfg, data_dir=args.data_dir, seeds=args.seeds)
    logger.info("Baselines TP1 concluídos. Arquivos salvos: %s", [str(p) for p in paths])


if __name__ == "__main__":
    main()
