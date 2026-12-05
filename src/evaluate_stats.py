"""
Avaliação Estatística Rigorosa e Geração de Tabelas (CSV + LaTeX IEEEtran) e Figuras.

Implementa:
- Média ± Desvio-Padrão nas 3 seeds (`42, 123, 2026`) para ROC-AUC, PR-AUC, F1-Macro,
  Sensibilidade e Especificidade.
- Intervalo de Confiança 95% via Bootstrap Estratificado em Nível de Paciente (B=1000).
- Testes Pareados: DeLong (binário exato Sun & Xu 2014) e Bootstrap Pareado em nível de
  paciente (suporte binário e multiclasse OVR) para todas as comparações do protocolo.
- Análise estratificada por subgrupos (metadados clínicos se disponíveis + estratos
  por classe e resolução/contraste radiográfico).
- Exportação automática de tabelas `.tex` (IEEEtran) e gráficos `.png`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from src.dataset import load_config

logger = logging.getLogger(__name__)


# ==============================================================================
# Métricas Base e DeLong Exato
# ==============================================================================

def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    y_pred: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Calcula ROC-AUC, PR-AUC, F1-Macro, Sensibilidade e Especificidade."""
    n_classes = probs.shape[1]
    if y_pred is None:
        y_pred = probs.argmax(axis=1)

    unique_y = np.unique(y_true)
    if len(unique_y) < 2:
        roc_auc = float("nan")
        pr_auc = float("nan")
    elif n_classes == 2:
        roc_auc = float(roc_auc_score(y_true, probs[:, 1]))
        pr_auc = float(average_precision_score(y_true, probs[:, 1]))
    else:
        roc_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        y_onehot = np.eye(n_classes)[y_true]
        pr_auc = float(average_precision_score(y_onehot, probs, average="macro"))

    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if n_classes == 2:
        tn, fp, fn, tp = cm.ravel()
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    else:
        sens_list, spec_list = [], []
        total = cm.sum()
        for i in range(n_classes):
            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = total - tp - fn - fp
            sens_list.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            spec_list.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        sensitivity = float(np.mean(sens_list))
        specificity = float(np.mean(spec_list))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_macro": f1_macro,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Implementação rápida do teste de DeLong (Sun & Xu, IEEE SPL 2014)."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray) -> float:
    """Teste bilateral de DeLong para comparar duas AUCs binárias pareadas."""
    y_true = np.asarray(y_true).astype(int)
    order = np.argsort(-y_true, kind="mergesort")
    y_sorted = y_true[order]
    m = int(y_sorted.sum())
    if m == 0 or m == len(y_sorted):
        return 1.0
    preds = np.vstack([probs_a[order], probs_b[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    if var <= 1e-15:
        return 1.0
    z = diff / np.sqrt(var)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return p_val


# ==============================================================================
# Bootstrap Estratificado em Nível de Paciente
# ==============================================================================

def patient_stratified_bootstrap_ci(
    df_preds: pd.DataFrame,
    metric_fn=compute_classification_metrics,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """
    Calcula IC 95% via bootstrap estratificado em nível de paciente (re-amostra
    `patient_id` inteiros dentro de cada estrato de classe majoritária).
    """
    rng = np.random.default_rng(seed)
    prob_cols = sorted([c for c in df_preds.columns if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))

    # Mapeia cada paciente às suas linhas e estrato
    patient_groups = df_preds.groupby("patient_id").indices
    patient_strata: Dict[int, List[str]] = {}
    for pid, idxs in patient_groups.items():
        stratum = int(df_preds["y_true"].iloc[idxs].mode().iloc[0])
        patient_strata.setdefault(stratum, []).append(str(pid))

    boot_metrics: Dict[str, List[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "f1_macro": [],
        "sensitivity": [],
        "specificity": [],
    }

    y_all = df_preds["y_true"].values
    p_all = df_preds[prob_cols].values
    yp_all = df_preds["y_pred"].values

    for _ in range(n_boot):
        sampled_indices: List[int] = []
        for stratum, pids in patient_strata.items():
            chosen_pids = rng.choice(pids, size=len(pids), replace=True)
            for pid in chosen_pids:
                sampled_indices.extend(patient_groups[pid].tolist())
        idx_arr = np.asarray(sampled_indices, dtype=int)
        res = metric_fn(y_all[idx_arr], p_all[idx_arr], yp_all[idx_arr])
        for k, v in res.items():
            if np.isfinite(v):
                boot_metrics[k].append(v)

    cis: Dict[str, Tuple[float, float]] = {}
    for k, vals in boot_metrics.items():
        if vals:
            cis[k] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
        else:
            cis[k] = (float("nan"), float("nan"))
    return cis


def paired_patient_bootstrap_test(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compara dois modelos pareados por `image_id` usando:
    - Bootstrap pareado em nível de paciente (B=1000) para delta ROC-AUC e F1-Macro.
    - DeLong exato caso classificação seja binária.
    """
    merged = df_a.merge(
        df_b,
        on=["image_id", "patient_id", "y_true"],
        suffixes=("_a", "_b"),
    )
    if merged.empty:
        raise ValueError("Nenhuma amostra pareada encontrada entre os dois modelos.")

    prob_cols_a = sorted([c for c in df_a.columns if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))
    n_classes = len(prob_cols_a)
    cols_a = [f"{c}_a" for c in prob_cols_a]
    cols_b = [f"{c}_b" for c in prob_cols_a]

    y_true = merged["y_true"].values
    p_a = merged[cols_a].values
    p_b = merged[cols_b].values
    yp_a = merged["y_pred_a"].values
    yp_b = merged["y_pred_b"].values

    obs_a = compute_classification_metrics(y_true, p_a, yp_a)
    obs_b = compute_classification_metrics(y_true, p_b, yp_b)
    obs_diff_auc = obs_a["roc_auc"] - obs_b["roc_auc"]

    delong_p = float("nan")
    if n_classes == 2:
        delong_p = delong_roc_test(y_true, p_a[:, 1], p_b[:, 1])

    # Bootstrap pareado por paciente
    rng = np.random.default_rng(seed)
    patient_groups = merged.groupby("patient_id").indices
    patient_strata: Dict[int, List[str]] = {}
    for pid, idxs in patient_groups.items():
        stratum = int(merged["y_true"].iloc[idxs].mode().iloc[0])
        patient_strata.setdefault(stratum, []).append(str(pid))

    diffs_auc: List[float] = []
    diffs_f1: List[float] = []
    for _ in range(n_boot):
        sampled_idx: List[int] = []
        for _, pids in patient_strata.items():
            chosen = rng.choice(pids, size=len(pids), replace=True)
            for pid in chosen:
                sampled_idx.extend(patient_groups[pid].tolist())
        idx_arr = np.asarray(sampled_idx, dtype=int)
        m_a = compute_classification_metrics(y_true[idx_arr], p_a[idx_arr], yp_a[idx_arr])
        m_b = compute_classification_metrics(y_true[idx_arr], p_b[idx_arr], yp_b[idx_arr])
        if np.isfinite(m_a["roc_auc"]) and np.isfinite(m_b["roc_auc"]):
            diffs_auc.append(m_a["roc_auc"] - m_b["roc_auc"])
        diffs_f1.append(m_a["f1_macro"] - m_b["f1_macro"])

    diffs_auc_arr = np.asarray(diffs_auc)
    # p-valor bilateral via distribuição centrada no bootstrap
    p_boot_auc = float(
        np.mean(np.abs(diffs_auc_arr - diffs_auc_arr.mean()) >= abs(obs_diff_auc))
    ) if len(diffs_auc_arr) > 0 else 1.0
    p_boot_auc = max(p_boot_auc, 1.0 / (n_boot + 1))

    return {
        "auc_a": round(obs_a["roc_auc"], 5),
        "auc_b": round(obs_b["roc_auc"], 5),
        "delta_auc": round(obs_diff_auc, 5),
        "p_bootstrap_auc": round(p_boot_auc, 5),
        "p_delong": round(delong_p, 5) if np.isfinite(delong_p) else None,
        "f1_a": round(obs_a["f1_macro"], 5),
        "f1_b": round(obs_b["f1_macro"], 5),
        "delta_f1": round(obs_a["f1_macro"] - obs_b["f1_macro"], 5),
    }


# ==============================================================================
# Consolidação de Experimentos, Tabelas LaTeX e Figuras
# ==============================================================================

def _ensemble_seed_predictions(seed_dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """Agrega predições entre as 3 seeds por média de probabilidades para bootstrap & ROC."""
    prob_cols = sorted([c for c in seed_dfs[0].columns if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))
    base = seed_dfs[0][["image_id", "patient_id", "split", "y_true"]].copy().reset_index(drop=True)
    avg_probs = np.mean([d.sort_values("image_id")[prob_cols].values for d in seed_dfs], axis=0)
    base_sorted = base.sort_values("image_id").reset_index(drop=True)
    for i, col in enumerate(prob_cols):
        base_sorted[col] = avg_probs[:, i]
    base_sorted["y_pred"] = avg_probs.argmax(axis=1)
    if "threshold_val" in seed_dfs[0].columns and avg_probs.shape[1] == 2:
        mean_thr = float(np.mean([d["threshold_val"].iloc[0] for d in seed_dfs]))
        base_sorted["y_pred"] = (avg_probs[:, 1] >= mean_thr).astype(int)
    return base_sorted


def _format_mean_sd(vals: List[float]) -> str:
    arr = np.asarray([v for v in vals if np.isfinite(v)])
    if len(arr) == 0:
        return "--"
    if len(arr) == 1:
        return f"{arr[0]:.3f}"
    return f"{arr.mean():.3f} $\\pm$ {arr.std(ddof=1):.3f}"


def _write_latex_table(df_tex: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    """Exporta tabela formatada para padrão `IEEEtran` two-column/one-column."""
    latex_str = df_tex.to_latex(index=False, escape=False, column_format="l" + "c" * (len(df_tex.columns) - 1))
    wrapped = (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\resizebox{\\columnwidth}{!}{%\n"
        f"{latex_str}"
        "}\n"
        "\\end{table}\n"
    )
    path.write_text(wrapped, encoding="utf-8")


def run_statistical_evaluation(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Pipeline principal de avaliação estatística, subgrupos, tabelas LaTeX e gráficos."""
    output_dir = Path(cfg["project"]["output_dir"])
    pred_dir = output_dir / "predictions"
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    logs_dir = output_dir / "logs"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(pred_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Nenhum arquivo .parquet encontrado em {pred_dir}.")

    n_boot = int(cfg["evaluation"]["bootstrap_samples"])
    grouped: Dict[Tuple[str, str, str, str, str], List[pd.DataFrame]] = {}

    for pf in parquet_files:
        df_p = pd.read_parquet(pf)
        row0 = df_p.iloc[0]
        key = (
            str(row0["exp"]),
            str(row0["model"]),
            str(row0["mode"]),
            str(row0["strategy"]),
            str(row0["aug"]),
        )
        grouped.setdefault(key, []).append(df_p)

    summary_rows: List[Dict[str, Any]] = []
    ensembled_map: Dict[Tuple[str, str, str, str, str], pd.DataFrame] = {}

    for key, seed_dfs in sorted(grouped.items()):
        exp, model_name, mode, strategy, aug = key
        seed_metrics = []
        for df_s in seed_dfs:
            prob_cols = sorted([c for c in df_s.columns if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))
            m = compute_classification_metrics(
                df_s["y_true"].values,
                df_s[prob_cols].values,
                df_s["y_pred"].values,
            )
            seed_metrics.append(m)

        ens_df = _ensemble_seed_predictions(seed_dfs)
        ensembled_map[key] = ens_df
        cis = patient_stratified_bootstrap_ci(ens_df, n_boot=n_boot, seed=42)

        aucs = [m["roc_auc"] for m in seed_metrics]
        prs = [m["pr_auc"] for m in seed_metrics]
        f1s = [m["f1_macro"] for m in seed_metrics]
        sens = [m["sensitivity"] for m in seed_metrics]
        specs = [m["specificity"] for m in seed_metrics]

        summary_rows.append(
            {
                "exp": exp,
                "model": model_name,
                "mode": mode,
                "strategy": strategy,
                "aug": aug,
                "n_seeds": len(seed_dfs),
                "roc_auc_mean": float(np.nanmean(aucs)),
                "roc_auc_std": float(np.nanstd(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
                "roc_auc_ci_low": cis["roc_auc"][0],
                "roc_auc_ci_high": cis["roc_auc"][1],
                "pr_auc_mean": float(np.nanmean(prs)),
                "f1_macro_mean": float(np.nanmean(f1s)),
                "f1_macro_std": float(np.nanstd(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                "sensitivity_mean": float(np.nanmean(sens)),
                "sensitivity_std": float(np.nanstd(sens, ddof=1)) if len(sens) > 1 else 0.0,
                "specificity_mean": float(np.nanmean(specs)),
                "specificity_std": float(np.nanstd(specs, ddof=1)) if len(specs) > 1 else 0.0,
                "roc_auc_tex": f"{_format_mean_sd(aucs)} [{cis['roc_auc'][0]:.3f}, {cis['roc_auc'][1]:.3f}]",
                "f1_tex": _format_mean_sd(f1s),
                "sens_tex": _format_mean_sd(sens),
                "spec_tex": _format_mean_sd(specs),
            }
        )

    df_summary = pd.DataFrame(summary_rows).sort_values(["exp", "roc_auc_mean"], ascending=[True, False])
    df_summary.to_csv(tables_dir / "main_results.csv", index=False)

    # Tabela LaTeX principal
    tex_main = df_summary[["exp", "model", "mode", "strategy", "aug", "roc_auc_tex", "f1_tex", "sens_tex", "spec_tex"]].copy()
    tex_main.columns = ["Block", "Model", "Regime", "Strategy", "Aug", "ROC-AUC (95\\% CI)", "F1-Macro", "Sens.", "Spec."]
    tex_main = tex_main.replace("_", "\\_", regex=True)
    _write_latex_table(
        tex_main,
        tables_dir / "table_main_results.tex",
        caption="Main quantitative results across 3 seeds (Mean $\\pm$ SD) with 95\\% patient-level bootstrap CI.",
        label="tab:main_results",
    )

    # ==========================================================================
    # Testes Pareados (DeLong / Bootstrap Pareado)
    # ==========================================================================
    def _find_key(exp_prefix: Optional[str] = None, model: Optional[str] = None, mode: Optional[str] = None, strategy: Optional[str] = None, aug: Optional[str] = None) -> Optional[Tuple[str, str, str, str, str]]:
        cands = []
        for k in ensembled_map:
            if exp_prefix and not k[0].startswith(exp_prefix):
                continue
            if model and k[1] != model:
                continue
            if mode and k[2] != mode:
                continue
            if strategy and k[3] != strategy:
                continue
            if aug and k[4] != aug:
                continue
            cands.append(k)
        if not cands:
            return None
        # Se houver mais de um, retorna o de maior ROC-AUC
        return max(cands, key=lambda k: df_summary[(df_summary["exp"] == k[0]) & (df_summary["model"] == k[1]) & (df_summary["mode"] == k[2]) & (df_summary["strategy"] == k[3]) & (df_summary["aug"] == k[4])]["roc_auc_mean"].iloc[0])

    # Melhor modelo global (excluindo baselines TP1)
    dl_rows = df_summary[df_summary["exp"] != "bloco0_tp1"]
    best_row = dl_rows.sort_values("roc_auc_mean", ascending=False).iloc[0] if not dl_rows.empty else df_summary.iloc[0]
    best_key = (best_row["exp"], best_row["model"], best_row["mode"], best_row["strategy"], best_row["aug"])

    comparisons = [
        ("ConvNeXt: FT vs Frozen", _find_key("blocoA", "convnext_tiny", "finetune"), _find_key("blocoA", "convnext_tiny", "frozen")),
        ("DINOv2: FT vs Frozen", _find_key("blocoA", "vit_base_patch14_dinov2", "finetune"), _find_key("blocoA", "vit_base_patch14_dinov2", "frozen")),
        ("ConvNeXt FT vs Swin FT", _find_key("blocoA", "convnext_tiny", "finetune"), _find_key("blocoA", "swin_tiny_patch4_window7_224", "finetune")),
        ("DINOv2 FT vs ConvNeXt FT", _find_key("blocoA", "vit_base_patch14_dinov2", "finetune"), _find_key("blocoA", "convnext_tiny", "finetune")),
        ("RAD-DINO FT vs DINOv2 FT", _find_key("blocoA", "rad_dino", "finetune"), _find_key("blocoA", "vit_base_patch14_dinov2", "finetune")),
        ("FT Strategy: Cosine vs ConstLR", _find_key("blocoB", strategy="cosine_warmup"), _find_key("blocoB", strategy="const_lr")),
        ("FT Strategy: LP-FT/LLRD vs Cosine", _find_key("blocoB", strategy="lp_ft_or_llrd") or _find_key("blocoB", strategy="lp_ft") or _find_key("blocoB", strategy="llrd"), _find_key("blocoB", strategy="cosine_warmup")),
        ("Aug: Principal vs None", _find_key("blocoC", aug="principal"), _find_key("blocoC", aug="none")),
        ("Aug: Principal vs Alternativa", _find_key("blocoC", aug="principal"), _find_key("blocoC", aug="alternativa")),
        ("Best DL vs Classic TP1 (HOG+LGBM)", best_key, _find_key("bloco0", "classic_hog_lgbm")),
        ("Best DL vs Dummy TP1", best_key, _find_key("bloco0", "dummy_trivial")),
    ]

    pairwise_records: List[Dict[str, Any]] = []
    for comp_name, k_a, k_b in comparisons:
        if k_a is None or k_b is None:
            continue
        res = paired_patient_bootstrap_test(ensembled_map[k_a], ensembled_map[k_b], n_boot=n_boot, seed=42)
        res["comparison"] = comp_name
        res["model_a"] = f"{k_a[1]}({k_a[2]},{k_a[3]},{k_a[4]})"
        res["model_b"] = f"{k_b[1]}({k_b[2]},{k_b[3]},{k_b[4]})"
        pairwise_records.append(res)

    df_pair = pd.DataFrame(pairwise_records)
    if not df_pair.empty:
        df_pair.to_csv(tables_dir / "pairwise_tests.csv", index=False)
        tex_pair = df_pair[["comparison", "auc_a", "auc_b", "delta_auc", "p_bootstrap_auc", "p_delong"]].copy()
        tex_pair.columns = ["Comparison", "AUC A", "AUC B", "$\\Delta$AUC", "$p$ (Boot.)", "$p$ (DeLong)"]
        tex_pair = tex_pair.fillna("--")
        _write_latex_table(
            tex_pair,
            tables_dir / "table_pairwise_tests.tex",
            caption="Paired patient-level statistical significance tests (Bootstrap $B=1000$ and DeLong).",
            label="tab:pairwise_tests",
        )

    # ==========================================================================
    # Análise Estratificada por Subgrupo (Melhor Modelo)
    # ==========================================================================
    split_csv = output_dir / "splits" / "patient_split.csv"
    df_split = pd.read_csv(split_csv)
    best_ens = ensembled_map[best_key].merge(df_split, on=["image_id", "patient_id"], how="left", suffixes=("", "_meta"))

    subgroup_rows: List[Dict[str, Any]] = []
    prob_cols = sorted([c for c in best_ens.columns if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))

    # 1) Estratos por metadados clínicos se disponíveis
    candidate_strata: List[str] = []
    for col in ["sex", "gender", "view", "view_position", "dataset", "source"]:
        if col in best_ens.columns and best_ens[col].astype(str).nunique() > 1:
            candidate_strata.append(col)

    if "age" in best_ens.columns and pd.to_numeric(best_ens["age"], errors="coerce").notna().sum() > 20:
        ages = pd.to_numeric(best_ens["age"], errors="coerce")
        best_ens["age_group"] = pd.cut(ages, bins=[0, 49, 69, 120], labels=["<50", "50-69", ">=70"]).astype(str)
        candidate_strata.append("age_group")

    # 2) Estrato proxy por resolução original da radiografia (sempre disponível)
    if "orig_width" in best_ens.columns and best_ens["orig_width"].nunique() > 1:
        med_w = float(best_ens["orig_width"].median())
        best_ens["resolution_stratum"] = np.where(best_ens["orig_width"] >= med_w, f">={int(med_w)}px", f"<{int(med_w)}px")
        candidate_strata.append("resolution_stratum")

    for strat_col in candidate_strata:
        for val, sub in best_ens.groupby(strat_col):
            if len(sub) < 10 or sub["y_true"].nunique() < 2:
                continue
            m = compute_classification_metrics(sub["y_true"].values, sub[prob_cols].values, sub["y_pred"].values)
            subgroup_rows.append(
                {
                    "stratum_type": strat_col,
                    "subgroup": str(val),
                    "n_images": int(len(sub)),
                    "n_patients": int(sub["patient_id"].nunique()),
                    **{k: round(v, 4) for k, v in m.items()},
                }
            )

    # 3) Desempenho por classe (One-vs-Rest)
    if "label_raw" in best_ens.columns:
        for cls_id in sorted(best_ens["y_true"].unique()):
            cls_name = best_ens[best_ens["y_true"] == cls_id]["label_raw"].iloc[0]
            y_bin = (best_ens["y_true"].values == cls_id).astype(int)
            p_bin = best_ens[f"prob_{cls_id}"].values
            yp_bin = (best_ens["y_pred"].values == cls_id).astype(int)
            auc_ovr = float(roc_auc_score(y_bin, p_bin)) if len(np.unique(y_bin)) > 1 else float("nan")
            f1_ovr = float(f1_score(y_bin, yp_bin, zero_division=0))
            cm = confusion_matrix(y_bin, yp_bin, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            subgroup_rows.append(
                {
                    "stratum_type": "class_ovr",
                    "subgroup": str(cls_name),
                    "n_images": int(y_bin.sum()),
                    "n_patients": int(best_ens[y_bin == 1]["patient_id"].nunique()),
                    "roc_auc": round(auc_ovr, 4),
                    "pr_auc": round(float(average_precision_score(y_bin, p_bin)), 4),
                    "f1_macro": round(f1_ovr, 4),
                    "sensitivity": round(float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0, 4),
                    "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4),
                }
            )

    df_sub = pd.DataFrame(subgroup_rows)
    if not df_sub.empty:
        df_sub.to_csv(tables_dir / "subgroup_analysis.csv", index=False)
        tex_sub = df_sub[["stratum_type", "subgroup", "n_images", "roc_auc", "f1_macro", "sensitivity", "specificity"]].copy()
        tex_sub.columns = ["Stratum", "Subgroup", "N", "ROC-AUC", "F1", "Sens.", "Spec."]
        tex_sub = tex_sub.replace("_", "\\_", regex=True)
        best_model_escaped = str(best_key[1]).replace("_", "\\_")
        _write_latex_table(
            tex_sub,
            tables_dir / "table_subgroups.tex",
            caption=f"Stratified subgroup evaluation for best model ({best_model_escaped}).",
            label="tab:subgroups",
        )

    # ==========================================================================
    # Figuras de Curvas ROC e Barras de Ablação
    # ==========================================================================
    _plot_roc_comparison(ensembled_map, df_summary, figures_dir / "roc_curves_comparison.png")
    _plot_ablation_bars(df_summary, figures_dir / "ablation_bars.png")
    _plot_training_curves(logs_dir, figures_dir / "training_curves.png")

    return {
        "best_model": best_key,
        "num_configs_evaluated": len(summary_rows),
        "tables_dir": str(tables_dir),
        "figures_dir": str(figures_dir),
    }


def _plot_roc_comparison(
    ensembled_map: Dict[Tuple[str, str, str, str, str], pd.DataFrame],
    df_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plota curvas ROC comparativas (Bloco A + Melhor TP1 Baseline)."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    target_exps = df_summary[df_summary["exp"].isin(["bloco0_tp1", "blocoA"])].copy()

    for _, row in target_exps.iterrows():
        key = (row["exp"], row["model"], row["mode"], row["strategy"], row["aug"])
        df_e = ensembled_map[key]
        prob_cols = sorted([c for c in df_e.columns if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))
        y_true = df_e["y_true"].values
        probs = df_e[prob_cols].values
        label_str = f"{row['model']} ({row['mode']}) | AUC={row['roc_auc_mean']:.3f}"

        if probs.shape[1] == 2:
            fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
        else:
            # Macro-average ROC para multiclasse
            mean_fpr = np.linspace(0, 1, 200)
            tprs = []
            for c_i in range(probs.shape[1]):
                y_bin = (y_true == c_i).astype(int)
                if len(np.unique(y_bin)) < 2:
                    continue
                fpr_c, tpr_c, _ = roc_curve(y_bin, probs[:, c_i])
                tprs.append(np.interp(mean_fpr, fpr_c, tpr_c))
            fpr = mean_fpr
            tpr = np.mean(tprs, axis=0) if tprs else mean_fpr
        ax.plot(fpr, tpr, lw=1.8, label=label_str)

    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_xlabel("1 - Especificidade (FPR)")
    ax.set_ylabel("Sensibilidade (TPR)")
    ax.set_title("Curvas ROC Comparativas (Média das 3 Seeds)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def _plot_ablation_bars(df_summary: pd.DataFrame, out_path: Path) -> None:
    """Gera gráfico comparativo dos Blocos A, B e C com barras de erro (DP)."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    blocks = [("blocoA", "Bloco A: Transfer Learning"), ("blocoB", "Bloco B: Estratégia FT"), ("blocoC", "Bloco C: Data Augmentation")]

    for ax, (b_name, title) in zip(axes, blocks):
        sub = df_summary[df_summary["exp"] == b_name]
        if sub.empty:
            ax.set_title(f"{title}\n(sem dados)")
            continue
        if b_name == "blocoA":
            labels = [f"{r['model']}\n({r['mode']})" for _, r in sub.iterrows()]
        elif b_name == "blocoB":
            labels = [r["strategy"] for _, r in sub.iterrows()]
        else:
            labels = [r["aug"] for _, r in sub.iterrows()]

        means = sub["roc_auc_mean"].values
        stds = sub["roc_auc_std"].values
        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color="#2B5B84", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(max(0.4, float(np.min(means) - 0.12)), 1.02)
        ax.grid(axis="y", alpha=0.25)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2.0, m + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=8)

    axes[0].set_ylabel("ROC-AUC (Média ± DP)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def _plot_training_curves(logs_dir: Path, out_path: Path) -> None:
    """Plota curvas de convergência (val_roc_auc por época) para o Bloco A (seed 42)."""
    json_files = sorted(logs_dir.glob("blocoA_*_seed42.json"))
    if not json_files:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        hist = data.get("history", [])
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        aucs = [h["val_roc_auc"] for h in hist]
        ax.plot(epochs, aucs, marker="o", ms=3.5, label=f"{data['model']} ({data['mode']})")
    ax.set_xlabel("Época")
    ax.set_ylabel("Validação ROC-AUC")
    ax.set_title("Curvas de Convergência na Validação (Seed 42)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Avaliação estatística e geração de tabelas/figuras AP2.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    res = run_statistical_evaluation(cfg)
    logger.info("Avaliação estatística concluída: %s", res)


if __name__ == "__main__":
    main()
