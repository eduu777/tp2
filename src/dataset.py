"""
Módulo de ingestão, verificação de integridade, split por paciente e DataLoader
para radiografias de tórax (CXR) no contexto COVID-19.

Garante:
- Uso de 100% dos dados oficiais válidos (proibida subamostragem).
- Log completo de arquivos corrompidos em `outputs/logs/corrupted_files.json`.
- Zero vazamento via `StratifiedGroupKFold` agrupado estritamente por `patient_id`
  (ou `StudyInstanceUID` caso `patient_id` não exista).
- Conversão segura de escala de cinza (1 canal, incluindo DICOM MONOCHROME1/2)
  para RGB (3 canais replicados) compatível com ImageNet e RAD-DINO.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable: Any, **_kwargs: Any) -> Any:  # type: ignore[misc]
        return iterable

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}


def load_config(config_path: str | Path = "configs/default.yaml") -> Dict[str, Any]:
    """Carrega o arquivo de configuração YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_data_root(cfg: Dict[str, Any], data_dir_override: Optional[str] = None) -> Path:
    """
    Resolve o diretório raiz dos dados:
    1. `--data-dir` explícito
    2. `/kaggle/input/siim-covid19-detection` (`input_root`)
    3. `/kaggle/input` (`fallback_kaggle_root`, caso montado em subpasta alternativa)
    4. `data/` (`local_fallback_dir`)
    """
    if data_dir_override:
        p = Path(data_dir_override)
        if p.exists():
            return p
        raise FileNotFoundError(f"Diretório especificado em --data-dir não existe: {p}")

    kaggle_root = Path(cfg["data"]["input_root"])
    if kaggle_root.exists() and any(kaggle_root.iterdir()):
        return kaggle_root

    fallback_kaggle = Path(cfg["data"].get("fallback_kaggle_root", "/kaggle/input"))
    if fallback_kaggle.exists() and any(fallback_kaggle.iterdir()):
        return fallback_kaggle

    fallback = Path(cfg["data"]["local_fallback_dir"])
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        f"Nenhum diretório de dados encontrado em '{kaggle_root}', '{fallback_kaggle}' nem em '{fallback}'."
    )


def _dicom_scalar(ds: Any, attr: str, default: float) -> float:
    """Extrai valor escalar seguro de tag DICOM (trata MultiValue, string ou ausência)."""
    val = getattr(ds, attr, None)
    if val is None or val == "":
        return default
    try:
        if isinstance(val, (list, tuple)) or hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
            val = list(val)[0]
        return float(val)
    except Exception:
        return default


def read_cxr_grayscale(image_path: str | Path) -> np.ndarray:
    """
    Lê uma radiografia de tórax (DICOM .dcm ou PNG/JPG/TIFF) e retorna array uint8 (H, W) em escala de cinza.
    Para DICOMs do desafio SIIM-FISABIO-RSNA COVID-19:
    - Aplica `RescaleSlope` e `RescaleIntercept` (Modality LUT).
    - Trata `PhotometricInterpretation == MONOCHROME1` invertendo a polaridade para que
      estruturas densas (osso/opacidade pulmonar) permaneçam claras.
    """
    path = Path(image_path)
    suffix = path.suffix.lower()

    if suffix == ".dcm":
        import pydicom

        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)

        # 1) Aplica RescaleSlope / RescaleIntercept (Modality LUT)
        slope = _dicom_scalar(ds, "RescaleSlope", 1.0)
        intercept = _dicom_scalar(ds, "RescaleIntercept", 0.0)
        arr = arr * slope + intercept

        # 2) Inverte MONOCHROME1 (0 = branco -> 0 = preto, padrão MONOCHROME2)
        photometric = str(getattr(ds, "PhotometricInterpretation", "")).strip().upper()
        if photometric == "MONOCHROME1":
            arr = np.max(arr) - arr

        arr_min, arr_max = float(np.min(arr)), float(np.max(arr))
        if arr_max > arr_min:
            arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
        else:
            arr = np.zeros_like(arr)
        return arr.astype(np.uint8)

    # Tenta leitura via OpenCV primeiro; se falhar, fallback via PIL
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        with Image.open(path) as pil_img:
            img = np.array(pil_img)

    if img is None or img.size == 0:
        raise ValueError(f"Imagem vazia ou ilegível: {path}")

    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = img[:, :, 0]

    if img.dtype != np.uint8:
        img_f = img.astype(np.float32)
        lo, hi = float(np.min(img_f)), float(np.max(img_f))
        if hi > lo:
            img = ((img_f - lo) / (hi - lo) * 255.0).astype(np.uint8)
        else:
            img = np.zeros_like(img_f, dtype=np.uint8)

    return img


def grayscale_to_rgb(gray_img: np.ndarray) -> np.ndarray:
    """Converte radiografia em escala de cinza (H, W) para 3 canais RGB replicados (H, W, 3)."""
    if gray_img.ndim == 2:
        return np.stack([gray_img, gray_img, gray_img], axis=-1)
    if gray_img.ndim == 3 and gray_img.shape[2] == 1:
        return np.repeat(gray_img, 3, axis=-1)
    return gray_img


def _index_all_images(root: Path) -> Dict[str, List[Path]]:
    """Indexa todas as imagens sob `root` por stem e nome completo para resolução rápida."""
    by_stem: Dict[str, List[Path]] = {}
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            p = Path(dirpath) / fname
            if p.suffix.lower() in IMAGE_EXTENSIONS:
                by_stem.setdefault(p.stem, []).append(p)
                by_stem.setdefault(p.name, []).append(p)
    return by_stem


def _resolve_image_path(
    raw_val: str,
    root: Path,
    image_index: Dict[str, List[Path]],
) -> Optional[Path]:
    """Resolve um identificador/caminho relativo vindo de CSV para um Path absoluto válido."""
    raw_str = str(raw_val).strip()
    if not raw_str:
        return None

    direct = Path(raw_str)
    if direct.is_file():
        return direct

    rel = root / raw_str
    if rel.is_file():
        return rel

    # Tenta remover sufixos comuns (ex: _image em SIIM) ou usar apenas o stem
    candidates = [raw_str, Path(raw_str).name, Path(raw_str).stem]
    if raw_str.endswith("_image"):
        candidates.append(raw_str[: -len("_image")])

    for cand in candidates:
        hits = image_index.get(cand)
        if hits:
            return hits[0]
    return None


def _detect_siim_format(
    csv_files: List[Path],
    root: Path,
    image_index: Dict[str, List[Path]],
    cfg: Optional[Dict[str, Any]] = None,
) -> Optional[pd.DataFrame]:
    """
    Detecta formato oficial SIIM-FISABIO-RSNA COVID-19 Detection:
    - `train_study_level.csv` (4 classes em nível de estudo)
    - `train_image_level.csv` (`id`, `boxes`, `label`, `StudyInstanceUID`)
    Agrupa estritamente por `StudyInstanceUID` e preserva a coluna `boxes` para Pointing Game.
    """
    study_csv = next((p for p in csv_files if p.name.lower() == "train_study_level.csv"), None)
    if study_csv is None:
        study_csv = next((p for p in csv_files if "study_level" in p.name.lower()), None)
    image_csv = next((p for p in csv_files if p.name.lower() == "train_image_level.csv"), None)
    if image_csv is None:
        image_csv = next((p for p in csv_files if "image_level" in p.name.lower()), None)
    if study_csv is None or image_csv is None:
        return None

    df_study = pd.read_csv(study_csv)
    df_img = pd.read_csv(image_csv)

    study_cols = (
        cfg["data"]["siim"]["classes"]
        if cfg and "siim" in cfg.get("data", {})
        else [
            "Negative for Pneumonia",
            "Typical Appearance",
            "Indeterminate Appearance",
            "Atypical Appearance",
        ]
    )
    if not all(c in df_study.columns for c in study_cols):
        return None

    # Indexa preferencialmente a subpasta `train/` se existir para evitar colisão com `test/` sem rótulos
    train_subdir = root / "train"
    siim_index = _index_all_images(train_subdir) if train_subdir.is_dir() else image_index

    df_study = df_study.copy()
    df_study["StudyInstanceUID"] = df_study["id"].astype(str).str.replace("_study", "", regex=False)
    label_idx = df_study[study_cols].values.argmax(axis=1)
    df_study["study_label"] = label_idx
    df_study["label_name"] = [study_cols[i] for i in label_idx]

    df_img = df_img.copy()
    df_img["image_id"] = df_img["id"].astype(str).str.replace("_image", "", regex=False)
    if "label" in df_img.columns:
        df_img = df_img.rename(columns={"label": "image_level_label"})
    merged = df_img.merge(
        df_study[["StudyInstanceUID", "study_label", "label_name"]],
        on="StudyInstanceUID",
        how="inner",
    )

    records: List[Dict[str, Any]] = []
    for _, row in merged.iterrows():
        img_id = str(row["image_id"])
        img_path = _resolve_image_path(img_id, root, siim_index)
        records.append(
            {
                "image_id": img_id,
                "patient_id": str(row["StudyInstanceUID"]),
                "study_id": str(row["StudyInstanceUID"]),
                "filepath": str(img_path) if img_path else "",
                "label_raw": str(row["label_name"]),
                "label": int(row["study_label"]),
                "boxes": str(row["boxes"]) if "boxes" in row and pd.notna(row["boxes"]) else "",
                "image_level_label": str(row["image_level_label"])
                if "image_level_label" in row and pd.notna(row["image_level_label"])
                else "",
                "source_split": "train",
                "patient_id_inferred": False,
            }
        )
    return pd.DataFrame(records)


def _detect_generic_csv(
    csv_files: List[Path],
    root: Path,
    image_index: Dict[str, List[Path]],
    cfg: Dict[str, Any],
) -> Optional[pd.DataFrame]:
    """Detecta automaticamente CSVs tabulares genéricos de datasets CXR COVID-19."""
    # Prioriza arquivos com nomes sugestivos
    priority_keywords = ["train", "metadata", "labels", "covid", "manifest", "data"]
    sorted_csvs = sorted(
        csv_files,
        key=lambda p: (
            0 if any(k in p.name.lower() for k in priority_keywords) else 1,
            -p.stat().st_size,
        ),
    )

    path_cands = cfg["data"]["path_candidates"]
    label_cands = cfg["data"]["label_candidates"]
    pid_cands = cfg["data"]["patient_id_candidates"]

    dfs: List[pd.DataFrame] = []
    for csv_path in sorted_csvs:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if len(df) < 10:
            continue

        cols_lower = {c.lower(): c for c in df.columns}
        path_col = next((cols_lower[c.lower()] for c in path_cands if c.lower() in cols_lower), None)
        label_col = next((cols_lower[c.lower()] for c in label_cands if c.lower() in cols_lower), None)

        # Suporte a one-hot multiclasse se não houver coluna única
        siim_cols = [
            "Negative for Pneumonia",
            "Typical Appearance",
            "Indeterminate Appearance",
            "Atypical Appearance",
        ]
        if path_col is None:
            continue

        if label_col is None and all(c in df.columns for c in siim_cols):
            df = df.copy()
            idx = df[siim_cols].values.argmax(axis=1)
            df["_auto_label"] = [siim_cols[i] for i in idx]
            label_col = "_auto_label"
        elif label_col is None:
            continue

        pid_col = next((cols_lower[c.lower()] for c in pid_cands if c.lower() in cols_lower), None)
        source_split = "test" if "test" in csv_path.name.lower() else "train"

        # Verifica colunas extras úteis para estratificação e Pointing Game
        opt_meta = {}
        for meta_key in ["age", "sex", "gender", "view", "view_position", "modality", "dataset", "source", "boxes"]:
            if meta_key in cols_lower:
                opt_meta[meta_key] = cols_lower[meta_key]

        records: List[Dict[str, Any]] = []
        for idx_row, row in df.iterrows():
            raw_p = str(row[path_col])
            resolved = _resolve_image_path(raw_p, root, image_index)
            pid = str(row[pid_col]) if pid_col and pd.notna(row[pid_col]) else f"{csv_path.stem}_{idx_row}"
            rec: Dict[str, Any] = {
                "image_id": Path(raw_p).stem,
                "patient_id": pid,
                "study_id": str(row[cols_lower["studyinstanceuid"]])
                if "studyinstanceuid" in cols_lower and pd.notna(row[cols_lower["studyinstanceuid"]])
                else pid,
                "filepath": str(resolved) if resolved else "",
                "label_raw": str(row[label_col]),
                "source_split": source_split,
                "patient_id_inferred": pid_col is None,
            }
            for m_k, orig_c in opt_meta.items():
                rec[m_k] = row[orig_c] if pd.notna(row[orig_c]) else ""
            records.append(rec)

        part_df = pd.DataFrame(records)
        valid_hits = (part_df["filepath"] != "").sum()
        if valid_hits > 0:
            dfs.append(part_df)
            if source_split == "train" and len(dfs) == 1:
                # Continua verificando caso haja um CSV de test separado
                continue

    if not dfs:
        return None
    combined = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["filepath"])
    return combined


def _detect_folder_structure(root: Path) -> Optional[pd.DataFrame]:
    """Fallback caso o dataset esteja organizado em pastas por classe (ex: COVID/, Normal/, Viral Pneumonia/)."""
    ignore_dirs = {"masks", "mask", "annotations", "metadata", "__macosx"}
    records: List[Dict[str, Any]] = []
    for dirpath, _, filenames in os.walk(root):
        p_dir = Path(dirpath)
        if any(part.lower() in ignore_dirs for part in p_dir.parts):
            continue
        img_files = [f for f in filenames if Path(f).suffix.lower() in IMAGE_EXTENSIONS]
        if not img_files:
            continue
        class_name = p_dir.name
        # Ignora se o nome da pasta for apenas 'images' e usa o pai
        if class_name.lower() in {"images", "img", "train", "val", "test"} and p_dir.parent != root:
            parent_name = p_dir.parent.name
            if parent_name.lower() not in {"input", "kaggle", "data"}:
                class_name = parent_name
        source_split = "test" if "test" in [part.lower() for part in p_dir.parts] else "train"
        for fname in img_files:
            fpath = p_dir / fname
            stem = fpath.stem
            # Heurística comum em CXR (ex: patient123_image1 -> patient123)
            pid = stem.split("_")[0] if "_" in stem else stem
            records.append(
                {
                    "image_id": stem,
                    "patient_id": pid,
                    "study_id": pid,
                    "filepath": str(fpath),
                    "label_raw": class_name,
                    "source_split": source_split,
                    "patient_id_inferred": True,
                }
            )
    if not records:
        return None
    return pd.DataFrame(records)


def discover_and_prepare_dataset(
    cfg: Dict[str, Any],
    data_dir_override: Optional[str] = None,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, Dict[int, str], Dict[str, Any]]:
    """
    Descobre automaticamente o dataset em `/kaggle/input` (ou fallback),
    valida 100% das imagens (registrando corrompidas), aplica `StratifiedGroupKFold`
    sem vazamento de paciente e salva `outputs/splits/patient_split.csv`.
    """
    output_dir = Path(cfg["project"]["output_dir"])
    splits_dir = output_dir / "splits"
    logs_dir = output_dir / "logs"
    splits_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    split_csv_path = splits_dir / "patient_split.csv"
    label_map_path = splits_dir / "label_mapping.json"
    corrupted_log_path = logs_dir / "corrupted_files.json"

    if split_csv_path.exists() and label_map_path.exists() and not force_rebuild:
        df_cached = pd.read_csv(split_csv_path)
        with open(label_map_path, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
        idx_to_label = {int(k): v for k, v in raw_map.items()}
        has_official_test = bool((df_cached["split"] == "test").any())
        summary = {
            "num_images": int(len(df_cached)),
            "num_patients": int(df_cached["patient_id"].nunique()),
            "num_studies": int(df_cached["study_id"].nunique()),
            "num_classes": int(len(idx_to_label)),
            "class_distribution": df_cached["label_raw"].value_counts().to_dict(),
            "split_counts": df_cached["split"].value_counts().to_dict(),
            "has_official_test": has_official_test,
            "eval_split": "test" if has_official_test else "val",
            "cached": True,
        }
        return df_cached, idx_to_label, summary

    root = resolve_data_root(cfg, data_dir_override)
    logger.info("Escaneando dataset em: %s", root)

    csv_files = list(root.rglob("*.csv"))
    image_index = _index_all_images(root)

    df_raw = _detect_siim_format(csv_files, root, image_index, cfg=cfg)
    detection_mode = "siim_official"
    if df_raw is None:
        df_raw = _detect_generic_csv(csv_files, root, image_index, cfg)
        detection_mode = "generic_csv"
    if df_raw is None:
        df_raw = _detect_folder_structure(root)
        detection_mode = "folder_hierarchy"

    if df_raw is None or df_raw.empty:
        raise RuntimeError(
            f"Não foi possível detectar CSVs ou pastas de imagens válidas em {root}."
        )

    # Normaliza mapeamento de classes (preserva ordem canônica SIIM quando aplicável)
    if detection_mode == "siim_official":
        siim_order = cfg["data"]["siim"]["classes"]
        label_to_idx = {name: i for i, name in enumerate(siim_order)}
        idx_to_label = {i: name for name, i in label_to_idx.items()}
        df_raw["label"] = df_raw["label_raw"].astype(str).map(label_to_idx)
    else:
        unique_labels = sorted(df_raw["label_raw"].astype(str).unique().tolist())
        label_to_idx = {name: i for i, name in enumerate(unique_labels)}
        idx_to_label = {i: name for name, i in label_to_idx.items()}
        df_raw["label"] = df_raw["label_raw"].astype(str).map(label_to_idx)

    # Verifica 100% dos arquivos (proibido subamostragem; remove apenas corrompidos/inexistentes)
    corrupted_records: List[Dict[str, str]] = []
    valid_rows: List[int] = []
    img_widths: List[int] = []
    img_heights: List[int] = []

    for idx_row, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc="Auditando imagens"):
        fpath = str(row["filepath"])
        if not fpath or not Path(fpath).is_file():
            corrupted_records.append(
                {
                    "image_id": str(row.get("image_id", idx_row)),
                    "filepath": fpath,
                    "reason": "file_not_found",
                }
            )
            continue
        try:
            gray = read_cxr_grayscale(fpath)
            h, w = gray.shape[:2]
            if h < 16 or w < 16:
                raise ValueError(f"Dimensões inválidas ({h}x{w})")
            valid_rows.append(idx_row)
            img_heights.append(int(h))
            img_widths.append(int(w))
        except Exception as exc:
            corrupted_records.append(
                {
                    "image_id": str(row.get("image_id", idx_row)),
                    "filepath": fpath,
                    "reason": repr(exc),
                }
            )

    with open(corrupted_log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total_scanned": int(len(df_raw)),
                "total_corrupted": int(len(corrupted_records)),
                "corrupted_files": corrupted_records,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    df_valid = df_raw.loc[valid_rows].copy().reset_index(drop=True)
    df_valid["orig_height"] = img_heights
    df_valid["orig_width"] = img_widths

    if df_valid.empty:
        raise RuntimeError("Nenhuma imagem válida restou após verificação de integridade.")

    # Separa eventual conjunto de teste oficial com rótulos válidos
    has_official_test = bool((df_valid["source_split"] == "test").any())
    df_trainval = df_valid[df_valid["source_split"] != "test"].copy().reset_index(drop=True)
    df_test = df_valid[df_valid["source_split"] == "test"].copy().reset_index(drop=True)

    # Split rigoroso em nível de paciente usando StratifiedGroupKFold(n_splits=5)
    n_splits = int(cfg["data"]["n_splits"])
    val_fold = int(cfg["data"]["val_fold"])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)

    df_trainval["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(df_trainval, df_trainval["label"], groups=df_trainval["patient_id"])
    ):
        df_trainval.loc[val_idx, "fold"] = fold_idx

    df_trainval["split"] = np.where(df_trainval["fold"] == val_fold, "val", "train")

    if has_official_test and not df_test.empty:
        df_test["fold"] = -1
        df_test["split"] = "test"
        # Garante zero vazamento caso paciente do test apareça no trainval
        test_pids = set(df_test["patient_id"].astype(str))
        leak_mask = df_trainval["patient_id"].astype(str).isin(test_pids)
        if leak_mask.any():
            logger.warning(
                "Removendo %d amostras de train/val para evitar vazamento com teste oficial.",
                int(leak_mask.sum()),
            )
            df_trainval = df_trainval[~leak_mask].reset_index(drop=True)
        df_final = pd.concat([df_trainval, df_test], ignore_index=True)
    else:
        df_final = df_trainval

    df_final.to_csv(split_csv_path, index=False)
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(idx_to_label, f, indent=2, ensure_ascii=False)

    # Verificação explícita de zero vazamento entre splits
    train_pids = set(df_final[df_final["split"] == "train"]["patient_id"].astype(str))
    val_pids = set(df_final[df_final["split"] == "val"]["patient_id"].astype(str))
    assert train_pids.isdisjoint(val_pids), "VAZAMENTO DETECTADO entre train e val!"

    summary = {
        "detection_mode": detection_mode,
        "data_root": str(root),
        "num_images": int(len(df_final)),
        "num_corrupted_excluded": int(len(corrupted_records)),
        "num_patients": int(df_final["patient_id"].nunique()),
        "num_studies": int(df_final["study_id"].nunique()),
        "num_classes": int(len(idx_to_label)),
        "class_distribution": df_final["label_raw"].value_counts().to_dict(),
        "split_counts": df_final["split"].value_counts().to_dict(),
        "has_official_test": has_official_test,
        "eval_split": "test" if has_official_test else "val",
        "cached": False,
    }
    return df_final, idx_to_label, summary


class CXRDataset(Dataset):
    """Dataset PyTorch para radiografias de tórax (1->3 canais RGB + Albumentations)."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: Optional[Any] = None,
        return_meta: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Any:
        row = self.df.iloc[idx]
        gray = read_cxr_grayscale(row["filepath"])
        rgb = grayscale_to_rgb(gray)

        if self.transform is not None:
            augmented = self.transform(image=rgb)
            tensor_img = augmented["image"]
        else:
            tensor_img = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0

        label = int(row["label"])
        if self.return_meta:
            meta = {
                "image_id": str(row["image_id"]),
                "patient_id": str(row["patient_id"]),
                "filepath": str(row["filepath"]),
                "split": str(row["split"]),
            }
            return tensor_img, label, meta
        return tensor_img, label


def build_dataloaders(
    df: pd.DataFrame,
    train_transform: Any,
    eval_transform: Any,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """Constrói DataLoaders de train, val e (se existir) test."""
    loaders: Dict[str, DataLoader] = {}
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        if sub.empty:
            continue
        is_train = split_name == "train"
        ds = CXRDataset(
            sub,
            transform=train_transform if is_train else eval_transform,
            return_meta=not is_train,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=is_train and len(sub) > batch_size,
        )
    return loaders
