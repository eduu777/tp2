# AP2 — COVID-19 Chest X-Ray: Transfer Learning, Data Augmentation & Explainable AI

Repositório oficial do **Trabalho Prático 2 — Grupo G4** (`https://github.com/eduu777/tp2`), desenvolvido para classificação multiclasse de radiografias de tórax no desafio oficial **RSNA 2021 / SIIM-FISABIO-RSNA COVID-19 Detection** (`/kaggle/input/siim-covid19-detection`, GPU **T4 / P100**), com protocolo científico rigoroso, prevenção estrita de vazamento por `StudyInstanceUID`, ablações sistemáticas, testes estatísticos pareados e interpretabilidade auditada.

- **Anexo A (Declaração de Contribuição — Grupo G4):** [TP2_G4_contribuicao.md](TP2_G4_contribuicao.md)

---

## Estrutura do Repositório

```text
tp2/
├── configs/
│   └── default.yaml                         # Hiperparâmetros, seeds [42, 123, 2026], /kaggle/input/siim-covid19-detection
├── src/
│   ├── __init__.py
│   ├── dataset.py                           # SIIM train_study_level + train_image_level, pydicom (RescaleSlope/Intercept + MONOCHROME1), StratifiedGroupKFold por StudyInstanceUID
│   ├── baselines_tp1.py                     # DummyClassifier(prior) + Pipeline Clássico (HOG/Hist + LightGBM)
│   ├── augmentations.py                     # Albumentations (SEM flip horizontal/vertical) + augmentation_grid.png
│   ├── models.py                            # Wrappers: ConvNeXt-Tiny, Swin-Tiny, DINOv2 (interp) e microsoft/rad-dino
│   ├── finetune_strategies.py               # const_lr, cosine_warmup, lp_ft_or_llrd (LP-FT / LLRD)
│   ├── train.py                             # Treino FP16 AMP, AdamW, early stopping, checkpoints, Youden's J, .parquet
│   ├── evaluate_stats.py                    # Média ± DP, IC 95% Bootstrap por paciente, DeLong, subgrupos e LaTeX
│   └── explainability.py                    # Grad-CAM++ (CNN/ViT), Captum (IG/Oclusão), Sanidade (Adebayo), Pointing Game com coluna boxes
├── notebooks/
│   ├── 01_run_kaggle_experiments.ipynb      # Orquestrador completo para Kaggle GPU
│   └── 02_regenerate_paper_artifacts.ipynb  # Regenera TODAS as tabelas/figuras do artigo sem retreinar
├── paper/
│   └── main.tex                             # Artigo IEEEtran (máx. 4 páginas) com RQs e 13 referências reais
├── TP2_G4_contribuicao.md                   # Anexo A — Declaração de Contribuição do Grupo G4
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Protocolo Científico e Decisões Críticas

1. **Dataset Oficial & Zero Vazamento:** Cruzamento de `train_study_level.csv` (4 classes: *Negative for Pneumonia*, *Typical Appearance*, *Indeterminate Appearance*, *Atypical Appearance*) com `train_image_level.csv` (`StudyInstanceUID` e `boxes`) em `/kaggle/input/siim-covid19-detection`. Leitura DICOM (`.dcm`) via `pydicom` aplicando `RescaleSlope`, `RescaleIntercept` e inversão de `MONOCHROME1`. Agrupamento estrito por `StudyInstanceUID` via `StratifiedGroupKFold(n_splits=5)` (Fold 0 = validação fixa; Folds 1–4 = treino), salvo em `outputs/splits/patient_split.csv`. Arquivos corrompidos são registrados em `outputs/logs/corrupted_files.json`.
2. **Restrição Anatômica em CXR:** `HorizontalFlip` e `VerticalFlip` são **programaticamente proibidos** em `src/augmentations.py` para preservar a lateralidade do coração e hemitórax.
3. **Cuidado Metodológico com `RAD-DINO`:** `microsoft/rad-dino` foi pré-treinado de forma auto-supervisionada em coortes públicas (incluindo NIH ChestX-ray14 e PadChest). Caso o dataset Kaggle selecionado compartilhe imagens dessas bases, essa sobreposição não-supervisionada é documentada tanto em `src/models.py` quanto na Seção II-B e Conclusão do artigo.
4. **Rigor Estatístico:** Todas as variantes rodam nas 3 seeds (`42, 123, 2026`), exportam predições para `outputs/predictions/*.parquet`, e são comparadas com IC 95% (Bootstrap estratificado por paciente, $B=1000$) e testes pareados (DeLong exato + Bootstrap pareado).

---

## Como Reproduzir

### 1. Instalação Local ou no Kaggle
```bash
git clone https://github.com/eduu777/tp2.git
cd tp2
pip install -r requirements.txt
```

### 2. Execução Completa via CLI (ou Notebook `01_run_kaggle_experiments.ipynb`)
```bash
# Bloco 0: Baselines TP1
python -m src.baselines_tp1 --config configs/default.yaml

# Bloco A: Transfer Learning (exemplo)
python -m src.train --exp blocoA --model convnext_tiny --mode frozen --strategy cosine_warmup --aug principal --seed 42
python -m src.train --exp blocoA --model convnext_tiny --mode finetune --strategy cosine_warmup --aug principal --seed 42
python -m src.train --exp blocoA --model swin_tiny_patch4_window7_224 --mode finetune --strategy cosine_warmup --aug principal --seed 42
python -m src.train --exp blocoA --model vit_base_patch14_dinov2 --mode frozen --strategy cosine_warmup --aug principal --seed 42
python -m src.train --exp blocoA --model vit_base_patch14_dinov2 --mode finetune --strategy cosine_warmup --aug principal --seed 42
python -m src.train --exp blocoA --model rad_dino --mode finetune --strategy cosine_warmup --aug principal --seed 42

# Bloco B: Estratégias de Fine-Tuning (sobre o melhor modelo do Bloco A)
python -m src.train --exp blocoB --model <melhor_A> --mode finetune --strategy const_lr --aug principal --seed 42
python -m src.train --exp blocoB --model <melhor_A> --mode finetune --strategy cosine_warmup --aug principal --seed 42
python -m src.train --exp blocoB --model <melhor_A> --mode finetune --strategy lp_ft_or_llrd --aug principal --seed 42

# Bloco C: Data Augmentation (sobre a melhor configuração A + B)
python -m src.train --exp blocoC --model <melhor_A> --mode finetune --strategy <melhor_B> --aug none --seed 42
python -m src.train --exp blocoC --model <melhor_A> --mode finetune --strategy <melhor_B> --aug principal --seed 42
python -m src.train --exp blocoC --model <melhor_A> --mode finetune --strategy <melhor_B> --aug alternativa --seed 42

# Avaliação Estatística (Tabelas LaTeX/CSV + Curvas) e XAI
python -m src.evaluate_stats --config configs/default.yaml
python -m src.explainability --config configs/default.yaml
```

### 3. Regeneração de Tabelas e Figuras do Artigo (Sem Retreinar)
Execute `notebooks/02_regenerate_paper_artifacts.ipynb` ou os comandos `python -m src.evaluate_stats` e `python -m src.explainability` diretamente sobre os arquivos salvos em `outputs/`.
