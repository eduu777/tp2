# Anexo A — Declaração de Contribuição Individual (Trabalho Prático 2)

- **Grupo:** G4
- **Desafio / Dataset Oficial:** RSNA 2021 COVID-19 AI Detection (*SIIM-FISABIO-RSNA COVID-19 Detection* — `/kaggle/input/siim-covid19-detection`, 4 classes em nível de estudo + localização por bounding boxes)
- **Repositório GitHub:** https://github.com/eduu777/tp2
- **Integrantes do Grupo G4:**
  1. **Felipe Freires da Costa**
  2. **Eduardo Nobre Nogueira de Oliveira**
  3. **Pedro Paulo Alves dos Santos Nunes**

---

## 1. Matriz de Contribuição por Módulo e Etapa do Projeto

| Integrante | Responsabilidades Técnicas e Científicas | Módulos / Artefatos Principais | Participação (%) |
| :--- | :--- | :--- | :---: |
| **Eduardo Nobre Nogueira de Oliveira** | Arquitetura do repositório, ingestão DICOM (`pydicom`, `RescaleSlope`/`RescaleIntercept`, `MONOCHROME1`), cruzamento `train_study_level.csv` × `train_image_level.csv`, split sem vazamento por `StudyInstanceUID` (`StratifiedGroupKFold`), loop de treino FP16 AMP e orquestração no Kaggle GPU. | `configs/default.yaml`, `src/dataset.py`, `src/train.py`, `notebooks/01_run_kaggle_experiments.ipynb` | 33,4% |
| **Felipe Freires da Costa** | Implementação dos baselines do TP1 (`DummyClassifier` e HOG/Histograma + LightGBM), wrappers unificados de modelos pré-treinados (`ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2` com interpolação posicional e `microsoft/rad-dino`), estratégias de fine-tuning (`const_lr`, `cosine_warmup`, `LP-FT`/`LLRD`) e políticas clinicamente válidas de Data Augmentation (sem flip). | `src/baselines_tp1.py`, `src/models.py`, `src/finetune_strategies.py`, `src/augmentations.py` | 33,3% |
| **Pedro Paulo Alves dos Santos Nunes** | Pipeline de rigor estatístico (média ± DP em 3 seeds, IC 95% via Bootstrap em nível de estudo/paciente, testes pareados de DeLong e Bootstrap Pareado, análise estratificada por subgrupos e tabelas LaTeX), módulo de XAI (Grad-CAM++ para CNN/ViT, Captum IG/Oclusão, Teste de Sanidade de Adebayo e Pointing Game sobre `boxes`), notebook de regeneração de artefatos e redação do artigo IEEEtran. | `src/evaluate_stats.py`, `src/explainability.py`, `notebooks/02_regenerate_paper_artifacts.ipynb`, `paper/main.tex` | 33,3% |
| **Total** | | | **100,0%** |

---

## 2. Declaração de Integridade Científica

Os integrantes do **Grupo G4** declaram que:
1. Todos os experimentos sobre o desafio **RSNA 2021 COVID-19 AI Detection** seguem estritamente o protocolo de zero vazamento agrupado por `StudyInstanceUID` (`StratifiedGroupKFold`), utilizando 100% das radiografias válidas sem subamostragem.
2. As políticas de aumento de dados respeitam a restrição anatômica de lateralidade em radiografias de tórax, proibindo espelhamento horizontal e vertical.
3. Todas as tabelas e figuras reportadas no artigo IEEEtran são regeneráveis de forma determinística a partir dos pesos e predições salvos via `notebooks/02_regenerate_paper_artifacts.ipynb`.

**Membros do Grupo G4:**
- Felipe Freires da Costa
- Eduardo Nobre Nogueira de Oliveira
- Pedro Paulo Alves dos Santos Nunes
