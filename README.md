# HybridASDNet: leakage-aware ASD screening (AQ-10 / Q-CHAT-10)

Code for the manuscript *"A Leakage-Aware Hybrid Transformer–MLP Framework for Early Autism Spectrum Disorder Screening"*.

## Data
The four public screening files are in this repository:
- `Autism_Child_Data.csv` (UCI, https://doi.org/10.24432/C5659W)
- `Autism_Adolescent_Data.csv` (UCI, https://doi.org/10.24432/C5V89T)
- `Autism_Adult_Data.csv` (UCI, https://doi.org/10.24432/C5F019)
- `Toddler Autism dataset July 2018.csv` (Kaggle, https://www.kaggle.com/datasets/fabdelja/autism-screening-for-toddlers)

## Run
```bash
pip install -r requirements.txt
jupyter notebook autism-05-improved.ipynb   # Run All, from the repository root
```
The notebook finds the CSVs in the current folder (or the Kaggle input paths) and writes every table and figure to `outputs_improved/`. A GPU is optional, but it speeds up the neural-network runs.

## Run on Google Colab
Open https://colab.research.google.com/github/raunakraj09/HybridASDNet/blob/main/autism-05-improved.ipynb, then:
1. Runtime → Change runtime type → T4 GPU.
2. Runtime → Run all.

The first cell fetches the data automatically. The last cell downloads `outputs_improved.zip` (all tables and figures).

## What the notebook does
1. Harmonizes the four cohorts (N = 2,154) and removes the aggregate score columns.
2. Audits duplicate records and groups identical records, so that they never fall on both sides of a split.
3. Ranks the items with a Random Forest inside every training fold and keeps the top 5. Imputes and scales inside each fold.
4. Tunes RF/XGBoost and the training recipe on the development partition only.
5. Evaluates with grouped 5-fold CV (seed 42) and 5 × 5 repeated grouped CV, then on a sealed 80/20 hold-out set (5 seeds). Also runs per-cohort analysis, ablation, Wilcoxon tests and a paired bootstrap.

## Outputs → manuscript
| Notebook output | Manuscript |
|---|---|
| `table4_cv_paper_folds.csv` | Table 4 |
| `table4b_cv_repeated.csv`, `table_overfitting_gap.csv` | Table 5 |
| `table5_holdout.csv`, `table5b_holdout_bootstrap.csv` | Table 6 and bootstrap text |
| `table6_per_cohort.csv` | Table 7 |
| `table7_ablation.csv` | Table 8, Fig. 8 |
| `table7b_recipe_attribution.csv` | Table 9 |
| `table8b_wilcoxon_25folds.csv` | Table 10 |
| `fig5_cv_accuracy.png`, `fig6_roc.png`, `fig7_confusion.png`, `fig9_overfitting.png` | Figs. 5, 6, 7, 9 |

Section 10b only displays tables from optional development experiments (hyper-parameter search, augmentation, distillation) when those files are present. These experiments are not part of the manuscript results.
