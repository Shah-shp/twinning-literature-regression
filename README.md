# Twinning Literature Regression

Linear-regression and year-wise analysis of twinning literature phenomena: suppression, modification, and mechanistic debate.

- Dataset summary: 165 papers, 1951-2024 (yearly_counts.csv)
- Phenomenon counts: mechanistic debate 150, modification 106, suppression 30
- Code: colab_twinning_regression.py (Google Colab ready; pandas, statsmodels, scipy, matplotlib)
- Results: regression_results.csv

## Simple regression results (Pheno_Count vs phenomenon present/absent)

| Phenomenon | Intercept | Slope | R2 | r | p | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Suppression | 1.5333 | 1.1000 | 0.4110 | 0.6411 | <0.001 | 0.5110 |
| Modification | 1.0847 | 1.0096 | 0.5346 | 0.7312 | <0.001 | 0.4542 |
| Mechanics/Mechanism | 1.2667 | 0.5133 | 0.0497 | 0.2230 | 0.004 | 0.6491 |

Modification explains the most variance in total phenomena per paper (R2 = 0.535), followed by suppression (0.411); mechanistic debate alone explains little (0.050), consistent with it being present in most papers.

The script also produces scatter/regression, R2/RMSE, residual, year-wise, period and trend figures, with cross-validation/bootstrap uncertainty.
