# Leakage checklist for temperature-mortality model comparisons

Each item is a way information from the test period reached a model in this project or in published comparisons,
with the check that catches it. heatmort implements every check (`heatmort validate --part leakage`, job 54;
`heatmort.bench.leakage_canaries` for your own models).

| # | Leak | How it happens | Check |
|---|---|---|---|
| 1 | Random day-level splits | days of the same heat wave or influenza season in training and test | split by whole years (rolling origin); never by day |
| 2 | Statistics computed on all years | temperature percentiles, climatologies, spline knots, scalers, MMT ranges | compute every reference statistic on training cases only; scramble test-year exposures: the fit must not change |
| 3 | Tuning on the test year | early stopping, AutoML ranking, hyperparameter search | hold out the last TRAINING year; test-year outcomes scrambled: test predictions must not change |
| 4 | Library routines that re-read the series | rolling cross-validation helpers that refit or re-window around the forecast date | forecasts issued before a cut must not change when deaths after the cut are scrambled |
| 5 | Lagged outcomes across the split | deaths of the previous days as features | build lags from data available at the forecast origin; same canary as 4 |
| 6 | Different cases per model | missing exposures dropping different days | one case definition; fingerprint the cases of every fit (all fits identical) |
| 7 | Model-defined events | emergency days defined from the model's own attributable deaths | score against observed events (deaths above an independent baseline) |
| 8 | Non-reproducible fits | random seeds, non-deterministic GPU kernels | refit with identical inputs: predictions identical |
| 9 | A test that cannot fail | a canary that passes because nothing changed | positive control: a deliberately leaky model must be detected |

Minimal use with your own model:

```python
from heatmort.bench import leakage_canaries

def fit_predict(fit_panel, train_mask, predict_panel, test_mask):
    model = MyModel().fit(fit_panel[train_mask])
    return model.predict(predict_panel[test_mask])

print(leakage_canaries(fit_predict, panel, test_year=2023))
```
