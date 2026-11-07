# Model A: day-ahead site demand (generated)

Splits from `configs/default.yaml`; parameters chosen on validation by `make train`, test read once by `gridsight.models.evaluation`.

Chosen parameters:

```json
{
  "params": {
    "num_leaves": 15,
    "learning_rate": 0.1,
    "n_estimators": 400
  },
  "source": "data/processed/palo_alto",
  "seed": 42
}
```

## Validation

| model | pinball_p10 | pinball_p50 | pinball_p90 | mae | wape | coverage_p10_p90 | n |
|---|---|---|---|---|---|---|---|
| seasonal_naive | 1.752 | 3.461 | 2.562 | 6.922 | 1.109 | 0.777 | 17664 |
| hour_of_week_mean | 0.6254 | 2.802 | 1.915 | 5.603 | 0.8976 | 0.894 | 17664 |
| lgbm_quantile | 0.6243 | 2.625 | 1.904 | 5.251 | 0.8411 | 0.9093 | 17664 |

## Test (and stress windows)

source=data/processed/palo_alto (metrics on real data)

| model | pinball_p10 | pinball_p50 | pinball_p90 | mae | wape | coverage_p10_p90 | n |
|---|---|---|---|---|---|---|---|
| seasonal_naive | 1.948 | 3.711 | 2.659 | 7.421 | 1.118 | 0.7664 | 17664 |
| hour_of_week_mean | 0.6653 | 2.953 | 2.055 | 5.907 | 0.8902 | 0.8909 | 17664 |
| lgbm_quantile | 0.6635 | 2.763 | 1.994 | 5.526 | 0.8328 | 0.9129 | 17664 |

### Stress window `covid_2020q2` (2020-04-01 to 2020-06-30)

Same final model (fit before the test split), rolling forecasts with observed history. Reported separately; never used for tuning.

| model | pinball_p10 | pinball_p50 | pinball_p90 | mae | wape | coverage_p10_p90 | n |
|---|---|---|---|---|---|---|---|
| seasonal_naive | 0.5077 | 1.042 | 1.567 | 2.085 | 1.601 | 0.9366 | 17472 |
| hour_of_week_mean | 0.1355 | 2.719 | 1.558 | 5.438 | 4.176 | 0.9766 | 17472 |
| lgbm_quantile | 0.1302 | 0.7059 | 1.058 | 1.412 | 1.084 | 0.9632 | 17472 |
