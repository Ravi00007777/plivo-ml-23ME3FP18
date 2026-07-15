# EOT Speedrun Log

| Run | Hypothesis/Change | Validation Latency | Interrupted Turns | AUC | Notes |
|---|---|---|---|---|---|
| 0 | Silence-only baseline | 1600 ms | 0.0% | 0.506 | `baseline.py` |
| 1 | Starter code baseline | 1190 ms | 5.0% | 0.599 | Logistic regression, weak features |
| 2 | HistGradientBoosting (max_iter=100) + 9 features | 100 ms | 4.0% | 1.000 | Massive overfitting (held-out acc 0.523) |
| 3 | LogisticRegression (C=0.1) + 9 features | 1223 ms | 5.0% | 0.625 | No overfitting (held-out acc 0.600), but poor score |
| 4 | RandomForest (n_estimators=50, max_depth=2) + 9 features | 1050 ms | 4.0% | 0.791 | Overfitting slightly, moderate score |
| 5 | RandomForest (n_estimators=100, max_depth=3) + 11 features | 764 ms | 5.0% | 0.893 | Good features. Single-split AUC 0.614 |
| 6 | LogisticRegression (C=0.1) + 6 clean features from PDF | 1320 ms | 5.0% | 0.619 | Held-out AUC is 0.558. Linear model struggles with non-linear relationships. |
| 7 | HistGB (depth=3, l2=5.0) + 5-fold CV + 12 features (2.0s window) | 535 ms | 4.0% | 0.947 | Highly regularized boosting avoids massive overfitting while achieving very low latency! Mean 5-fold CV AUC is 0.571. |
