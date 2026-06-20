# Evaluation Targets

## Primary: cifar10_beta05_gamma05
Tests whether a federated multi-label image classifier performs well under class-presence skew and Dirichlet client imbalance.
- **Metric**: `macro_auc` and `macro_f1` are higher-is-better primary benefit metrics.
- **Constraint metric**: `prediction_rate_std` is lower-is-better and discourages improving aggregate metrics by making highly uneven class predictions.
- **How to run**: run `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh` on the generated prediction artifacts.
