# Evaluation Targets

## Primary: cifar10_beta05_gamma05
Tests whether a federated multi-label image classifier performs well under class-presence skew and Dirichlet client imbalance.
- **Metric**: `macro_auc` and `macro_f1` are higher-is-better primary benefit metrics.
- **Constraint metric**: `prediction_rate_std` is lower-is-better and discourages improving aggregate metrics by making highly uneven class predictions.
- **How to run**: run `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh` on the generated prediction artifacts.

## Primary: cifar10_beta01_gamma05
Tests the same multi-label CIFAR-10 task under stronger client label skew.
- **Metric**: `macro_auc` and `macro_f1` are higher-is-better primary benefit metrics.
- **Constraint metric**: `prediction_rate_std` is lower-is-better and discourages improving aggregate metrics by making highly uneven class predictions.
- **How to run**: pass `--experiment cifar10_beta01_gamma05 --beta 0.1 --gamma 0.5` to `scripts/baseline.sh` and `scripts/method.sh`, then evaluate the generated prediction artifacts.

## Secondary: cifar10_ablation_beta05_gamma05
Tests whether the proposed dual regularization improves over the same class-query/ETF model without those regularizers.
- **Metric**: `macro_auc` and `macro_f1` are higher-is-better primary benefit metrics.
- **Constraint metric**: `prediction_rate_std` is lower-is-better and discourages improving aggregate metrics by making highly uneven class predictions.
- **How to run**: train `fedavg`, `fednca_no_reg`, and `fednca_ml` with `--experiment cifar10_ablation_beta05_gamma05 --beta 0.5 --gamma 0.5`, then evaluate all three artifacts.
