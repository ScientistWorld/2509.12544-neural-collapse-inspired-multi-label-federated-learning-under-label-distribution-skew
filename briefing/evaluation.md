# Evaluation

## Metrics

The benchmark reports macro AUC, macro F1, micro AUC, and micro F1 in percent. Macro metrics average per-class performance and are the primary target because the task is label-skewed. Micro metrics measure aggregate instance-level behavior. `prediction_rate_std` is a constraint metric: lower values indicate less uneven positive prediction frequency across classes.

## Baselines and Targets

The main reference is the paper's multi-label CIFAR-10 setting with 10 clients, Dirichlet beta 0.5, and class presence ratio gamma 0.5. The baseline is FedAvg. The proposed target is the paper's reported FedNCA-ML result in Table 1, with component-ablation targets from Appendix Table 7.

## Evaluation Protocol

Methods write `.npz` prediction artifacts containing `y_true`, `y_score`, `experiment`, and `method`. `scripts/evaluate.sh` calls the independent evaluator in `eval/` and writes `scoring/scores.json`. Training and evaluation use the same multi-label CIFAR-10 composite construction and the same held-out test artifact format.
