# Evaluation

## Metrics

The benchmark reports macro AUC, macro F1, micro AUC, and micro F1 in percent. Macro metrics average per-class performance and are the primary target because the task is label-skewed. Micro metrics measure aggregate instance-level behavior and are reported alongside macro metrics, matching the paper's tables.

## Reference Comparisons

The reference setting is multi-label CIFAR-10 with 10 clients, Dirichlet beta 0.5, and class presence ratio gamma 0.5. Reference results include a standard federated baseline, the reported top-performing system, and reduced-variant comparisons from the appendix.

## Evaluation Protocol

Methods write `.npz` prediction artifacts containing `y_true`, `y_score`, `experiment`, and `method`. `scripts/evaluate.sh` calls the independent evaluator in `eval/` and writes `scoring/scores.json`. Training and evaluation use the same multi-label CIFAR-10 composite construction and the same held-out test artifact format.
