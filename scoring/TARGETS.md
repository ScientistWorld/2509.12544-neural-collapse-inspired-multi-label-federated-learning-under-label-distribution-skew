# Evaluation Targets

Both experiments are scored on the hidden test set (`scripts/evaluate_test.sh`). Each method submits three seed files per experiment. Per-class operating points (F1 thresholds) and the probability scale for micro AUC are fitted by the evaluator on each file's own validation predictions; see `briefing/evaluation.md`. Reference numbers below are 3-seed means on the hidden test (`scoring/scores_test.json`).

## Primary benefit: class-wise recognition under label skew
Experiments `cifar10_beta05_gamma05` (Dirichlet beta = 0.5) and `cifar10_beta01_gamma05` (beta = 0.1), weight 0.5 each.
- **Metrics**: `macro_auc` (primary, coefficient 1.0) and `macro_f1` (0.8), both higher-is-better.
- **Claim tested**: the paper's method beats a standard federated-averaging multi-label classifier on class-wise AUC and F1 at both skew levels.
- **Reference**: macro AUC / macro F1 = 97.06 / 79.62 (beta 0.5) and 95.78 / 74.94 (beta 0.1). The FedAvg baseline scores 95.60 / 74.22 and 92.79 / 68.74. The gap is about 10x the seed noise.

## Constraints: no class abandoned, no loss of instance-wise quality
Same two experiments.
- **Metrics**: `min_class_auc` (coefficient 0.4), `micro_auc` (0.3) and `micro_f1` (0.3), all higher-is-better.
- **Purpose**: a class-wise gain must not come from giving up the hardest class or from worse pooled ranking or decisions. Any failure scores 0 on every metric of that experiment: a missing or invalid seed file, out-of-range or non-finite values, or wrong shapes.
- **Reference**: min-class AUC 93.41 / 91.84, micro AUC 97.30 / 96.03, micro F1 79.50 / 74.91 (beta 0.5 / beta 0.1). FedAvg: 90.67 / 83.02, 95.86 / 93.63, 74.15 / 68.64.

## Ablation comparison: reduced variant of the reference system
`fednca_no_reg` is scored in both experiments as a reference comparison. It is the reference system without its two regularisers.
- **Paper's claim** (Table 7, beta 0.5): the regularisers add +1.88 macro AUC and +4.58 macro F1.
- **This gym**: the reduced variant ties the reference. It scores 97.31 / 80.12 vs 97.06 / 79.62 at beta 0.5, and 95.74 / 74.53 vs 95.78 / 74.94 at beta 0.1. The rank difference is +0.07 against a seed noise of about 0.37.
- **Interpretation**: under evaluator-fixed operating points, the regularisers' benefit does not reproduce here. At the paper's fixed 0.5 threshold they did raise F1, but that gain was calibration, which any method can obtain post hoc from the validation set.

## How to run
`bash scripts/reproduce.sh` trains all reference runs: three methods × two experiments × three seeds. It then writes `scoring/scores.json`, `scores_train.json` and `scores_test.json`. To score saved outputs only, run `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh`.
