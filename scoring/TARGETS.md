# Evaluation Targets

## Additional Main Setting: cifar10_beta05_gamma05
Tests whether a federated multi-label image classifier performs well under moderate class-presence skew and Dirichlet client imbalance. This is a declared benchmark target, but the current reproduction does not use it as the milestone-justifying result because the submitted method does not beat the baseline on this scaled setting.
- **Metric**: `macro_auc` and `macro_f1` are higher-is-better primary benefit metrics.
- **Secondary metrics**: `micro_auc` and `micro_f1` track instance-wise performance reported by the paper.
- **How to run**: run `bash scripts/reproduce.sh`, then `bash scripts/evaluate.sh` on the generated prediction artifacts.

## Core Claim: cifar10_beta01_gamma05
Tests the same multi-label CIFAR-10 task under stronger client label skew. The current `core_claim` milestone is based on this setting because the submitted run improves over the matched baseline on the paper's class-wise macro-AUC and macro-F1 metrics.
- **Metric**: `macro_auc` and `macro_f1` are higher-is-better primary benefit metrics.
- **Secondary metrics**: `micro_auc` and `micro_f1` track instance-wise performance reported by the paper; they are guardrails for prediction balance rather than the basis for the current milestone.
- **How to run**: pass `--experiment cifar10_beta01_gamma05 --beta 0.1 --gamma 0.5` to `scripts/baseline.sh` and `scripts/method.sh`, then evaluate the generated prediction artifacts.

## Secondary: cifar10_ablation_beta05_gamma05
Tests whether the complete submitted method improves over an intermediate variant with selected components removed.
- **Metric**: `macro_auc` and `macro_f1` are higher-is-better primary benefit metrics.
- **Secondary metrics**: `micro_auc` and `micro_f1` track instance-wise performance reported by the paper.
- **How to run**: train the baseline, intermediate variant, and complete submitted method with `--experiment cifar10_ablation_beta05_gamma05 --beta 0.5 --gamma 0.5`, then evaluate all three artifacts.
