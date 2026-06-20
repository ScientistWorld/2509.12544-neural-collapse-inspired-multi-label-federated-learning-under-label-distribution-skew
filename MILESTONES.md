# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 07:44] - method_runs
- Implemented FedNCA-ML with ResNet-18 spatial features, fixed simplex ETF prototypes, LADM cross-attention, BCE, negative rejection, positive prototype contrastive loss, and federated client aggregation.
- Verified the training and evaluation pipeline on multi-label CIFAR-10 artifacts.

### [2026-06-20 12:12] - core_claim
- Reproduced the core claim on the stronger-skew multi-label CIFAR-10 setting (`beta=0.1`, `gamma=0.5`).
- FedNCA-ML exceeded the FedAvg baseline on class-wise macro-AUC and macro-F1: 81.86/42.62 vs. 79.87/38.67.
- Additional beta=0.5 and ablation targets were run, but they did not justify a milestone above `core_claim`.

### [2026-06-20 13:05] - method_runs
- Continuing audit found the beta=0.1 FedAvg comparison artifact used 80 rounds while the FedNCA-ML artifact used 100 rounds.
- Temporarily reset current milestone to `method_runs` and submitted a focused 100-round FedAvg rerun to verify whether `core_claim` still holds under matched training rounds.

### [2026-06-20 13:20] - core_claim
- GPU job `dbaac0e6-756` completed the matched 100-round FedAvg rerun and regenerated `scoring/scores.json`.
- On `beta=0.1`, `gamma=0.5`, FedNCA-ML beats FedAvg on the paper's class-wise primary metrics: macro-AUC 81.86 vs. 79.66 and macro-F1 42.62 vs. 37.51.
- The beta=0.5 and ablation groups remain below the paper's reported gains, so the restored milestone is `core_claim`, not higher.
