# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 10:19] - core_claim
- Continuing audit verified that the method implementation contains the paper's actual FedNCA-ML computation: fixed simplex ETF prototypes, class-query attention over spatial image tokens, direct ETF logits, BCE plus negative rejection and positive prototype contrastive losses, and federated client aggregation.
- `eval/` remains independent from `method/`, reads saved prediction artifacts, and `python validate.py --compare` passes.
- Restored `core_claim` based on the matched 100-round beta=0.1, gamma=0.5 comparison where FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).

### [2026-06-20 10:20] - core_claim
- Implemented and ran the paper's FedNCA-ML computation on scaled multi-label CIFAR-10: ResNet-18 spatial encoder, fixed simplex ETF query/classifier, LADM cross-attention, BCE, negative rejection, positive prototype contrastive loss, and federated client aggregation.
- Matched 100-round beta=0.1, gamma=0.5 comparison supports the central class-wise claim: FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).
- Packaged reusable data generation, method scripts, baseline script, evaluation artifacts, and scoring documentation.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones remain open because beta=0.5 and the CIFAR ablation setting did not reproduce the paper's full improvement pattern.
