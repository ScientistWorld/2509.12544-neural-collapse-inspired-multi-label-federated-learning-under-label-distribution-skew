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

### [2026-06-20 10:46] - core_claim
- Final verification kept the milestone at `core_claim`.
- Tightened method-agnostic documentation, regenerated `scoring/scores.json` with all declared guardrail metrics, and verified the CIFAR-10 download URL.
- `python validate.py --compare` passes; remaining train/test evaluator warnings were manually checked as artifact-splitting false positives.

### [2026-06-20 10:50] - core_claim
- Kept the milestone at `core_claim` after an additional audit of the existing CIFAR-10 beta=0.1 result and the paper's FedNCA-ML requirements.
- Cleaned the train/test slice evaluators so they deterministically split saved prediction artifacts without random-regeneration patterns.
- Submitting a CPU-only packaging verification job to regenerate score files inside the container and run `python validate.py --compare`.

### [2026-06-20 10:54] - core_claim
- Final verification kept the milestone at `core_claim`.
- Verified problem/evaluation separation, scorer coefficients, train/test evaluator wiring, and the CIFAR-10 download URL.
- Hardened default artifact discovery in `scripts/evaluate.sh`; `python validate.py --compare`, shell syntax checks, and Python bytecode checks pass.

### [2026-12-06] - core_claim
- Hardening (iteration 11, pass 2): the hidden test now fixes per-class operating points (validation-fitted F1 thresholds and isotonic scale), so no metric can be raised by re-scaling probabilities; all three seed files are required. See `HARDENING.md`.
- Re-scored reference (3-seed means, hidden test): FedNCA-ML beats FedAvg at beta 0.5 (macro AUC/F1 97.06/79.62 vs 95.60/74.22) and beta 0.1 (95.78/74.94 vs 92.79/68.74). The regulariser ablation ties the full method under this measurement, so the milestone stays `core_claim`.

## Stop Justification
- Completed at milestone `core_claim`.
