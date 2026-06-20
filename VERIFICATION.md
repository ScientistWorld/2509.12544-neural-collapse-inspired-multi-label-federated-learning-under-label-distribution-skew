# Verification Report

## Initial Assessment
The workspace started at milestone `core_claim` with a completed CPU validation job. The implementation and saved artifacts support the claimed core result on the scaled CIFAR-10 beta=0.1 setting: the paper method improves over the matched baseline on macro-AUC and macro-F1 while keeping evaluation independent from `method/`.

## Issues Found
- Minor: Several method-agnostic or high-level scoring documents named implementation details from the paper, which would leak the solution path to from-scratch agents.
- Minor: `scoring/scores.json` initially omitted guardrail metrics that were declared with nonzero coefficients in `reference.json`, although the saved prediction artifacts contained enough information to compute them.
- Minor: `scripts/download.sh` preferred the official CIFAR-10 URL, but its current redirect timed out under the required 15-second URL check. The public mirror returned HTTP 200 with the expected archive size.
- Cosmetic: `validate.py --compare` warns that train/test evaluators use `np.random.default_rng`; manual inspection confirmed they only split saved prediction artifacts and do not rerun the method.

## Fixes Applied
- Removed paper-method implementation details from `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` while preserving the problem and scoring intent.
- Regenerated `scoring/scores.json` from existing method output artifacts so all declared guardrail metrics are present for each reproduced result.
- Updated `scripts/download.sh` to use the verified CIFAR-10 mirror directly and kept the fetch idempotent under `data/downloads/`.
- Re-ran `python validate.py --compare`; all checks passed.

## Final Judgment
The workspace is ready to serve as a research gym in both improve and from-scratch modes. Problem/evaluation separation is clean, scoring no longer rewards wall-clock or paper-value matching, and the evaluator reads method artifacts rather than importing the paper implementation.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: core claim is reproduced on a scaled CIFAR-10 federated setting; broader beta=0.5 and ablation results remain weaker than the paper.
