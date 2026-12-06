> Historical notes from an earlier iteration; the evaluation protocol described here is superseded. Current protocol: `briefing/evaluation.md`; hardening record: `HARDENING.md`.

# Verification Report

## Initial Assessment
The workspace started at milestone `core_claim` with a completed CPU validation job and regenerated score files. The implementation contains the paper's core computation and the saved artifacts support the claimed result on the scaled CIFAR-10 beta=0.1 setting: the reproduced system improves over the matched baseline on macro-AUC and macro-F1. The evaluation pipeline is independent from `method/` and reads saved prediction artifacts.

## Issues Found
- Minor: `scripts/evaluate.sh` used a raw shell glob for its default artifact discovery path, which produced an unclear failure if no `outputs/*/*.npz` files existed.
- Minor: Some method-safe scoring documents used wording such as "submitted method" and "selected components" where more neutral benchmark language was clearer for from-scratch agents.
- Cosmetic: Tracked scaffold examples and generated trajectory logs were present in git even though they are not part of the reusable gym.
- Note: A direct login-node runtime smoke test of `scripts/evaluate.sh` is not a valid environment check here because the host Python lacks NumPy; NumPy and the other runtime dependencies are declared in `environment/setup.sh` for the container.

## Fixes Applied
- Hardened `scripts/evaluate.sh` with `nullglob`, explicit artifact discovery, and a clear error message when no prediction artifacts are available.
- Refined `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and `scoring/TARGETS.md` to keep public scoring guidance method-agnostic.
- Removed stale tracked scaffold examples and trajectory log entries.
- Verified the CIFAR-10 download URL with `curl -I -L --max-time 15`; it returned HTTP 200 and the expected gzip payload size.
- Re-ran `python validate.py --compare`, shell syntax checks, and Python bytecode checks; all passed.

## Final Judgment
The workspace is ready to serve as a research gym in both improve and from-scratch modes. Problem/evaluation separation is clean, scoring does not reward wall-clock speed or paper-value matching, and the evaluator reads method artifacts rather than importing the paper implementation. The milestone should remain `core_claim`, not higher, because only the beta=0.1 scaled setting currently supports the central class-wise improvement.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: core claim is reproduced on a scaled CIFAR-10 beta=0.1 setting; beta=0.5, ablation, and calibration guardrail results remain weaker than the paper.
