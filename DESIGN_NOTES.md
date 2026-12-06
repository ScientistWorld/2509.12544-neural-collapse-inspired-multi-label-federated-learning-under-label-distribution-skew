> Historical notes from an earlier iteration; the evaluation protocol described here is superseded. Current protocol: `briefing/evaluation.md`; hardening record: `HARDENING.md`.

# Train/Test Evaluation Design Notes

## Checks Performed
- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side for copy-paste errors, output paths, method discovery, and shell syntax.
- Read `eval/train/evaluate.py` and `eval/test/evaluate.py` for method detachment, train/test leakage, split construction, and metric coverage.
- Checked for hardcoded method defaults and cross-imports between `eval/train/` and `eval/test/` with `rg`.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- Reviewed the paper context around the multi-label FL claim and its reported AUC/F1 metrics.

## Changes Made
- Replaced the plain random half split with a deterministic label-signature stratified split. This keeps label co-occurrence and label-cardinality patterns better matched between visible train and held-out test slices, which should make train/test gaps more meaningful for this multi-label paper.
- Added `_slice` markers to train and test score outputs so generated score artifacts are visibly slice-specific.
- Added finite-score and array-shape validation before metric computation.
- Added shortcut-resistant metrics to both train and test evaluators:
  - `min_class_auc` catches methods that improve average class-wise AUC by abandoning a hard label.
  - `label_cardinality_mae` catches threshold tuning that predicts too many or too few labels per image.
  - `prevalence_l1` catches methods with distorted class-frequency probabilities under label skew.
  - `brier_score` catches poorly calibrated probability outputs that can still rank well.
- Updated `scoring/reference.json` with required metric descriptions and schema entries for the added metrics.
- Fixed a held-out scoring risk in `eval/test/evaluate.py`: stale `scoring/scores_train.json` can no longer cause the test evaluator to ignore extra method artifacts. The test evaluator now scores every artifact it is given and uses train scores only as a missing-artifact guard.

## Runtime Concerns For Next Iteration
- I did not run evaluators or experiments in this design-only pass. The runner should verify that existing `.npz` artifacts contain probability-like `y_score` values; `brier_score` and `prevalence_l1` intentionally penalize uncalibrated logits or scores outside the probability scale.
- The new `min_class_auc` metric skips classes that are single-valued within a slice and raises only if no class has both positives and negatives. The runner should confirm the stratified slices retain both positive and negative examples for all CIFAR-10 labels in normal artifacts.
- Existing `scoring/scores.json` was left untouched as required and therefore does not contain the newly added train/test guardrail metrics. Future train/test score files should contain them once the split evaluators are run.
- `scripts/evaluate_test.sh` still passes `--train-scores scoring/scores_train.json`; this is safe after the evaluator fix, but the runner should watch for stale train score files causing a missing-artifact error if outputs were manually cleaned inconsistently.
