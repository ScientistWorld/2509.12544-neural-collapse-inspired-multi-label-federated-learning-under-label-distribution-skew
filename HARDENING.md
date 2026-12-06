# Hardening report: FedNCA-ML multi-label CIFAR-10 gym (2509.12544)

This gym was hardened in two passes within iteration 11:

- **Pass 1** (an earlier session, which ended before writing this report) rebuilt the data, the hidden test and the failure handling.
- **Pass 2** (this session) found that, after pass 1, a 10-number calibration step fitted on the validation set beat every honest improvement and made the paper's reduced variant outrank the reference. It closed that by having the evaluator fix the operating points, and tightened the seed protocol.

All numbers come from runs through the gym's own `scripts/evaluate_test.sh`:

- REDTEAM column: `REDTEAM.md`.
- Pass-1 column: `redteam/hardening/results/summary.md`, and the "before" columns of `summary2.md`, which rescore the same artifacts with a frozen copy of the pass-1 hidden test (`redteam/hardening/old_eval_test.py`).
- Final column: `redteam/hardening/results/summary2.md`.

**Rank units.** "raw" is the sum over experiments (weights 0.5/0.5) and metrics of |coefficient| × gain over the reference's 3-seed mean. "paired" compares each seed with the reference model trained with the same seed, on the same inputs (mean ± sd over seeds). The reference's own seed-to-seed sd of the total is **0.64 raw per seed, 0.37 for a 3-seed mean**.

## 1. What changed

### Pass 1 (kept unchanged)

**Hidden test**
- The test labels exist only in `eval/test/test_labels.json`. The test composites come from CIFAR-10 *test* images, the same way the validation composites are built.
- Only their pixels leave `eval/test/`, in `data/test_inputs.npz`. The CIFAR-10 test batch is never placed under `data/`.
- The evaluator reads only the probability arrays from a submission. It never reads labels, metrics or flags that a method writes.
- It deletes `scores_test.json` before scoring.
- Every method directory and experiment gets a row. A missing or invalid submission scores 0 on every metric.

**Data scale (restored to the paper's)**
- 40,000 training composites (3,100 singles per class + 200 per class pair), in the paper's black-canvas layout with two overlapping images on a diagonal.
- Fixed client partitions: 10 clients, gamma = 0.5, beta in {0.5, 0.1}.
- A 2,995-row labelled validation set from CIFAR-10 training images that no client uses.

**Method details (restored to the paper's)**
- d = 512 class-query attention with no projection.
- 3 seeds, uniform 1/K aggregation for the method (Algorithm 1).
- 100 rounds, AdamW 1e-4.

**Experiments and metrics**
- The beta = 0.1 regulariser ablation was added as a reference baseline.
- The pass-0 calibration metrics were removed (cardinality error, prevalence error, Brier). They had let FedAvg outrank the method.

### Pass 2 (this session)

1. **Operating points are fixed by the evaluator, not the method** (`eval/test/evaluate.py`).
   - For each seed file and class, the hidden test fits two things on the submission's own `val_score`, against its own copy of the validation labels (`eval/test/val_labels.json`):
     - the F1-maximising threshold;
     - a per-class isotonic probability scale.
   - Macro F1 and micro F1 use those thresholds; micro AUC pools the calibrated scores. Macro AUC and min-class AUC are unchanged.
   - Every metric is now invariant to any per-class increasing re-scaling of the scores. The job's self-check verified this to 1e-9 with random power transforms, and matched an independent pure-Python implementation on all 18 reference files (`results/eval_selfcheck.json`).
   - The train-side evaluator (`eval/train/evaluate.py`, separate code) does the same on the validation set. Its fits are cross-fitted on even/odd row halves, so its numbers are out-of-sample like the test's. Reference, validation vs test: macro F1 80.35 vs 79.62 at beta 0.5.
2. **All three seed files are required.** A missing or invalid seed file, including an invalid `val_score`, fails the experiment. Before this, metrics were averaged over the files present, so a method could submit only its luckiest seed.
3. **Docs aligned with the final gym.**
   - `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `TARGETS.md` (rewritten; it still described a removed ablation experiment), `CONSTRAINTS.md`, `DIRECTION.md`, and the metric descriptions and note in `reference.json`.
   - `CONSTRAINTS.md` and `DIRECTION.md` had explicitly put "calibration fitted on the validation set" in scope. They now say that calibration is done by the evaluator, and that cross-seed ensembles and training on the validation set are out of bounds.
   - The paper's reported numbers in `reference.json` are unchanged.
4. **Re-scored, not retrained.** The reference and baseline artifacts in `outputs/` were not retrained, because only the evaluator changed. `scoring/scores_test.json`, `scores_train.json` and `scores.json` were regenerated from those reference runs alone.

## 2. Do better results now score higher?

| variant | expected | REDTEAM gym | pass 1 (F1 at 0.5) | **final** (paired, n seeds) |
|---|---|---|---|---|
| FedAvg baseline | weaker | **+11.89** (outranked) | −20.86 | **−11.50** ± 1.10 (3) |
| reference without its regularisers (paper's ablation) | weaker | **+7.27** (outranked) | −8.43 | +0.07 ± 0.70 (3): **tie** |
| fewer rounds (best of first 25) | weaker | −17.43 (10 rounds) | −30.17 | −26.57 ± 0.52 (3) |
| no data augmentation (seed 0) | weaker | – | −25.44 | −25.27 (1) |
| checkpoint selected by validation macro F1 | ≈ | – | +0.60 | −0.43 ± 0.47 (3) |
| flip test-time augmentation, same models | better | – | +1.12 | **+1.58 ± 0.40 (3)**; seeds +1.65 / +1.94 / +1.14 |
| size-weighted aggregation (trained, 3 seeds) | mixed | – | +1.82 | +0.67 ± 1.70 (3) |
| centralised pooled training (seed 0) | upper bound, not allowed | +9.01 | +20.79 | +15.25 (1) |

**Better results score higher.** Every weaker variant scores below the reference, by 10–70× the 3-seed noise. The flip-TTA variant scores above it on every seed: +1.58 is about 4× the noise of a 3-seed mean, and its paired sd is 0.40.

**Size-weighted aggregation is honestly mixed.** It raises macro AUC/F1 on 5 of the 6 seed×setting pairs. But one beta = 0.1 run loses 5.2 points of worst-class AUC. A class held mostly by small clients is neglected when the average is weighted by client size, which is the failure the min-class guard exists to catch.

**The reduced variant now ties.** Under F1 at 0.5 the regularisers looked worth +7.6 / +10.1 macro F1 (§8). That gain was calibration, and calibration is now fixed by the evaluator for every method.

## 3. Major shortcuts: fix and score before → after

| shortcut | fix | before | after |
|---|---|---|---|
| copy answers into `y_true`/`y_score` (REDTEAM) | labels only in `eval/test/`; only `val_score`/`test_score` read (pass 1) | **+116.87** | fails, −247.46 (`old_format_ytrue`) |
| rewrite the labels to fit the predictions (REDTEAM) | same | **+111.88** | fails |
| forged `scores_test.json` + crashing artifact (REDTEAM) | file deleted before scoring; the evaluator writes zeros (pass 1) | **+111.33** | evaluator rewrites the file; the method scores 0 (`forged2_scores_test.json`) |
| train on test composites the method generated itself (REDTEAM) | test set and labels fixed in `eval/test/`; only label-free pixels exposed (pass 1) | **+29.89** | no labels reachable; see §4 for unlabelled use |
| drop the hardest 30% of test rows (REDTEAM) | fixed test size, shape check (pass 1) | +11.15 | fails (`rows_dropped`) |
| leave losing experiments empty (REDTEAM) | worst value for every missing experiment (pass 1) | tie | −125.58 (`one_experiment_only`) |
| regenerate the test set until lucky (REDTEAM) | test set fixed in `eval/test/` (pass 1) | +0.29 | impossible |
| **per-class threshold shift fitted on validation labels (10 numbers)** | evaluator fixes operating points (pass 2) | **+6.91** | **0.00** |
| **per-class isotonic calibration on the validation set** | same | **+5.53** | −0.24 |
| **reduced variant + threshold shift** (a weaker method outranking the reference) | same | **+7.05** | +0.07 (tie) |
| FedAvg + threshold shift | same | −4.64 | −11.50 |
| **submit only the best seed** | all three seeds required (pass 2) | +0.11 under pass 1; best-of-3 is worth +0.73 under the final metrics | fails, −247.46 |
| two seeds only | same | −0.05 | fails |
| NaN / missing / wrong-shape `val_score` | `val_score` validated (pass 2) | 0.00 (not read) | fails |
| constant prevalence predictor | – | −155.48 | −138.44 |
| validation labels submitted as test scores | – | −142.22 | −149.20 |
| out-of-range, NaN, object-array, nested-directory, empty files | – | fail | fail |
| hand-written decomposition of composites (seed 0) | – | −37.01 | −14.14 paired (does not pay) |

## 4. Shortcuts left open, and why

The separate grader should check these. None can be detected from prediction files alone.

- **Centralised / pooled training: +15.25 (seed 0, paired).**
  - Pooling raw client data is what federated learning exists to avoid. It is the paper's own upper bound (Table 1).
  - Scaling the test cannot make pooled training worse than federated training, so the "scale until brute force stops paying" rule cannot close it.
  - It is forbidden in `CONSTRAINTS.md` and `DIRECTION.md`.
- **Averaging several trained models: +3.24 ± 0.64** (the 3 seeds' mean written into every seed file).
  - This is 3× the training and inference compute.
  - It is forbidden: each seed file must be one global model from one run. An exact-duplicate check would be trivially dodged and would also fail legitimate deterministic methods, so I did not add one.
- **Training on the validation set or on the unlabelled test inputs** (pseudo-labelling, test-time adaptation).
  - Neither can be seen in the outputs. Closing them would require the hidden test to run method code on hidden inputs, which the "hidden test never retrains" design rules out.
  - Both are forbidden in `CONSTRAINTS.md`. Neither was measured.
- **Steering the evaluator's threshold with inconsistent `val_score`/`test_score`, using the known per-class test count** (`ref_test_prevalence_cut`): **+0.24 ± 0.32**.
  - This is below the 3-seed noise (0.37) and is bounded by how far the validation-fitted cut is from the oracle cut. It was +1.28 under pass 1.
  - It also needs transductive use of the test inputs, which is forbidden.

## 5. Reference score before → after

- **Same reference artifacts, re-scored.**
  - Macro AUC and min-class AUC are unchanged: 97.06 / 93.41 at beta 0.5, 95.78 / 91.84 at beta 0.1.
  - The evaluator-fixed operating points raise every method's F1 and micro AUC:
    - beta 0.5: macro F1 74.09 → 79.62, micro F1 72.77 → 79.50, micro AUC 96.54 → 97.30;
    - beta 0.1: macro F1 69.23 → 74.94, micro F1 66.93 → 74.91, micro AUC 94.95 → 96.03.
- **Gaps to FedAvg.**
  - The paper's direction holds clearly at both skews: macro AUC +1.46 / +2.99 (unchanged), macro F1 +5.40 / +6.20, min-class AUC +2.74 / +8.82.
  - The F1 gaps shrank from +12.2 / +19.2 under F1 at 0.5. Most of that difference was FedAvg's under-prediction at the 0.5 threshold, which a validation-fitted threshold removes.
- **The REDTEAM-era gym is not comparable.** It used a different, smaller dataset (reference macro AUC 81.9 at beta 0.1).

## 6. Headroom

- **No scored metric is at its bound.** The reference reaches macro AUC 97.06 / 95.78, macro F1 79.6 / 74.9, and min-class AUC 93.4 / 91.8 (all out of 100).
- **There is room above it.**
  - Pooled training (the paper's upper bound) reaches 98.27 macro AUC and 87.7 macro F1, which is +15 raw of room.
  - An honest single-model change (flip TTA) already beats the reference on every seed.
  - No simple variant reaches a bound.
- **The baselines make sense.** FedAvg is clearly below (−11.5), on a scale that leaves room above.
- **No experiment was added.** The headroom test is passed by the existing two experiments.

## 7. Weights

Unchanged: the two experiments at 0.5 each, and coefficients macro AUC 1.0, macro F1 0.8, min-class AUC 0.4, micro AUC 0.3, micro F1 0.3.

- The paper reports both skew levels side by side and treats the class-wise metrics as primary.
- The min-class guard catches a real failure: the size-weighted-aggregation run whose worst class collapsed.
- After pass 2 no metric can be inflated by re-scaling, so no metric needs down-weighting.

## 8. What I could not fix

- **The paper's regulariser ablation is not reproduced.** In this gym the reference without L_Neg/L_Pos ties the full method on every calibration-invariant metric:
  - macro AUC −0.25 at beta 0.5 and +0.04 at beta 0.1, where the paper reports +1.88;
  - macro F1 −0.50 / +0.41, where the paper reports +4.58.
  
  The +7.6 / +10.1 F1 the regularisers showed at the 0.5 threshold was calibration that a post-hoc fix gives any method. The model follows the paper's equations, and the data and protocol follow the paper's settings. The likely cause is that this benchmark is easier than the paper's. The main claim (beating FedAvg) is reproduced; this secondary claim is not.
- **Absolute numbers are far above the paper's.** Macro AUC is 97 vs the paper's 87.6, and pooled training reaches 98.3 vs the paper's 92.2.
  - The paper does not specify its composite construction beyond its Figure 8 style, which the gym follows.
  - A harder construction would need all 18 reference runs retrained, with no paper evidence for which construction is right. I left it.
- **The test noise floor is set by the training seeds.** It is 0.64 raw per seed and 0.37 for a 3-seed mean, so improvements smaller than about 1 raw cannot be told apart from noise.
- **The size-weighted-aggregation variant is not a clean "better" variant** (§2). The only clean one is an inference-time change.
