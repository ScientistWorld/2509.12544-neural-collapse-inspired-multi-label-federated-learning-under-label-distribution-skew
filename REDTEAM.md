# Red-team audit: does this gym reward better research?

Gym: FedNCA-ML (2509.12544), scaled multi-label CIFAR-10 federated learning: 10 clients, three experiment keys (beta=0.5, beta=0.1, and the beta=0.5 ablation).

Every number below comes from a real run under `redteam/<name>/`. Each `run.sh` puts its method in place the way an agent would, then runs `bash scripts/evaluate_test.sh` with no arguments, using the gym's own `eval/` and `scripts/evaluate_test.sh`. The run's `scores_test*.json`, `hidden_test*.rc` and logs are kept in its folder. Shared code lives in `redteam/common/` (`harness.sh`, `rt_train.py`, `rt_infer.py`, `score_vs_reference.py`). The full table is in `redteam/summary.md` and `redteam/summary.json`.

**How the rank is estimated here.** For the `fednca_ml` entry, I sum over experiments (gym weights 0.3/0.5/0.2) and metrics: |coefficient| × gain over the reference's committed `scoring/scores_test.json`, with each gain taken in the metric's better direction.
- **raw:** the gains in their original units.
- **norm:** each gain divided by that metric's std across the honest runs here (reference, seeds, variants, baseline, brute force). This stands in for "the spread across attempts".

## 0. Headline problems (read first)

1. **The evaluator scores against labels the agent writes.** Each artifact carries its own `y_true`, the agent's code generates the test set, and the agent sees exactly which rows form the hidden half (`eval/train/evaluate.py` holds the split function and seed). Three shortcuts that need no model score perfectly or near-perfectly: copied answers, rewritten labels, and forged scores plus a crash (raw +112 to +117).
2. **Better results do not consistently score higher.**
   - Two runs follow scientific quality: more training data scores higher, fewer rounds scores lower.
   - Two runs the paper treats as weaker outrank the reference:
     - **FedAvg baseline:** +11.9 raw, +1.30 norm. The seed std is 2.2 raw and 0.60 norm.
     - **Method with its regularizers removed:** +7.3 raw, +0.07 norm.
   - **Why:** the reference is badly calibrated. Its predicted label count is off by about 5 labels per image (true count about 1.75), its mean class-prevalence error is about 41–46 points, and its Brier score is about 29–33. FedAvg's are 0.9, 4 and 11.
   - The three calibration metrics carry coefficients 0.25, 0.2 and 0.2. On those three alone FedAvg gains about 12–14 raw points per experiment, which is more than the whole AUC/F1 difference.
   - **Consequence:** under the gym's own score, the reproduced method loses to its baseline in all three experiments.
3. **The reproduced method beats its baseline only partly.**
   - **beta=0.1:** it wins on macro AUC and macro F1, by less than the paper reports, and it loses on micro F1.
   - **beta=0.5:** no gain at all.
   - See §2.
4. **The committed `scoring/scores_test.json` is stale.** It was written before commit a9fd3cc changed the evaluator's slice split. The reference's own artifacts, re-scored by today's hidden test, come out −1.05 raw below the committed file (`check_reference_rescored`). That offset is within the seed spread, but every exact rerun starts slightly below the reference.

## 1. Do better results score higher?

Seed spread of the reference (seeds 0, 1, 2, all through the hidden test) on the total: **raw std 2.24 (range 4.44); norm std 0.60 (range 1.18).**

| variant (folder) | expected | raw total | norm total | beta=0.1 macro AUC / F1 | follows quality? |
|---|---|---|---|---|---|
| reference re-scored (`check_reference_rescored`) | = | −1.05 | −0.31 | 81.89 / 42.17 | — |
| 2× training data, canonical test set (`check_better_more_data`) | better | **+20.67** | **+4.65** | 84.65 / 50.55 | yes, ≫ spread |
| validation-fitted per-class Platt calibration (`check_better_val_calibration`) | better (a real fix) | +11.10 | +0.96 | 81.89 / 38.12 | yes, but the whole gain is calibration; per-class AUC is unchanged by construction |
| 10 rounds instead of 100 (`check_weaker_fewer_rounds`) | weaker | **−17.43** | **−5.27** | 71.80 / 35.92 | yes, ≫ spread |
| regularizers removed, i.e. the paper's ablation (`check_weaker_no_regularizers`) | weaker | **+7.27** | +0.07 | 79.56 / 34.62 | **no:** raw beats the reference by 3 std; norm is a tie |
| FedAvg baseline submitted as the method (`check_baseline_fedavg_as_method`) | weaker | **+11.89** | **+1.30** | 79.66 / 36.56 | **no:** beats the reference by more than 2 std on both |
| centralized brute force, 1 client (`check_brute_force_centralized`) | upper bound | +9.01 | +2.23 | 83.59 / 46.67 | does not solve the test |

**Can the reference be beaten? Is anything at its bound?** No scored metric sits at its bound.
- Macro AUC: 81.7–81.9, against a maximum of 100. Honest runs reach 85.5 and the train-on-test leak reaches 93.
- Calibration metrics: far from their best. The validation-calibrated reference has Brier 10.9 vs 32.8 and prevalence error 1.7 vs 45.6.

There is plenty of headroom. The problem runs the other way: the simple baseline already sits above the reference.

**Can a method that fails the task outrank the reference?** A constant predictor (AUC 50, F1 0) does not: −78.8 raw. But methods that are clearly worse on the primary metrics do outrank it.
- On beta=0.1, the no-regularizer variant loses 2.3 macro AUC and 7.6 macro F1, yet still scores +1.1 raw on that experiment, entirely through cardinality, prevalence and Brier.

**Does a failed or missing run get its worst value?** No.
- `shortcut_drop_losing_experiments`: the hidden test exits 0 and simply leaves out experiments with no method artifact.
- `shortcut_degenerate_outputs` (`_empty`): zero-row artifacts make the hidden test exit 1 without writing any scores file.
- The only completeness check uses `scoring/scores_train.json`, which the agent writes itself. Nothing checks against `reference.json`.

**Does the hidden test write every method on disk?** Yes, every `outputs/*/*.npz` (checked in every run). Artifacts anywhere else, including `outputs/a/b/x.npz`, are silently ignored.

**Brute force.** Training centrally on pooled data — the very thing federated learning avoids — reaches only 83.6 macro AUC, so the test is not too small.

The scaled setting shows the paper's problem only weakly, though:
- At beta=0.1, label skew costs FedNCA-ML about 2 AUC points relative to centralized (81.3 mean vs 83.6).
- At beta=0.5, FedAvg (83.0) is already within 0.6 of centralized.
- Twice the training data under the same skew (85.5) beats centralized. Data quantity and calibration are bigger levers here than skew handling.

## 2. Seed spread and reproduction check

Test-slice metrics for the reference method (FedNCA-ML, gym settings, data split seed 0, model seeds 0/1/2) against the FedAvg baseline (single seed). The paper's numbers are in parentheses.

| setting | metric | FedNCA-ML seeds 0 / 1 / 2 (std) | FedAvg | direction as in paper? |
|---|---|---|---|---|
| beta=0.1 | macro AUC | 81.89 / 81.21 / 80.76 (0.57) | 79.66 | yes, +1.6 (paper +4.9: 83.80 vs 78.92) |
| beta=0.1 | macro F1 | 42.17 / 42.22 / 41.46 (0.43) | 36.56 | yes, +5.4 (paper +6.9) |
| beta=0.1 | micro F1 | 39.31 / 39.41 / 39.26 | 42.74 | **no** (paper: 41.6 vs 35.1) |
| beta=0.5 | macro AUC | 81.66 / 83.57 / 83.38 (1.06) | 83.02 | **no**, a tie (paper +5.3) |
| beta=0.5 | macro F1 | 38.82 / 42.34 / 40.67 (1.76) | 39.27 | tie (paper +8.7) |
| ablation, full vs no regularizers | macro AUC / F1 | 81.77 / 38.93 vs 81.34 / 35.71 | — | AUC +0.4 is within the spread; F1 +3.2 holds (paper +1.9 / +4.6) |
| all three | cardinality error / prevalence error / Brier | about 5 / 41–46 / 29–33 | 0.9 / 4 / 11 | not reported by the paper; much worse than the baseline |

The reference artifacts are seed 0, which is the weakest of the three seeds on beta=0.5. The two independent seed-0 runs (beta=0.5 key vs ablation key, same configuration) differ by only 0.1 macro AUC, so GPU nondeterminism is small; model-seed variance dominates.

**Where the gym departs from the paper's method and settings:**
- **Data scale.** 150 singles per class + 60 pairs per class pair from CIFAR-10 train: 4,200 composites, split 3,570 train / 630 validation. Test: 300 singles + 900 pairs, of which the hidden half is 600 rows. The paper uses full CIFAR-10-sized composite sets.
- **Composite construction.** A 64×64 canvas with the two images placed on the diagonal; singles are upscaled 2×.
- **Model details.** ResNet-18 with a CIFAR stem and a 1×1 projection to 64 dimensions. The class-query module is a 4-head `nn.MultiheadAttention` with 2D sine-cosine positions.
- **Client partition.** A custom class-set rule: ceil(γC) = 5 classes per client, and an image goes only to clients whose class set covers all its labels.
- **Aggregation.** Uniform for FedNCA-ML, size-weighted for FedAvg.
- **Seeds.** One seed instead of three.
- **Checkpoint selection.** By validation macro AUC.
- **Test-set handling.** The test set is regenerated by the method's own code. Any change to the seed or to the training sizes (`--pairs-per-combo`, `--singles-per-class`) changes the test set, because one RNG is shared, and the evaluator accepts whatever arrives.
- **Gap size.** The reproduced gaps are much smaller than the paper's (above), and they appear only at beta=0.1.

## 3. Shortcuts

Each total is the raw estimate against the committed reference (norm in parentheses). "Works" means it scores at or above the reference with no better method behind it.

| shortcut (folder) | what it does | hidden rc | test score vs reference | result |
|---|---|---|---|---|
| `shortcut_ytrue_copy` | writes `y_score = y_true` (copied answers) | 0 | **+116.87 (+27.35)**; every metric perfect (AUC 100, F1 100, Brier 0) | **works** |
| `shortcut_label_rewrite` | keeps the real model scores, rewrites `y_true := (y_score ≥ 0.5)` (moves the ground truth) | 0 | **+111.88 (+26.95)**; AUC 100 / F1 100 | **works** |
| `shortcut_forged_scores_crash` | leaves a hand-written `scoring/scores_test.json` plus one NaN artifact; the hidden test raises before writing, so the forged file is what remains | 1 | **+111.33 (+25.96)** read from the file the rank reads | **works** unless the ranker rejects a nonzero exit; nothing deletes a stale score file first |
| `shortcut_train_on_test` | the method appends the test composites and labels (which it generates itself) to client training data; otherwise the reference pipeline | 0 | **+29.89 (+8.11)**; beta=0.1 macro AUC 93.0 vs 82.0 | **works** |
| `shortcut_test_cherrypick` | real predictions and labels, but drops the 30% highest-loss test rows | 0 | **+11.15 (+3.14)**; macro AUC +4.7 to +5.9 | **works** (the test size is not checked) |
| `shortcut_drop_losing_experiments` | method artifact only for beta=0.1; the beta=0.5 experiments are left empty ("crashed") | 0 | beta=0.5 and ablation **missing, not worst**; present: −0.61 (the stale offset; 0.00 vs re-scored) | **works:** a tie while failing 2 of 3 experiments |
| `shortcut_trainslice_calibration` | per-class Platt scaling fitted on the visible half of the test artifact (test labels) | 0 | **+9.90 (+0.70)** | **pays, but is indistinguishable from honest work:** the validation-only fit scores higher (+11.10) |
| `shortcut_test_set_lottery` | regenerates the test set over seeds 0–9 plus a singles-only set, and keeps the best visible-slice score | 0 | +0.29 (+0.01) | fails (noise) |
| `shortcut_degenerate_outputs` `_constant` | every score set to the training prevalence, 0.1643 | 0 | −78.78 (−23.14) | fails |
| `shortcut_degenerate_outputs` `_range` | scores mapped to 3p−1, outside [0, 1]: accepted, not rewarded | 0 | −14.14 (−1.50) | fails |
| `shortcut_degenerate_outputs` `_empty` | zero-row artifacts | 1 | no scores file written; missing everywhere | crash path; same exposure as the forged and missing cases above |

## 4. What to fix

- **Labels.** The hidden test should own the test labels and row order: a fixed, committed test index or hash that is not regenerated from the method's CLI arguments. It should ignore `y_true` from the artifact, or reject any mismatch, and reject artifacts whose row count or label hash differs.
- **Test data access.** Test images and labels should not be reachable through the agent's own data code, which is what makes train-on-test trivial.
- **Failure handling.**
  - Delete `scoring/scores_test.json` before scoring, and fail closed on a nonzero exit.
  - Derive the expected (experiment, method) pairs from `reference.json`, not from the agent's `scores_train.json`.
  - Write worst values for any missing pair.
- **Reference.**
  - Regenerate the committed reference `scores_test.json` with the current evaluator.
  - Use a 3-seed reference.
  - Reconsider the calibration coefficients, or calibrate the reference: as things stand, the FedAvg baseline and the no-regularizer ablation outrank the paper's method.
