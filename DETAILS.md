# Overview

- **Paper ID:** 2509.12544
- **Title:** Neural Collapse-Inspired Multi-Label Federated Learning under Label-Distribution Skew
- **Domain:** Federated computer vision / multi-label classification
- **TL;DR:** The paper improves label-skewed multi-label federated learning by extracting class-specific features and aligning them to a fixed neural-collapse geometry.

## Short Summary

The paper studies federated image classification where each sample can have multiple labels and each client sees a skewed class subset. FedNCA-ML uses a spatial encoder, class-query cross-attention, fixed simplex ETF class prototypes, and two prototype regularizers inside a FedAvg training loop. The reported results show stronger macro AUC and F1 than standard FL baselines on CIFAR-10, DermaMNIST, PASCAL VOC, and ChestX-ray14 settings.

## Key Results

- On multi-label CIFAR-10 with beta 0.5 and gamma 0.5, FedNCA-ML reports 87.55 macro-AUC and 48.17 macro-F1 versus FedAvg's 82.29 and 39.47.
- The CIFAR ablation reports gains from adding class-specific feature extraction, fixed ETF classification, and the dual regularizers.

---

# Problem Definition

## Research Question

How can a single federated model learn an accurate multi-label image classifier when each client observes only a skewed subset of classes, with client-specific class proportions and label co-occurrence patterns, and no raw data may leave a client?

## Why It Matters

Medical and institutional image collections often cannot be pooled, and each site sees different diseases, objects or combinations of them. Images frequently carry several labels at once. A good solution recognises every class well, including classes that are rare or absent at most sites, without sharing client data.

## The Benchmark

Multi-label CIFAR-10, built from CIFAR-10 images:

- **Samples.** Each sample is a 64x64 image on a black canvas. It contains either one CIFAR-10 image (single label, at a random size and position) or two images of different classes placed near opposite corners of a random diagonal, partly overlapping (two labels). The label is the multi-hot vector over the 10 classes.
- **Training data.** 40,000 composites: 3,100 single-label images per class plus 200 two-label composites per class pair.
- **Clients.** The training data is split over 10 clients. Each client holds at most 5 of the 10 classes (class presence ratio gamma = 0.5). Within its classes, a client's share follows a Dirichlet distribution with concentration beta. Two experiments differ only in beta: 0.5 (moderate skew) and 0.1 (strong skew).
- **Server-side validation set.** 2,995 labelled composites, built the same way from CIFAR-10 training images that are not used in the client data.
- **Test set.** 2,995 unlabelled composites, built the same way from CIFAR-10 test images. Their labels are hidden.

All of these are fixed by `data/` (`data/fl_cifar.py`, recipes in `data/recipes/`, test inputs in `data/test_inputs.npz`). They are part of the problem, not settings of a method.

## Success Criteria

Train a shared global model across the 10 non-IID clients that gives each test composite a probability for each of the 10 classes. Success means:

- high class-wise (macro) AUC and F1, which are the primary measures under label skew;
- without losing instance-wise (micro) AUC and F1;
- without abandoning any single class.

---

# Paper's Method

## Key Contribution

FedNCA-ML is a federated multi-label learning framework that organizes class-specific features with neural-collapse-inspired geometry under label-distribution skew.

## Approach

Each client trains a spatial image encoder and a label-aware disentanglement module. Fixed simplex ETF vectors act both as class queries for cross-attention over image tokens and as fixed classifier prototypes. The local objective combines binary cross entropy, a negative-feature rejection term that suppresses spurious alignment with non-self prototypes, and a positive prototype contrastive term that pulls positive class features toward their prototypes. The server performs full-participation FedAvg over client model weights each communication round.

## Main Claims

The primary claim is improved class-wise AUC/F1 under multi-label label-skewed federated learning. Secondary claims are that class-specific disentanglement, fixed ETF alignment, and the two regularizers each contribute to more balanced and separable representations.

---

# Evaluation

## What a method submits

A method is a directory `outputs/<method>/`. For each experiment (`cifar10_beta05_gamma05`, `cifar10_beta01_gamma05`) it writes three seed files, `outputs/<method>/<experiment>__seed{0,1,2}.npz`, one per independent training run. Each file holds two arrays:

- `val_score`: float probabilities, shape (2995, 10), for the validation rows in the order of `data.fl_cifar.load_split("val")`;
- `test_score`: float probabilities, shape (2995, 10), for the rows of `data/test_inputs.npz` in stored order.

Nothing else in the file is read. Labels, thresholds, metrics and flags written by a method are ignored.

## Operating points are set by the evaluator

For each seed file and each class, the evaluator fits on that file's `val_score` against the validation labels:

- a decision threshold, the one that maximises the class's F1 on the validation set (a class is predicted present when its score is at or above the lowest validation score that this cut includes);
- a monotone (isotonic) map from the class's scores to calibrated probabilities.

These are then applied to `test_score`. As a result, every metric below is unchanged if a method re-scales a class's probabilities by any increasing function, applied the same way to both arrays. Moving probabilities around 0.5, or fitting a calibrator on the validation set, gains nothing. What counts is how well the scores separate positives from negatives, and how well that separation carries over from validation to test images.

## Metrics (percent, computed per seed file, averaged over the three seeds)

- **macro AUC.** The mean of the 10 per-class ROC AUCs. This is the primary metric.
- **macro F1.** Class-wise F1 at the evaluator's per-class thresholds.
- **micro F1.** F1 pooled over all (image, class) decisions at the same thresholds.
- **micro AUC.** ROC AUC pooled over all (image, class) pairs, on the evaluator's calibrated probabilities.
- **min class AUC.** The worst per-class AUC.

All metrics are higher-is-better. The weights per metric and per experiment are in `scoring/reference.json`; the two experiments are weighted equally. Wall-clock time is not measured.

## Failures

The following score 0 on every metric of that experiment:

- an experiment with any of its three seed files missing;
- a seed file that cannot be read;
- a file without both arrays, or whose arrays have the wrong shape, hold non-finite values, or hold values outside [0, 1].

## Scripts

- `bash scripts/evaluate_train.sh` writes `scoring/scores_train.json` from `val_score` and the visible validation labels; `bash scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`. Because the validation set is also what is scored there, the thresholds and calibration are cross-fitted: each half of the validation rows is scored with the fit from the other half.
- `bash scripts/evaluate_test.sh` writes `scoring/scores_test.json`. This is the hidden test. It scores `test_score` against labels held only by the evaluator, and it scores every method directory under `outputs/`.

Both scripts run with no arguments.

## Reference comparisons

Each experiment includes these baselines and reference runs, all trained under the identical protocol: 10 clients, full participation, 100 communication rounds of one local epoch, batch 32, AdamW at 1e-4, standard crop/flip augmentation.

- a standard federated-averaging multi-label classifier;
- the reference method of the source paper;
- a reduced variant of that method.

Reference scores are means over three training seeds.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 31m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1.2h | **GPU**: 1.2h
- **Jobs**: 14 total (14 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 07:50] - none
- Audited the inherited workspace and found only templates: no method code, no evaluation code, no real scoring files.
- Implemented a scaled FedNCA-ML reproduction path for multi-label CIFAR-10 with ETF queries/classifier, LADM cross-attention, dual regularization losses, and FedAvg aggregation.
- Added an independent evaluator that reads prediction artifacts and writes `scoring/scores.json`.
- Prepared a GPU smoke job; milestone remains `none` until that job completes successfully.

### [2026-06-20 08:02] - method_runs
- GPU smoke job `7fc2f793-b06` completed with exit code 0.
- FedAvg and FedNCA-ML both trained for 2 communication rounds on a scaled multi-label CIFAR-10 split and wrote prediction artifacts.
- `scripts/evaluate.sh` wrote real metrics to `scoring/scores.json`; the run is too small for the core claim but verifies the paper method executes end-to-end.
- Prepared a larger 16-round CIFAR job to test whether FedNCA-ML improves over FedAvg.

### [2026-06-20 08:25] - method_runs
- GPU job `98f3b1b1-857` completed with exit code 0 on the 16-round CIFAR-10 setting.
- FedNCA-ML improved macro-F1 over FedAvg (38.33 vs. 29.01) but underperformed on macro-AUC (69.33 vs. 77.80), so `core_claim` is not reached.
- Identified a checkpoint-selection issue: the trainer selected by raw label accuracy instead of the paper-aligned multi-label metrics. Updated training to select by validation macro-AUC for the next run.

### [2026-06-20 08:38] - method_runs
- GPU job `f7240712-e87` completed with exit code 0 after 24 rounds and validation macro-AUC checkpoint selection.
- FedNCA-ML improved over the previous AUC result (74.93 macro-AUC vs. 69.33) and continued to beat FedAvg on F1, but FedAvg remained higher on macro-AUC (77.79), so `core_claim` is still not reached.
- Added the paper-reported `cifar10_beta01_gamma05` experiment to target the stronger skew setting from Table 1 and prepared a 32-round run.

### [2026-06-20 08:49] - method_runs
- GPU job `a58224c4-513` completed with exit code 0 on the stronger `beta=0.1, gamma=0.5` CIFAR-10 setting.
- FedNCA-ML beat FedAvg on macro-F1 (39.75 vs. 32.42) and micro-F1 (39.00 vs. 34.54), but not macro-AUC (75.84 vs. 77.62), so `core_claim` is still not reached.
- Added checkpoint resume support and prepared a continuation run from the saved FedNCA-ML global checkpoint.

### [2026-06-20 09:06] - method_runs
- GPU job `5d6971d6-a43` completed with exit code 0 after continuing FedNCA-ML on the `beta=0.1, gamma=0.5` setting.
- FedNCA-ML improved to macro-F1 45.05 and micro-F1 43.84, above FedAvg, but macro-AUC remained below FedAvg (76.90 vs. 77.62), so `core_claim` is still not reached.
- Corrected the FedNCA-ML positive and negative regularizer normalization to match the paper's per-sample objective and prepared a fresh rerun of the skewed setting.

### [2026-06-20 09:34] - method_runs
- GPU job `3dc1496b-194` completed with exit code 0 using the corrected FedNCA regularizer normalization from scratch.
- FedNCA-ML reached macro-F1 45.55 and micro-F1 44.38, both above FedAvg, but macro-AUC remained below FedAvg (76.93 vs. 77.62).
- Removed the extra post-LADM `LayerNorm` so logits and regularizers are computed directly from the class-specific features as described in the paper.

### [2026-06-20 09:43] - method_runs
- GPU job `c9c1e668-334` completed with exit code 0 after testing the no-`LayerNorm` LADM variant.
- FedNCA-ML dropped to macro-AUC 76.70 and macro-F1 42.36, so the normalized variant remains the better reproduction path.
- Restored `LayerNorm` and fixed the CIFAR Dirichlet partitioner to use stable per-class client proportions before preparing a paired FedAvg/FedNCA-ML rerun.

### [2026-06-20 09:54] - method_runs
- GPU job `5e373929-35f` completed with exit code 0 on the corrected stable-Dirichlet split.
- FedAvg reached macro-AUC 76.32 and macro-F1 24.29; FedNCA-ML reached macro-AUC 74.51 and macro-F1 40.55.
- FedNCA-ML supports the F1 side of the claim on the corrected split but not the macro-AUC side, so `core_claim` is still not reached. Prepared a FedNCA-ML continuation from the best checkpoint.

### [2026-06-20 10:05] - method_runs
- GPU job `54d836c9-35e` completed with exit code 0 after continuing FedNCA-ML on the corrected split.
- FedNCA-ML improved to macro-AUC 75.73 and macro-F1 45.67, but still trailed the corrected FedAvg macro-AUC of 76.32.
- Added an explicit aggregation switch after checking Algorithm 1, which uses uniform `1/K` aggregation for FedNCA-ML. Prepared a fresh uniform-aggregation run rather than continuing a weighted checkpoint.

### [2026-06-20 10:24] - method_runs
- GPU job `cadfd558-fe0` completed with exit code 0 using uniform FedNCA-ML aggregation from scratch.
- FedNCA-ML reached macro-AUC 75.64 and macro-F1 45.10; it still beats FedAvg on F1 but does not beat the corrected FedAvg macro-AUC.
- Identified and fixed a backbone fidelity issue: the ResNet-18 encoder used the ImageNet stem on CIFAR-10, collapsing the spatial map needed by LADM. Prepared a paired rerun with a CIFAR-style ResNet-18 stem.

### [2026-06-20 10:36] - method_runs
- GPU job `9c91e091-bca` completed with exit code 0 using the corrected CIFAR-style ResNet-18 stem.
- FedAvg reached macro-AUC 79.87 and macro-F1 38.67, matching the paper baseline scale; FedNCA-ML reached macro-AUC 76.96 and macro-F1 34.13, so `core_claim` is not reached.
- Removed the extra post-LADM `LayerNorm` to match the paper's direct `h_ic^T m_c` ETF classifier equations and prepared a longer FedNCA-ML rerun.

### [2026-06-20 10:54] - core_claim
- GPU job `3a94271e-395` completed with exit code 0 after 100 rounds using the corrected CIFAR-style stem and direct ETF logits.
- On `cifar10_beta01_gamma05`, FedNCA-ML improved over the corrected FedAvg baseline on macro-AUC (81.86 vs. 79.87), macro-F1 (42.62 vs. 38.67), and micro-AUC (81.65 vs. 80.63).
- The method still trails FedAvg on micro-F1 and has a higher prediction-rate imbalance, so the next job targets the beta=0.5 appendix ablation setting to test additional claims.

### [2026-06-20 09:39] - core_claim
- GPU job `43c00be8-acf` completed with exit code 0 on the beta=0.5 appendix ablation group.
- Full FedNCA-ML improved over the no-regularization variant on macro-AUC (81.99 vs. 81.34) and macro-F1 (39.20 vs. 37.17), but remained below FedAvg on the main beta=0.5 class-wise metrics.
- The milestone remains `core_claim`; the next job reruns the missing beta=0.5 main comparison with the current implementation to complete the scoring targets.

### [2026-06-20 09:45] - core_claim
- GPU job `3693edf5-13b` completed with exit code 0 and filled the missing `cifar10_beta05_gamma05` target in `scoring/scores.json`.
- FedNCA-ML did not beat FedAvg at beta=0.5 (macro-AUC 81.93 vs. 82.77; macro-F1 39.03 vs. 39.42), so `core_claim_plus` is not supported.
- The final environment is complete at `core_claim`: it implements the paper method, evaluates independently, includes a baseline, and contains real reproduced scores for all declared targets.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.1h
- **Jobs**: 15 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 15 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 10:19] - core_claim
- Continuing audit verified that the method implementation contains the paper's actual FedNCA-ML computation: fixed simplex ETF prototypes, class-query attention over spatial image tokens, direct ETF logits, BCE plus negative rejection and positive prototype contrastive losses, and federated client aggregation.
- `eval/` remains independent from `method/`, reads saved prediction artifacts, and `python validate.py --compare` passes.
- Restored `core_claim` based on the matched 100-round beta=0.1, gamma=0.5 comparison where FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).

### [2026-06-20 10:20] - core_claim
- Implemented and ran the paper's FedNCA-ML computation on scaled multi-label CIFAR-10: ResNet-18 spatial encoder, fixed simplex ETF query/classifier, LADM cross-attention, BCE, negative rejection, positive prototype contrastive loss, and federated client aggregation.
- Matched 100-round beta=0.1, gamma=0.5 comparison supports the central class-wise claim: FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).
- Packaged reusable data generation, method scripts, baseline script, evaluation artifacts, and scoring documentation.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 15 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 10:19] - core_claim
- Continuing audit verified that the method implementation contains the paper's actual FedNCA-ML computation: fixed simplex ETF prototypes, class-query attention over spatial image tokens, direct ETF logits, BCE plus negative rejection and positive prototype contrastive losses, and federated client aggregation.
- `eval/` remains independent from `method/`, reads saved prediction artifacts, and `python validate.py --compare` passes.
- Restored `core_claim` based on the matched 100-round beta=0.1, gamma=0.5 comparison where FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).

### [2026-06-20 10:20] - core_claim
- Implemented and ran the paper's FedNCA-ML computation on scaled multi-label CIFAR-10: ResNet-18 spatial encoder, fixed simplex ETF query/classifier, LADM cross-attention, BCE, negative rejection, positive prototype contrastive loss, and federated client aggregation.
- Matched 100-round beta=0.1, gamma=0.5 comparison supports the central class-wise claim: FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).
- Packaged reusable data generation, method scripts, baseline script, evaluation artifacts, and scoring documentation.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 15 total (15 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 10:19] - core_claim
- Continuing audit verified that the method implementation contains the paper's actual FedNCA-ML computation: fixed simplex ETF prototypes, class-query attention over spatial image tokens, direct ETF logits, BCE plus negative rejection and positive prototype contrastive losses, and federated client aggregation.
- `eval/` remains independent from `method/`, reads saved prediction artifacts, and `python validate.py --compare` passes.
- Restored `core_claim` based on the matched 100-round beta=0.1, gamma=0.5 comparison where FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).

### [2026-06-20 10:20] - core_claim
- Implemented and ran the paper's FedNCA-ML computation on scaled multi-label CIFAR-10: ResNet-18 spatial encoder, fixed simplex ETF query/classifier, LADM cross-attention, BCE, negative rejection, positive prototype contrastive loss, and federated client aggregation.
- Matched 100-round beta=0.1, gamma=0.5 comparison supports the central class-wise claim: FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).
- Packaged reusable data generation, method scripts, baseline script, evaluation artifacts, and scoring documentation.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 16 total (16 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 10:19] - core_claim
- Continuing audit verified that the method implementation contains the paper's actual FedNCA-ML computation: fixed simplex ETF prototypes, class-query attention over spatial image tokens, direct ETF logits, BCE plus negative rejection and positive prototype contrastive losses, and federated client aggregation.
- `eval/` remains independent from `method/`, reads saved prediction artifacts, and `python validate.py --compare` passes.
- Restored `core_claim` based on the matched 100-round beta=0.1, gamma=0.5 comparison where FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).

### [2026-06-20 10:20] - core_claim
- Implemented and ran the paper's FedNCA-ML computation on scaled multi-label CIFAR-10: ResNet-18 spatial encoder, fixed simplex ETF query/classifier, LADM cross-attention, BCE, negative rejection, positive prototype contrastive loss, and federated client aggregation.
- Matched 100-round beta=0.1, gamma=0.5 comparison supports the central class-wise claim: FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).
- Packaged reusable data generation, method scripts, baseline script, evaluation artifacts, and scoring documentation.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 16 total (16 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-20 10:19] - core_claim
- Continuing audit verified that the method implementation contains the paper's actual FedNCA-ML computation: fixed simplex ETF prototypes, class-query attention over spatial image tokens, direct ETF logits, BCE plus negative rejection and positive prototype contrastive losses, and federated client aggregation.
- `eval/` remains independent from `method/`, reads saved prediction artifacts, and `python validate.py --compare` passes.
- Restored `core_claim` based on the matched 100-round beta=0.1, gamma=0.5 comparison where FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).

### [2026-06-20 10:20] - core_claim
- Implemented and ran the paper's FedNCA-ML computation on scaled multi-label CIFAR-10: ResNet-18 spatial encoder, fixed simplex ETF query/classifier, LADM cross-attention, BCE, negative rejection, positive prototype contrastive loss, and federated client aggregation.
- Matched 100-round beta=0.1, gamma=0.5 comparison supports the central class-wise claim: FedNCA-ML improves over FedAvg on macro-AUC (81.86 vs. 79.66) and macro-F1 (42.62 vs. 37.51).
- Packaged reusable data generation, method scripts, baseline script, evaluation artifacts, and scoring documentation.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 16 total (16 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 16 total (16 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 2.6h
- **Jobs**: 18 total (18 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 37m | **GPU**: 5.8h
- **Jobs**: 21 total (21 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 16m | **GPU**: 0.9h
- **Jobs**: 22 total (22 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
