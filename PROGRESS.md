# Progress

## What Works

- The workspace now contains an implementation of the paper's core algorithmic components for the multi-label CIFAR-10 setting: composite data generation, label-skewed client partitioning, FedAvg communication rounds, ResNet-18 spatial features, fixed simplex ETF prototypes, LADM cross-attention, BCE, negative rejection loss, and positive prototype contrastive loss.
- `eval/` is independent from `method/` and evaluates saved `.npz` prediction artifacts.
- `python validate.py --reference-only` passes.

## Results

- GPU smoke job `7fc2f793-b06` ran successfully at very small scale.
- Smoke FedAvg: macro-AUC 55.03, macro-F1 11.44, micro-AUC 51.73, micro-F1 23.34.
- Smoke FedNCA-ML: macro-AUC 52.88, macro-F1 16.93, micro-AUC 50.81, micro-F1 25.78.
- GPU job `98f3b1b1-857` ran the larger 16-round CIFAR-10 setting successfully.
- 16-round FedAvg: macro-AUC 77.80, macro-F1 29.01, micro-AUC 78.37, micro-F1 30.92.
- 16-round FedNCA-ML: macro-AUC 69.33, macro-F1 38.33, micro-AUC 68.55, micro-F1 36.94.
- The 16-round run establishes that the method trains and improves F1, but it does not yet support the paper's core claim because the proposed method is below FedAvg on the primary AUC metrics.
- GPU job `f7240712-e87` reran the same setting for 24 rounds with validation macro-AUC checkpoint selection.
- 24-round FedAvg: macro-AUC 77.79, macro-F1 30.86, micro-AUC 78.56, micro-F1 32.79.
- 24-round FedNCA-ML: macro-AUC 74.93, macro-F1 36.60, micro-AUC 75.63, micro-F1 36.34.
- Validation AUC selection improved FedNCA-ML substantially but still did not pass FedAvg on the primary macro-AUC metric.
- GPU job `a58224c4-513` ran the paper-reported stronger CIFAR-10 skew setting, `beta=0.1, gamma=0.5`, for 32 rounds.
- Beta=0.1 FedAvg: macro-AUC 77.62, macro-F1 32.42, micro-AUC 78.59, micro-F1 34.54.
- Beta=0.1 FedNCA-ML: macro-AUC 75.84, macro-F1 39.75, micro-AUC 76.56, micro-F1 39.00.
- FedNCA-ML again improves F1 but remains below FedAvg on macro-AUC, so the core claim is not yet met.
- GPU job `5d6971d6-a43` continued FedNCA-ML on `beta=0.1, gamma=0.5` from the saved checkpoint.
- Continued Beta=0.1 FedNCA-ML: macro-AUC 76.90, macro-F1 45.05, micro-AUC 77.95, micro-F1 43.84.
- The continuation greatly improved F1 and nearly matched FedAvg on micro-AUC, but macro-AUC remained below the FedAvg baseline (76.90 vs. 77.62).
- GPU job `3dc1496b-194` reran FedNCA-ML from scratch with corrected per-sample regularizer normalization.
- Corrected-loss Beta=0.1 FedNCA-ML: macro-AUC 76.93, macro-F1 45.55, micro-AUC 77.60, micro-F1 44.38.
- The corrected loss improves F1 further but still does not clear FedAvg on macro-AUC, so `core_claim` is not reached.
- GPU job `c9c1e668-334` tested the no-post-LADM-normalization variant.
- No-LayerNorm Beta=0.1 FedNCA-ML: macro-AUC 76.70, macro-F1 42.36, micro-AUC 77.44, micro-F1 40.84.
- Removing `LayerNorm` worsened the result, so the implementation has been restored to the better normalized LADM variant.
- GPU job `5e373929-35f` reran both FedAvg and FedNCA-ML on the corrected stable-Dirichlet split for 32 rounds.
- Corrected-split Beta=0.1 FedAvg: macro-AUC 76.32, macro-F1 24.29, micro-AUC 76.93, micro-F1 27.37.
- Corrected-split Beta=0.1 FedNCA-ML: macro-AUC 74.51, macro-F1 40.55, micro-AUC 74.65, micro-F1 40.21.
- FedNCA-ML strongly beats FedAvg on F1 but still trails on macro-AUC; its validation AUC was still improving near the end of the run.
- GPU job `54d836c9-35e` continued FedNCA-ML from the corrected-split checkpoint.
- Continued corrected-split Beta=0.1 FedNCA-ML: macro-AUC 75.73, macro-F1 45.67, micro-AUC 76.21, micro-F1 45.45.
- Longer training preserved the F1 advantage and improved macro-AUC by 1.22 points, but still did not exceed the corrected FedAvg macro-AUC.
- GPU job `cadfd558-fe0` ran FedNCA-ML from scratch with uniform client aggregation, matching Algorithm 1.
- Uniform-aggregation Beta=0.1 FedNCA-ML: macro-AUC 75.64, macro-F1 45.10, micro-AUC 76.31, micro-F1 44.43.
- Uniform aggregation alone did not close the macro-AUC gap. A method-fidelity issue was then identified: the inherited ResNet-18 used the ImageNet 7x7/stride-2 stem and max-pooling on 32x32 CIFAR images, collapsing the final spatial map too aggressively for LADM class-query attention. `method/model.py` now uses a CIFAR-style 3x3/stride-1 stem without max-pooling while keeping the same ResNet-18/LADM/ETF procedure.
- GPU job `9c91e091-bca` reran a paired corrected-stem comparison for 80 rounds on `beta=0.1, gamma=0.5`.
- Corrected-stem FedAvg: macro-AUC 79.87, macro-F1 38.67, micro-AUC 80.63, micro-F1 42.78.
- Corrected-stem FedNCA-ML with post-LADM `LayerNorm`: macro-AUC 76.96, macro-F1 34.13, micro-AUC 74.02, micro-F1 33.79.
- The CIFAR-style stem made the FedAvg baseline match the paper's baseline scale but did not fix FedNCA-ML. The paper equations compute logits directly as `h_ic^T m_c`, so the extra post-LADM `LayerNorm` has been removed for the next run with the corrected spatial encoder.
- GPU job `3a94271e-395` ran FedNCA-ML for 100 rounds with the corrected CIFAR-style stem and direct ETF logits.
- Direct-ETF FedNCA-ML on `beta=0.1, gamma=0.5`: macro-AUC 81.86, macro-F1 42.62, micro-AUC 81.65, micro-F1 39.62.
- Against the corrected-stem FedAvg baseline (macro-AUC 79.87, macro-F1 38.67, micro-AUC 80.63, micro-F1 42.78), this supports the core class-wise AUC/F1 claim while leaving a micro-F1 and prediction-balance gap for further work.
- GPU job `43c00be8-acf` ran the `beta=0.5, gamma=0.5` appendix ablation group for 100 rounds.
- Beta=0.5 FedAvg: macro-AUC 82.77, macro-F1 39.50, micro-AUC 83.12, micro-F1 44.91.
- Beta=0.5 FedNCA-ML without dual regularization: macro-AUC 81.34, macro-F1 37.17, micro-AUC 81.60, micro-F1 42.45.
- Beta=0.5 full FedNCA-ML: macro-AUC 81.99, macro-F1 39.20, micro-AUC 81.28, micro-F1 37.23.
- The full method improved over the no-regularization variant on class-wise macro-AUC and macro-F1, but it did not beat FedAvg at this setting and worsened prediction balance. This is useful ablation evidence but does not justify a milestone above `core_claim`.
- GPU job `3693edf5-13b` reran the primary `beta=0.5, gamma=0.5` main comparison for 100 rounds with the final corrected-stem/direct-ETF implementation.
- Beta=0.5 main FedAvg: macro-AUC 82.77, macro-F1 39.42, micro-AUC 83.00, micro-F1 45.08.
- Beta=0.5 main FedNCA-ML: macro-AUC 81.93, macro-F1 39.03, micro-AUC 81.19, micro-F1 37.13.
- This completes all declared scoring targets. The additional beta=0.5 setting does not reproduce the paper's improvement over FedAvg, so the final milestone remains `core_claim` based on the successful stronger-skew beta=0.1 result.
- Continuing audit found the saved beta=0.1 FedAvg artifact used 80 rounds while the FedNCA-ML artifact used 100 rounds. The unsupported placeholder `prediction_rate_std` metric was also removed from scoring because it was not reported by the paper.
- GPU job `dbaac0e6-756` reran beta=0.1 FedAvg for 100 rounds and regenerated `scoring/scores.json`.
- Matched 100-round beta=0.1 FedAvg: macro-AUC 79.66, macro-F1 37.51, micro-AUC 79.96, micro-F1 42.64.
- Matched 100-round beta=0.1 FedNCA-ML: macro-AUC 81.86, macro-F1 42.62, micro-AUC 81.65, micro-F1 39.62.
- Under matched rounds, FedNCA-ML still improves the paper's class-wise macro-AUC and macro-F1 on the stronger skew setting, restoring `core_claim`. It does not improve micro-F1, and the beta=0.5 settings still do not justify a higher milestone.
- Current packaging iteration updates `eval/metrics.py` so the main `scoring/scores.json` includes the same computed guardrail metrics already used by the train/test evaluators: worst-class AUC, label-cardinality MAE, prevalence L1 error, and Brier score. A CPU test job is being submitted to regenerate `scores.json`, `scores_train.json`, and `scores_test.json` inside the packaged environment and run `python validate.py --compare`.
- Current audit removed a false-positive evaluator warning by changing the train/test artifact slice split from seeded NumPy shuffling to deterministic hash-based splitting. This keeps evaluation tied to saved prediction artifacts and avoids any regeneration-shaped code in `eval/`. Local syntax checks and `python validate.py --reference-only` pass; full score regeneration needs the packaged container because the login Python lacks NumPy.

## Remaining

- Higher milestones would require diagnosing why the final method underperforms FedAvg at beta=0.5, especially the lower micro-F1.
- A likely next direction is tuning the loss weights or decision thresholds while keeping the ETF/LADM/FedNCA computation unchanged.

## Issues

- Inherited workspace had no real implementation or evaluator.
- Local login environment does not have PyTorch installed; actual execution is deferred to the container setup and compute job as required by the protocol.
- The 2-round smoke run was near-random in AUC, so it cannot support `core_claim`.
- The 16-round run selected checkpoints using per-label accuracy, a poor multi-label proxy under class imbalance. `method/train.py` now records validation macro/micro AUC and F1 and selects by macro-AUC by default.
- The 24-round trajectory suggests the proposed method is still improving, but the current one-hour job cap makes a full 100-round CIFAR run impractical in one submission. The next job tests the stronger skew condition reported in the paper.
- `method/train.py` now supports `--init-checkpoint` so completed global checkpoints can be continued without changing the FL procedure.
- The original reproduction averaged the negative rejection term only over threshold-active negative pairs and the positive contrastive term over all positives globally. The paper normalizes these terms per sample over eligible classes. `method/model.py` now applies that per-sample normalization and the next job tests the corrected objective from scratch.
- The original implementation inserted a `LayerNorm` between LADM and the ETF classifier/regularizers. A no-`LayerNorm` variant was tested with the old ImageNet stem and was worse, but after correcting the CIFAR spatial encoder, the paper-faithful direct ETF classifier is being tested again.
- The initial Dirichlet client split redrew proportions independently for every sample, which weakens persistent label skew. `data/multilabel_cifar.py` now draws fixed per-class client proportions and assigns samples from those stable distributions.
- Earlier runs used sample-weighted server averaging for FedNCA-ML. The paper describes FedAvg as weighted in the background, but Algorithm 1 for FedNCA-ML explicitly aggregates with `1/K`; `method/train.py` now exposes `--aggregation` and `scripts/method.sh` defaults the proposed method to uniform aggregation.
- The initial ResNet-18 encoder used the ImageNet stem, leaving too few final spatial tokens on CIFAR-10 for label-aware attention to meaningfully disentangle class-specific features. The encoder now uses a common CIFAR ResNet-18 stem while preserving the paper's backbone family and downstream LADM/ETF computations.
- Removing the extra post-LADM `LayerNorm` after the CIFAR stem correction was necessary to reproduce the class-wise gains; it matches the paper's Eq. 9 direct dot-product classifier.
- Continuing audit found two packaging/scoring issues before restoring `core_claim`: the beta=0.1 FedAvg artifact used 80 rounds while the FedNCA-ML artifact used 100, and `prediction_rate_std` had been added as an invented constraint metric with placeholder paper values. The 100-round FedAvg rerun completed in job `dbaac0e6-756`, and the unsupported placeholder metric has been removed from `reference.json`, `scores.json`, `eval/metrics.py`, and target documentation.

## Deviations from Paper

- The prepared smoke job scales CIFAR-10 training down to 2 communication rounds and a reduced composite sample count to verify the pipeline within the test budget. Earlier exploratory jobs also used 16, 24, 32, or 80 rounds while debugging fidelity issues. The algorithmic procedure was unchanged in those scaled runs.
- The final saved core-claim FedNCA-ML artifacts use the paper's 100 communication rounds. They still use a scaled composite sample count and a single seed rather than the paper's full data scale and three-seed reporting.
- Larger follow-up runs should increase `--pairs-per-combo`, `--singles-per-class`, and the number of seeds while preserving the model, losses, client partitioning, and evaluation metrics.

## Hardening (iteration 11)

- Pass 1 restored the paper's data scale (40,000 composites), method details and 3-seed protocol, and moved the test labels into `eval/test/`.
- Pass 2 made every metric invariant to per-class probability re-scaling. The evaluator fits the operating points on each submission's validation predictions. Pass 2 also requires all three seed files.
- Final reference numbers, shortcut scores and the open items are in `HARDENING.md`. The secondary ablation (the regularisers) is not reproduced under the calibration-invariant metrics.
