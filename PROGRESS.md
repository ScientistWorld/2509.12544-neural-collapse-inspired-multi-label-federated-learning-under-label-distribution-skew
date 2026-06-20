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

## Remaining

- Run the paper's second CIFAR-10 setting, `beta=0.1, gamma=0.5`, where client label proportions are more skewed and the paper reports a larger FedNCA-ML advantage over FedAvg.
- Add the CIFAR ablation experiment if budget remains.

## Issues

- Inherited workspace had no real implementation or evaluator.
- Local login environment does not have PyTorch installed; actual execution is deferred to the container setup and compute job as required by the protocol.
- The 2-round smoke run was near-random in AUC, so it cannot support `core_claim`.
- The 16-round run selected checkpoints using per-label accuracy, a poor multi-label proxy under class imbalance. `method/train.py` now records validation macro/micro AUC and F1 and selects by macro-AUC by default.
- The 24-round trajectory suggests the proposed method is still improving, but the current one-hour job cap makes a full 100-round CIFAR run impractical in one submission. The next job tests the stronger skew condition reported in the paper.

## Deviations from Paper

- The prepared smoke job scales CIFAR-10 training down to 2 communication rounds and a reduced composite sample count to verify the pipeline within the test budget. The algorithmic procedure is unchanged.
- The paper uses 100 rounds and reports three seeds. Larger runs should increase `--rounds`, `--pairs-per-combo`, and `--singles-per-class`.
- The active reproduction still uses a scaled sample count and fewer rounds than the paper to fit the available job budget; the model, losses, client partitioning, and evaluation metrics preserve the paper's procedure.
