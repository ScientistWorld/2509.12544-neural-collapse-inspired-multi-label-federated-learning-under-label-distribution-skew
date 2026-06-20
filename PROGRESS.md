# Progress

## What Works

- The workspace now contains an implementation of the paper's core algorithmic components for the multi-label CIFAR-10 setting: composite data generation, label-skewed client partitioning, FedAvg communication rounds, ResNet-18 spatial features, fixed simplex ETF prototypes, LADM cross-attention, BCE, negative rejection loss, and positive prototype contrastive loss.
- `eval/` is independent from `method/` and evaluates saved `.npz` prediction artifacts.
- `python validate.py --reference-only` passes.

## Results

- GPU smoke job `7fc2f793-b06` ran successfully at very small scale.
- Smoke FedAvg: macro-AUC 55.03, macro-F1 11.44, micro-AUC 51.73, micro-F1 23.34.
- Smoke FedNCA-ML: macro-AUC 52.88, macro-F1 16.93, micro-AUC 50.81, micro-F1 25.78.
- These scores establish execution but not the core claim; the next job scales to 16 communication rounds and a larger composite dataset.

## Remaining

- Run the prepared larger CIFAR-10 job and compare FedNCA-ML against FedAvg for the core claim.
- Add the CIFAR ablation experiment if budget remains.

## Issues

- Inherited workspace had no real implementation or evaluator.
- Local login environment does not have PyTorch installed; actual execution is deferred to the container setup and compute job as required by the protocol.
- The 2-round smoke run was near-random in AUC, so it cannot support `core_claim`.

## Deviations from Paper

- The prepared smoke job scales CIFAR-10 training down to 2 communication rounds and a reduced composite sample count to verify the pipeline within the test budget. The algorithmic procedure is unchanged.
- The paper uses 100 rounds and reports three seeds. Larger runs should increase `--rounds`, `--pairs-per-combo`, and `--singles-per-class`.
