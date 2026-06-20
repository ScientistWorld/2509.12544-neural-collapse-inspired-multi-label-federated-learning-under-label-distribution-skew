# Progress

## What Works

- The workspace now contains an implementation of the paper's core algorithmic components for the multi-label CIFAR-10 setting: composite data generation, label-skewed client partitioning, FedAvg communication rounds, ResNet-18 spatial features, fixed simplex ETF prototypes, LADM cross-attention, BCE, negative rejection loss, and positive prototype contrastive loss.
- `eval/` is independent from `method/` and evaluates saved `.npz` prediction artifacts.
- `python validate.py --reference-only` passes.

## Results

- No reproduced scores yet. A GPU smoke job is prepared to run FedAvg and FedNCA-ML at a small scale and write `scoring/scores.json`.

## Remaining

- Run the prepared smoke job and inspect whether the method executes end-to-end.
- If the smoke job passes, run a larger CIFAR-10 job and compare FedNCA-ML against FedAvg for the core claim.
- Add the CIFAR ablation experiment if budget remains.

## Issues

- Inherited workspace had no real implementation or evaluator.
- Local login environment does not have PyTorch installed; actual execution is deferred to the container setup and compute job as required by the protocol.

## Deviations from Paper

- The prepared smoke job scales CIFAR-10 training down to 2 communication rounds and a reduced composite sample count to verify the pipeline within the test budget. The algorithmic procedure is unchanged.
- The paper uses 100 rounds and reports three seeds. Larger runs should increase `--rounds`, `--pairs-per-combo`, and `--singles-per-class`.
