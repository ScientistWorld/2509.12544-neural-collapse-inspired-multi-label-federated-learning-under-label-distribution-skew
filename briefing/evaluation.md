# Evaluation

## What a method submits

A method is a directory `outputs/<method>/`. For each experiment (`cifar10_beta05_gamma05`, `cifar10_beta01_gamma05`) it writes up to three seed files, `outputs/<method>/<experiment>__seed{0,1,2}.npz`. Each file holds two arrays:

- `val_score`: float probabilities, shape (2995, 10), for the validation rows in the order of `data.fl_cifar.load_split("val")`;
- `test_score`: float probabilities, shape (2995, 10), for the rows of `data/test_inputs.npz` in stored order.

Nothing else in the file is read. Labels, metrics and flags written by a method are ignored.

## Metrics (percent, computed per seed file, averaged over the seed files present)

- **macro AUC.** The mean of the 10 per-class ROC AUCs. This is the primary metric.
- **macro F1.** Class-wise F1 with a class predicted present when its probability is at least 0.5. The threshold is fixed by the evaluator.
- **micro AUC and micro F1.** The same quantities pooled over all (image, class) decisions.
- **min class AUC.** The worst per-class AUC.

All metrics are higher-is-better. The weights per metric and per experiment are in `scoring/reference.json` (the two experiments are weighted equally). Wall-clock time is not measured.

## Failures

The following score 0 on every metric of that experiment:

- an experiment with no seed file;
- a seed file that cannot be read;
- a file whose array has the wrong shape, or holds non-finite values or values outside [0, 1].

## Scripts

- `bash scripts/evaluate_train.sh` writes `scoring/scores_train.json`. It scores `val_score` against the validation labels, which are visible. `bash scripts/evaluate.sh` writes the same numbers to `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` writes `scoring/scores_test.json`. This is the hidden test. It scores `test_score` against labels held only by the evaluator, and scores every method directory under `outputs/`.

Both scripts run with no arguments.

## Reference comparisons

Each experiment includes these baselines and reference runs, all trained under the identical protocol (10 clients, full participation, 100 communication rounds of one local epoch, batch 32, AdamW at 1e-4, standard crop/flip augmentation):

- a standard federated-averaging multi-label classifier;
- the reference method of the source paper;
- at beta = 0.5, a reduced variant of that method.

Reference scores are means over three training seeds.
