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
