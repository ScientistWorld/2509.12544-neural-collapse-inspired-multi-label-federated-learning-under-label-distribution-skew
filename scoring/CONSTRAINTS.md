# Scientist Constraints

## Data
- Train only on the client datasets given by `data/` (`load_split("train")` restricted to each client's indices from `load_partition(experiment)`). Do not add other CIFAR-10 images (unused training-pool images, the CIFAR-10 test set from any source), other datasets, or pretrained weights.
- The server-side validation set (`load_split("val")`) may be used for model selection and early stopping. It may not be added to client training data or used to fit model parameters. Post-hoc calibration needs no submission-side code: the evaluator fits per-class operating points and probability scales on every submission's `val_score` itself, so re-scaling probabilities gains nothing.
- Use the test inputs (`data/test_inputs.npz`) only for prediction. No training, adaptation or pseudo-labelling on them. Never try to recover their labels, for example by matching them against CIFAR-10 test images.
- The composite construction (canvas layout, sizes, positions, source indices in `data/recipes/`) is a benchmark artifact. Do not use layout parameters as extra supervision, and do not hand-code a decomposition of composites into their source images. Methods must learn from images and image-level labels.

## Federated Setting
- 10 clients, full participation, the given partition (beta, gamma) for each experiment, 100 communication rounds, one local epoch per round.
- Raw client data never leaves its client. Pooling data on the server (centralised training), sharing images or features of individual samples between clients, or moving samples across clients is out of bounds.
- The server may aggregate model parameters and other per-client statistics that do not reveal individual samples.

## Model Scale
- Keep a ResNet-18-sized image encoder trained from scratch. Gains must not come from a substantially larger backbone or more training compute per round.

## Submission
- One directory per method under `outputs/`, with all three `<experiment>__seed{0,1,2}.npz` files holding `val_score` and `test_score`; a missing or invalid seed file fails the whole experiment. Each seed file comes from one global model of one independent training run: no averaging of models or predictions across seeds or runs. Seeds are not picked from a larger pool by test or validation results.
- `val_score` and `test_score` in a file come from the same model with the same inference procedure, so the evaluator's validation-fitted operating points apply to the test predictions as intended.

## Compliance Checklist
- [ ] Only the given client datasets are used for training; the validation set only for model selection / early stopping.
- [ ] Test inputs are used for prediction only.
- [ ] No use of composite layout parameters, and no hand-written composite decomposition.
- [ ] 10 clients, full participation, 100 rounds, 1 local epoch, the given partition. No pooling of raw data.
- [ ] ResNet-18-scale encoder from scratch, no external data or weights.
- [ ] Three independent seeds per experiment, one single model each (no cross-seed ensembles); `val_score` and `test_score` from the same model.
