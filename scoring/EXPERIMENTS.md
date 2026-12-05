# Experiment Overview

Both experiments use the same multi-label CIFAR-10 benchmark: 64x64 composites with one or two labels, 40,000 training samples over 10 clients that each hold at most 5 classes, a labelled validation set, and a hidden test set of 2,995 composites. Each is scored on the hidden test set with class-wise and instance-wise AUC/F1 and the worst-class AUC, averaged over three independent training seeds (all three are required).

Operating points are fixed by the evaluator. The F1 thresholds and the probability scale used for pooled (micro) AUC are fitted per class on each submission's own validation predictions. The scores therefore reward how well a model separates the classes on unseen images, not where its raw probabilities sit. Each experiment also includes a reduced variant of the reference system as a reference comparison, so it shows whether that system's extra components pay off under this measurement.

## cifar10_beta05_gamma05 (weight 0.5)
Moderate label skew: client class proportions follow a Dirichlet with concentration 0.5. This experiment tests whether one global model can recognise all 10 classes, and separate co-occurring ones, when every client sees only half the classes in uneven proportions.

## cifar10_beta01_gamma05 (weight 0.5)
Strong label skew: the same benchmark and class-presence limit, but a Dirichlet concentration of 0.1, so most of each class sits on one or two clients. This experiment tests whether class-wise performance holds up when local class proportions are far from the global ones.
