# Experiment Overview

## cifar10_beta05_gamma05
This is the main scaled reproduction benchmark. It tests whether a single global model can learn a multi-label CIFAR-10 task when each client has a limited local class set and non-IID sample proportions.

## cifar10_beta01_gamma05
This benchmark keeps the same data construction and client class-presence limit, but uses a lower Dirichlet concentration to create stronger per-client label imbalance. It tests whether class-wise performance remains robust when local class proportions become more skewed.

## cifar10_ablation_beta05_gamma05
This benchmark uses the beta=0.5, gamma=0.5 CIFAR setting to compare a standard baseline, an intermediate variant with selected components removed, and the full submitted method. It tests whether the additional components improve balanced multi-label recognition rather than only adding model complexity.
