# Research Direction

## Research Problem
Multi-label federated image classification under label-distribution skew. Each client holds a different subset of classes, with client-specific class proportions and label co-occurrence patterns, and one global model must recognise all classes.

## Core Contribution Area
Learning representations and classifiers that stay consistent across heterogeneous clients and separate co-occurring labels. The aim is to improve class-wise recognition (macro AUC/F1), especially for classes that are rare or missing at most clients, without giving up instance-wise performance.

## Approach Scope
In scope:
- client-side representation learning and objectives;
- how class-specific evidence is extracted from multi-label images;
- classifier design;
- server aggregation rules;
- handling of local class imbalance and missing classes;
- training schedules within the fixed round, epoch and batch budget;
- inference procedures of a single global model (the same procedure for validation and test predictions).

Re-scaling or calibrating output probabilities is not a lever: the evaluator fixes per-class operating points and probability scales from each submission's own validation predictions.

## Out of Bounds
- centralised training or any pooling of raw client data;
- extra data, extra CIFAR-10 images or pretrained weights;
- substantially larger models or more local compute, including ensembles of several trained models;
- using the validation set as training data;
- training on or pseudo-labelling the test inputs;
- exploiting the synthetic composite construction (layout parameters, hand-written decomposition into source images).

These avoid the federated multi-label problem instead of improving on it.
