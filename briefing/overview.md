# Overview

- **Paper ID:** 2509.12544
- **Title:** Neural Collapse-Inspired Multi-Label Federated Learning under Label-Distribution Skew
- **Domain:** Federated computer vision / multi-label classification
- **TL;DR:** The paper improves label-skewed multi-label federated learning by extracting class-specific features and aligning them to a fixed neural-collapse geometry.

## Short Summary

The paper studies federated image classification where each sample can have multiple labels and each client sees a skewed class subset. FedNCA-ML uses a spatial encoder, class-query cross-attention, fixed simplex ETF class prototypes, and two prototype regularizers inside a FedAvg training loop. The reported results show stronger macro AUC and F1 than standard FL baselines on CIFAR-10, DermaMNIST, PASCAL VOC, and ChestX-ray14 settings.

## Key Results

- On multi-label CIFAR-10 with beta 0.5 and gamma 0.5, FedNCA-ML reports 87.55 macro-AUC and 48.17 macro-F1 versus FedAvg's 82.29 and 39.47.
- The CIFAR ablation reports gains from adding class-specific feature extraction, fixed ETF classification, and the dual regularizers.
