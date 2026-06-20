# Paper's Method

## Key Contribution

FedNCA-ML is a federated multi-label learning framework that organizes class-specific features with neural-collapse-inspired geometry under label-distribution skew.

## Approach

Each client trains a spatial image encoder and a label-aware disentanglement module. Fixed simplex ETF vectors act both as class queries for cross-attention over image tokens and as fixed classifier prototypes. The local objective combines binary cross entropy, a negative-feature rejection term that suppresses spurious alignment with non-self prototypes, and a positive prototype contrastive term that pulls positive class features toward their prototypes. The server performs full-participation FedAvg over client model weights each communication round.

## Main Claims

The primary claim is improved class-wise AUC/F1 under multi-label label-skewed federated learning. Secondary claims are that class-specific disentanglement, fixed ETF alignment, and the two regularizers each contribute to more balanced and separable representations.
