# Research Direction

## Research Problem
The research problem is multi-label federated image classification under label-distribution skew, where each client sees different class subsets and label co-occurrence patterns.

## Core Contribution
The contribution area is robust multi-label FL under label skew: improving per-class predictive performance and balanced prediction without sharing raw client data.

## Approach Scope
Improvements should stay within federated multi-label representation learning. It is in scope to modify representation learning, client aggregation, imbalance handling, calibration, or training schedules as long as the system remains a federated multi-label classifier addressing label skew.

## Out of Bounds
Switching to centralized training, adding external supervised data, using a much larger pretrained model as the main source of gains, or changing the task into single-label classification is out of scope. These changes avoid the paper's core question rather than improving on it.
