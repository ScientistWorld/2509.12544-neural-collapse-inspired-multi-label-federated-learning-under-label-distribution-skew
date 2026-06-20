# Problem Definition

## Research Question

How can a single federated model learn accurate multi-label image classifiers when each client observes only a skewed subset of classes and different local label co-occurrence patterns?

## Why It Matters

Medical and institutional image datasets often cannot be pooled, and each site may see different diseases, objects, or class combinations. A good solution should improve minority-class recognition without sharing raw client data.

## Success Criteria

A successful system trains a shared global multi-label classifier across non-IID clients and achieves strong class-wise and instance-wise AUC/F1 on a held-out test set, with particular emphasis on macro metrics under label skew.
