# Problem Definition

## Research Question

How can a single federated model learn an accurate multi-label image classifier when each client observes only a skewed subset of classes, with client-specific class proportions and label co-occurrence patterns, and no raw data may leave a client?

## Why It Matters

Medical and institutional image collections often cannot be pooled, and each site sees different diseases, objects or combinations of them. Images frequently carry several labels at once. A good solution recognises every class well, including classes that are rare or absent at most sites, without sharing client data.

## The Benchmark

Multi-label CIFAR-10, built from CIFAR-10 images:

- **Samples.** Each sample is a 64x64 image on a black canvas. It contains either one CIFAR-10 image (single label, at a random size and position) or two images of different classes placed near opposite corners of a random diagonal, partly overlapping (two labels). The label is the multi-hot vector over the 10 classes.
- **Training data.** 40,000 composites: 3,100 single-label images per class plus 200 two-label composites per class pair.
- **Clients.** The training data is split over 10 clients. Each client holds at most 5 of the 10 classes (class presence ratio gamma = 0.5). Within its classes, a client's share follows a Dirichlet distribution with concentration beta. Two experiments differ only in beta: 0.5 (moderate skew) and 0.1 (strong skew).
- **Server-side validation set.** 2,995 labelled composites, built the same way from CIFAR-10 training images that are not used in the client data.
- **Test set.** 2,995 unlabelled composites, built the same way from CIFAR-10 test images. Their labels are hidden.

All of these are fixed by `data/` (`data/fl_cifar.py`, recipes in `data/recipes/`, test inputs in `data/test_inputs.npz`). They are part of the problem, not settings of a method.

## Success Criteria

Train a shared global model across the 10 non-IID clients that gives each test composite a probability for each of the 10 classes. Success means:

- high class-wise (macro) AUC and F1, which are the primary measures under label skew;
- without losing instance-wise (micro) AUC and F1;
- without abandoning any single class.
