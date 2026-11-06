# Neural Collapse-Inspired Multi-Label Federated Learning under Label-Distribution Skew

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.12544"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.12544-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.12544](https://arxiv.org/abs/2509.12544) |
|:---|:---|
| **Domain** | Federated computer vision / multi-label classification |
| **TL;DR** | The paper improves label-skewed multi-label federated learning by extracting class-specific features and aligning them to a fixed neural-collapse geometry. |

## Summary

The paper studies federated image classification where each sample can have multiple labels and each client sees a skewed class subset. FedNCA-ML uses a spatial encoder, class-query cross-attention, fixed simplex ETF class prototypes, and two prototype regularizers inside a FedAvg training loop. The reported results show stronger macro AUC and F1 than standard FL baselines on CIFAR-10, DermaMNIST, PASCAL VOC, and ChestX-ray14 settings.

## Problem

How can a single federated model learn accurate multi-label image classifiers when each client observes only a skewed subset of classes and different local label co-occurrence patterns?

## The paper's method

FedNCA-ML is a federated multi-label learning framework that organizes class-specific features with neural-collapse-inspired geometry under label-distribution skew.

## Key results of the paper

- On multi-label CIFAR-10 with beta 0.5 and gamma 0.5, FedNCA-ML reports 87.55 macro-AUC and 48.17 macro-F1 versus FedAvg's 82.29 and 39.47.
- The CIFAR ablation reports gains from adding class-specific feature extraction, fixed ETF classification, and the dual regularizers.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +206.1 |
| `gpt-5.5-xhigh` | +115.4 |
| `gpt-5.6-terra-xhigh` | +94.6 |
| `gpt-5.6-luna-xhigh` | +31.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2509.12544 --mode innovate --agent claude-code
sw evaluate 2509.12544
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

