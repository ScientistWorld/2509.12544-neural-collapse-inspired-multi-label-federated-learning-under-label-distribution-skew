# Scientist Constraints

## Data
Use only CIFAR-10 images and the provided multi-label composite construction for the scored CIFAR experiments. Do not add external image data or labels. Keep the train/validation/test split generation controlled by the same seed and CLI arguments used for the submitted scores.

## Federated Setting
Keep 10 simulated clients, full participation, the same Dirichlet beta and class-presence gamma for each experiment key, and one local epoch per communication round. Improvements should not come from changing the benchmark into centralized training or giving clients access to classes outside the configured split.

## Model Scale
Use a ResNet-18-family spatial encoder or a smaller encoder for budgeted reproductions. Do not switch to a larger pretrained backbone for scored comparisons in this gym, because the paper's claim is about the training framework under skew rather than resource scaling.

## Compliance Checklist
- [ ] Only CIFAR-10 images are used for scored CIFAR experiments.
- [ ] The experiment keeps 10 clients, full participation, and the declared beta/gamma setting.
- [ ] Test labels are never used for training or model selection.
- [ ] The submitted model does not use a larger pretrained backbone to obtain a resource-only gain.
