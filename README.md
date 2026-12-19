# ResNet on CIFAR-10 from Scratch

When I first read [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), I wanted to see the degradation problem for myself. What happens if I keep adding layers to a CNN without skip connections?

I built a ResNet and a plain network in PyTorch and trained both on CIFAR-10 at three depths.

## What I tried

| Comparison | Question |
| --- | --- |
| ResNet-44 and PlainNet-44 | How many parameters do the shortcuts add? |
| ResNet-44 and PlainNet-44 | Which one is easier to train? |
| 20 vs. 56 layers | Does going deeper help both networks? |

## What I noticed

The part that stood out to me was the **training error**. PlainNet-56 had a higher training error than PlainNet-20. With skip connections, the 56-layer model finished slightly below the 20-layer model in training error.

![Training and test error for the 20- and 56-layer plain and residual networks](results/layer20_layer56_error_rate.png)

The dashed lines show training error. The solid lines show test error.

[Original experiments](notebooks/ResNet_CIFAR10_from_Scratch.ipynb) · [Results and notes](results/README.md) · [ResNet](src/models/resnet.py) · [PlainNet](src/models/plainnet.py)
