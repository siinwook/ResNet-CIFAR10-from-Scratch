# Experimental results

## 1. How many parameters do the shortcuts add?

| ResNet-44 | PlainNet-44 |
| :---: | :---: |
| ![ResNet-44 summary](resnet44_summary.png) | ![PlainNet-44 summary](plainnet44_summary.png) |
| 661,338 parameters | 658,586 parameters |

I used identity shortcuts when the shapes matched. At the two stage transitions I used a 1 × 1 convolution and batch normalization on the shortcut. Together these added 2,752 trainable parameters, about 0.42% of the plain network's parameter count.

## 2. ResNet-44 vs. PlainNet-44

![Training and test error at 44 layers](resnet44_vs_plainnet44_error_rate.png)

The training error dropped faster for ResNet-44. By the last epoch, its test error was about 9 percentage points lower than PlainNet-44's.

## 3. What happens when I go from 20 to 56 layers?

![Training and test error at 20 and 56 layers](layer20_layer56_error_rate.png)

The deeper plain network made more mistakes even on its training data. That was the clearest sign of degradation in my experiment. For ResNet, both depths ended up close, with a small advantage for the deeper model.

At 20 layers the gap in test error between the two architectures was about 2 percentage points. At 56 layers it was about 16 points. These are approximate readings from the curves.

## Notes on the runs

I compared the models on CIFAR-10 with a batch size of 128 over 50 epochs. The plots above are saved from my original experiments. The notebook contains individual runs and comparison cells that use histories from separate runs.

| Setting | Notebook training cell | Training script |
| --- | --- | --- |
| Optimizer | Adam | Adam through epoch 35, then SGD |
| Learning rate | 0.001 | 0.001 through epoch 20, then 0.0001 |
| Weight decay | 0.0001 | 0.001 |
| Preprocessing after augmentation | Scale to [0, 1] | Scale to [0, 1] and normalize by channel |

My original comparison notes list the staged schedule. I did not save a separate configuration with every curve, so I cannot verify the settings for each plot from the notebook alone.
