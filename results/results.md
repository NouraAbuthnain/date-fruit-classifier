Measured on the 249 test photos, on `cpu`. The best model is in bold.

| Model | Accuracy | Precision | Recall | Macro F1 | Time per photo (ms) | Size (MB) |
|---|---|---|---|---|---|---|
| **ResNet18 fine-tuned (epochs=5, lr=0.0001)** | 0.964 | 0.971 | 0.964 | 0.966 | 27.51 | 42.6 |
| ResNet18 (frozen) | 0.863 | 0.879 | 0.869 | 0.865 | 32.03 | 42.6 |
| EfficientNet-B0 (frozen) | 0.855 | 0.880 | 0.858 | 0.861 | 30.84 | 15.3 |
| MobileNetV3 (frozen) | 0.779 | 0.846 | 0.774 | 0.790 | 11.71 | 5.8 |
| Custom CNN | 0.369 | 0.288 | 0.372 | 0.300 | 10.61 | 0.4 |

1) Best model: ResNet18 fine-tuned (epochs=5, lr=0.0001), with Macro F1 0.966 and accuracy 0.964.

2) Phone app: ResNet18 fine-tuned (epochs=5, lr=0.0001). It is the smallest model within 0.05 Macro F1 of the best (42.6 MB, 27.5 ms per photo, Macro F1 0.966).

3) Fine-tuned ResNet18 beat the frozen ResNet18 (0.966 vs 0.865 Macro F1).

![Model comparison](results/model_comparison.png)

**Confusion matrix**

The most common confusion is Galaxy predicted as Meneifi (2 of the 28 Galaxy test photos). In total the model made 9 mistakes on 249 test photos.

![Confusion matrix](results/confusion_matrix.png)

**One successful prediction and one failure case**

- Success (original test photo): real variety Shaishe, predicted Shaishe with 100% confidence.
- Failure (original test photo): real variety Sugaey, predicted Sokari with 100% confidence.

![Success and failure](results/success_and_failure.png)