# 🌴 Saudi Date Variety Classifier

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?logo=onnx&logoColor=white)
![Test accuracy](https://img.shields.io/badge/Test%20accuracy-96.4%25-2EA44F)

Identify a Saudi date variety from a single photo, using transfer learning.

**Author:** Noura Abuthnain · Final project, *Computer Vision for Developers*, SDAIA Academy

> **Key result:** a fine-tuned ResNet18 classifies 9 varieties with **96.4% accuracy** and a **macro F1 of 0.966** on 249 test photos.

**Contents:** [Overview](#project-overview) · [Problem](#problem-description) · [Dataset & Model](#dataset--model-used) · [Workflow](#workflow--architecture) · [Results](#results--evaluation) · [Technologies](#technologies-used) · [Run it](#how-to-run-the-project) · [Future work](#future-improvements) · [SDAIA Academy](#sdaia-academy)

## Project Overview

The project trains and compares five image classifiers, from a small CNN built from scratch to a fine-tuned ResNet18. The best one is exported to ONNX and used in two applications: a web app and a live camera demo.

## Problem Description

Many date varieties look alike in colour, size and wrinkles, so sorting them by eye takes time and experience.

| | |
|---|---|
| **Purpose** | Help shops, packing lines and shoppers identify a variety |
| **Task** | Image classification, 9 classes |
| **Input** | One photo of a date |
| **Output** | The variety name and a confidence percentage |

## Dataset & Model Used

**Dataset:** [Date Fruit Image Dataset in Controlled Environment](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment) on Kaggle, with 1,658 photos of 9 varieties on a white background ([Alhamdan & Howe, 2021](https://openaccess.city.ac.uk/25158/1/alhamdanHoweDates.pdf)).

<p align="center"><img src="results/samples.png" width="560" alt="One sample photo of each of the 9 date varieties"></p>

| Ajwa | Galaxy | Medjool | Meneifi | Nabtat Ali | Rutab | Shaishe | Sokari | Sugaey |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 175 | 190 | 135 | 232 | 177 | 146 | 171 | 264 | 168 |

**Data preparation**

- **Split:** 1,160 training, 249 validation and 249 test photos, with the same variety proportions in each.
- **Preprocessing:** resize to 256 × 256, crop to 224 × 224, ImageNet normalization.
- **Augmentation (training only):** random crop, horizontal flip, rotation up to 15°, brightness.
- **Class imbalance:** weighted loss for the fine-tuned model.

**Models**

| Model | Training strategy |
|---|---|
| Custom CNN | 3 convolution blocks, trained from scratch (baseline) |
| ResNet18, MobileNetV3-Small, EfficientNet-B0 | Pretrained on ImageNet, only the last layer trained |
| **ResNet18 (fine-tuned)** | Pretrained on ImageNet, `layer4` and the last layer trained |

Each model was trained for 5 epochs with Adam. The learning rate was 0.0001 for fine-tuning and 0.001 for the others.

## Workflow / Architecture

```mermaid
flowchart LR
    A[Date photos] --> B[Split 70 / 15 / 15]
    B --> C[Resize, normalize, augment]
    C --> D[Train 5 models]
    D --> E[Evaluate on test set]
    E --> F[Best model: fine-tuned ResNet18]
    F --> G[Export to ONNX]
    G --> H[Web app]
    G --> I[Live camera]
```

## Results & Evaluation

<!-- RESULTS:START -->
### Model comparison

<p align="center"><img src="results/accuracy_by_model.png" width="720" alt="Test accuracy: fine-tuned ResNet18 96.4%, frozen ResNet18 86.3%, EfficientNet-B0 85.5%, MobileNetV3-Small 77.9%, custom CNN 36.9%"></p>

| Model | Accuracy | Precision | Recall | Macro F1 | Time per photo (CPU) | Size |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **ResNet18 (fine-tuned)** | **0.964** | **0.971** | **0.964** | **0.966** | 27.5 ms | 42.6 MB |
| ResNet18 (frozen) | 0.863 | 0.879 | 0.869 | 0.865 | 32.0 ms | 42.6 MB |
| EfficientNet-B0 (frozen) | 0.855 | 0.880 | 0.858 | 0.861 | 30.8 ms | 15.3 MB |
| MobileNetV3-Small (frozen) | 0.779 | 0.846 | 0.774 | 0.790 | 11.7 ms | 5.8 MB |
| Custom CNN | 0.369 | 0.288 | 0.372 | 0.300 | 10.6 ms | 0.4 MB |

- **Fine-tuning made the biggest difference** between the pretrained versions: ResNet18 went from 86.3% to 96.4%.
- **Training from scratch was not enough** in 5 epochs on 1,160 photos: the custom CNN reached 36.9%.
- **MobileNetV3-Small is the lightest pretrained option**, about 7 times smaller than ResNet18, but its macro F1 is 0.176 lower than the best model.

### Training curves of the best model

<p align="center"><img src="results/training_ResNet18_fine_tuned__epochs_5__lr_0_0001_.png" width="760" alt="Loss and accuracy per epoch for the fine-tuned ResNet18"></p>

Training accuracy (98.5%) and validation accuracy (97.6%) end close together, so there is no clear sign of overfitting.

### Confusion matrix

<p align="center"><img src="results/confusion_matrix.png" width="620" alt="Confusion matrix of the fine-tuned ResNet18 on the test set"></p>

- The model classified **240 of 249** photos correctly.
- Every Ajwa, Meneifi, Rutab and Shaishe test photo was recognised.
- In 6 of the 9 mistakes, the wrong answer was Meneifi. The most common confusion was Galaxy predicted as Meneifi (2 photos).

### Success and failure

<p align="center"><img src="results/success_and_failure.png" width="720" alt="A correct Shaishe prediction and a Sugaey photo predicted as Sokari"></p>

The failure case, a Sugaey predicted as Sokari, was wrong with 100% confidence. High confidence does not guarantee a correct answer.
<!-- RESULTS:END -->

### Limitations

All dataset photos share one background and lighting setup. On 5 photos from outside the dataset, the confidence dropped to between 43% and 80%, so real-world photos are likely to be harder.

## Technologies Used

| Area | Tools |
|---|---|
| Deep learning | PyTorch, torchvision |
| Data and evaluation | pandas, NumPy, scikit-learn, Matplotlib, Seaborn |
| Deployment | ONNX, ONNX Runtime, Gradio, OpenCV |
| Environment | Python 3.11, Jupyter, VS Code |

## How to Run the Project

**1. Clone and install**

```powershell
git clone https://github.com/NouraAbuthnain/date-fruit-classifier.git
cd date-fruit-classifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Mac or Linux, activate with `source .venv/bin/activate`.

**2. Try the trained model** (no training needed)

```powershell
python app.py
```

Open the link it prints and upload a photo. For the live camera, run `python camera.py` and press **Q** to stop.

**3. Train it again** (optional)

Open `Date_Fruit_Final_Project.ipynb`, select the `.venv` kernel and run all cells. The dataset (about 3 GB) downloads automatically. The notebook also runs on Google Colab.

**Project structure**

```
date-fruit-classifier/
├── Date_Fruit_Final_Project.ipynb   # data, training, evaluation, export
├── app.py                           # web app (ONNX)
├── camera.py                        # live camera demo (ONNX)
├── date_classifier.onnx             # exported model
├── labels.json                      # variety names and photo settings
├── results/                         # figures and metrics
└── requirements.txt
```

## Future Improvements

- Add phone photos with different backgrounds, lighting and distances.
- Collect more photos of Galaxy, Meneifi and Sugaey, where most mistakes happen.
- Fine-tune more layers, with a learning rate scheduler and early stopping.
- Reject photos that are not one of the 9 varieties.
- Quantize the ONNX model for phones.
- Detect several dates in one photo with YOLO, then classify each one.

## SDAIA Academy

This project was completed as part of the *Computer Vision for Developers* course. Thank you to **SDAIA Academy** for the training and support.

🔗 [SDAIA Academy GitHub Repository](https://github.com/SDAIAAcademy)
