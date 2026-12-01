
# Chest X-Ray Pneumonia Detection Using ViT and LIME

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Vision Transformer](https://img.shields.io/badge/Model-Vision%20Transformer-green)
![XAI](https://img.shields.io/badge/Explainable%20AI-LIME-purple)
![Status](https://img.shields.io/badge/Status-Research%20Project-success)

## Project Overview

This project presents an Explainable Artificial Intelligence (XAI) framework for pneumonia classification using chest X-ray images.

The system compares the performance of ResNet50, a Convolutional Neural Network (CNN), with a Vision Transformer (ViT). It incorporates ViT Attention Rollout and Local Interpretable Model-Agnostic Explanations (LIME) to visualize image regions that influence model predictions.

The primary objective is to improve the transparency and interpretability of deep learning models in medical image classification.

## Objectives

- Classify chest X-ray images as Normal or Pneumonia.
- Compare ResNet50 and Vision Transformer performance.
- Implement transfer learning using pretrained models.
- Generate visual explanations using ViT Attention and LIME.
- Evaluate models using standard classification metrics.
- Investigate prediction uncertainty and model limitations.

## Key Features

- Binary chest X-ray classification
- ResNet50 and Vision Transformer architectures
- Transfer learning
- Automated image preprocessing
- ViT attention visualization
- LIME-based explainability
- Gradient-based and patch occlusion experiments
- Prediction confidence scores
- Accuracy and loss visualization
- Confusion matrix generation
- Comparative performance analysis
- CPU and GPU support

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image preprocessing and CNN models |
| Vision Transformer | Image classification |
| ResNet50 | Baseline classification model |
| LIME | Explainable AI |
| NumPy | Numerical computation |
| Pandas | Data analysis |
| Matplotlib | Result visualization |
| Scikit-learn | Performance evaluation |
| Scikit-image | Image segmentation |
| Pillow | Image processing |

## System Architecture

```mermaid
flowchart TD
    A[Chest X-Ray Dataset] --> B[Image Preprocessing]
    B --> C[Training and Validation]
    C --> D[ResNet50]
    C --> E[Vision Transformer]
    D --> F[Performance Evaluation]
    E --> F
    E --> G[ViT Attention Rollout]
    E --> H[LIME Explanation]
    G --> I[Visual Explanation]
    H --> I
    F --> J[Model Comparison]
    I --> K[Prediction and Confidence]
```

## Dataset

The project uses the Chest X-Ray Images (Pneumonia) dataset available on Kaggle.

Dataset Link:

https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The dataset contains two categories:

- NORMAL
- PNEUMONIA

### Dataset Organization

```text
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

Images are resized to 224 × 224 pixels before being processed by the models.

## Model Architecture

### ResNet50

ResNet50 is a deep convolutional neural network that uses residual connections to improve feature extraction and reduce the vanishing gradient problem.

Transfer learning is used to adapt the pretrained model for binary chest X-ray classification.

### Vision Transformer (ViT)

The Vision Transformer divides an input image into smaller patches and processes them using transformer-based self-attention mechanisms.

For an input resolution of 224 × 224 and a patch size of 16 × 16, the model processes 196 image patches.

This architecture enables the model to capture relationships between different image regions.

## Explainable Artificial Intelligence

### ViT Attention Rollout

Attention Rollout combines attention information across transformer layers to visualize regions associated with the model's prediction.

### LIME

Local Interpretable Model-Agnostic Explanations identifies influential image regions by perturbing image segments and observing changes in model predictions.

The generated explanations help investigate the model's decision-making behavior.

### Additional Explainability Experiments

The project also includes gradient-based attribution and patch occlusion experiments for further investigation of model behavior.

## Experimental Results

### Model Performance Comparison

| Metric | ResNet50 | Vision Transformer |
|---|---:|---:|
| Accuracy | 89.98% | 89.66% |
| Weighted Precision | 91.04% | 90.25% |
| Weighted Recall | 89.98% | 89.66% |
| Weighted F1-Score | 89.63% | 89.38% |
| Pneumonia Sensitivity | 99.23% | 97.69% |
| Specificity | 74.57% | 76.28% |

ResNet50 achieved slightly higher classification accuracy and pneumonia sensitivity, while Vision Transformer achieved higher specificity.

### Training Performance

| Parameter | ResNet50 | ViT |
|---|---:|---:|
| Completed Epochs | 20 | 10 |
| Final Training Accuracy | 100% | 97.83% |
| Best Validation Accuracy | 100% | 100% |
| Final Validation Accuracy | 100% | 87.50% |

### Confusion Matrix — ResNet50

| Actual / Predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | 349 | 119 |
| Pneumonia | 6 | 774 |

### Confusion Matrix — Vision Transformer

| Actual / Predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | 357 | 111 |
| Pneumonia | 18 | 762 |

The recorded evaluation contains 1,248 test entries. Dataset duplication and split integrity require further verification before publication.

## Explainability Output

The system generates four visual representations:

1. Original Chest X-Ray
2. ViT Attention Explanation
3. LIME Importance Map
4. LIME Explanation

### Sample Predictions

| Predicted Class | Model Confidence |
|---|---:|
| NORMAL | 89.82% |
| PNEUMONIA | 99.46% |
| PNEUMONIA | 56.58% |

The lower-confidence example demonstrates prediction uncertainty. Its ground-truth class requires confirmation.

Model confidence is not equivalent to clinical diagnostic certainty.

### Experimental Visualizations

Training graphs, confusion matrices and explainability outputs are available in the following directories:

- [Training Graphs](outputs/plots/)
- [Evaluation Results](outputs/results/)
- [XAI Explanations](outputs/explanations/)

## Project Structure

```text
chest_xray_xai/
│
├── dataset/
│   ├── train/
│   ├── test/
│   └── val/
│
├── models/
│
├── outputs/
│   ├── explanations/
│   ├── plots/
│   └── results/
│       ├── model_comparison.csv
│       ├── resnet50_history.json
│       └── vit_history.json
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── gradscam.py
│   ├── lime_explain.py
│   ├── models.py
│   ├── plot_history.py
│   ├── pneumonia_explain.py
│   ├── train.py
│   ├── trainer.py
│   ├── utils.py
│   └── vit_attention.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/RNSOMNATH28/Chest-XRay-ViT-LIME-XAI.git
cd Chest-XRay-ViT-LIME-XAI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the Dataset

Download the dataset from Kaggle and extract the train, test and validation folders into the dataset directory.

Verify the dataset paths in `src/config.py`.

## Execution

### Train the Models

```bash
python src/train.py
```

### Evaluate the Models

```bash
python src/evaluate.py
```

### Generate ViT and LIME Explanations

```bash
python src/explain.py
```

Enter the path of a chest X-ray image when prompted.

Example:

```text
dataset/test/NORMAL/IM-0003-0001.jpeg
```

The program generates the predicted class, confidence scores and visual explanations.

Results are saved inside:

```text
outputs/explanations/
```

### Model Weights

The trained model weights (.pth files), dataset and virtual environment are excluded from the repository to reduce repository size.

Users must train the models or obtain compatible trained checkpoints before running evaluation and inference.

## Research Contributions

- Comparative analysis of CNN and transformer-based architectures.
- Integration of ViT attention visualization with LIME.
- Analysis of classification performance and prediction uncertainty.
- Visualization of influential image regions.
- Investigation of explainability limitations in medical image classification.

## Limitations

- Potential dataset duplication requires investigation.
- Limited validation dataset size.
- Possible overfitting during training.
- Different training durations for ResNet50 and ViT.
- Explanations may highlight regions outside the lungs.
- No independent clinical validation has been performed.

## Future Enhancements

- External dataset validation
- Patient-level dataset splitting
- Improved class balancing
- Lung segmentation
- SHAP-based explainability
- Standardized Grad-CAM comparison
- Confidence calibration
- Web-based prediction interface
- GPU-accelerated inference
- Clinical expert evaluation

## Research Paper

**Explainable Pneumonia Classification from Chest X-Ray Images Using Vision Transformer and LIME: A Comparative Study with ResNet50**

This project is developed as an academic research implementation exploring deep learning and explainable artificial intelligence for medical image analysis.

## Authors

- R. N. Somnath
- Ravivarman Vaidhyar Vaithyalingam
- Dr. Panimalar S.P.

**Department of Artificial Intelligence and Machine Learning**

**Saveetha Engineering College, Chennai, India**

## References

1. He et al., Deep Residual Learning for Image Recognition, CVPR, 2016.
2. Dosovitskiy et al., An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale, ICLR, 2021.
3. Ribeiro et al., Why Should I Trust You? Explaining the Predictions of Any Classifier, KDD, 2016.
4. Abnar and Zuidema, Quantifying Attention Flow in Transformers, ACL, 2020.
5. Selvaraju et al., Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization, ICCV, 2017.
6. Kermany et al., Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning, Cell, 2018.

## Disclaimer

This project is intended exclusively for academic and research purposes. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical diagnosis.

## Acknowledgements

The authors acknowledge Saveetha Engineering College, the open-source deep learning community and the contributors of the publicly available chest X-ray dataset.

---

Developed for academic research in Deep Learning, Computer Vision and Explainable Artificial Intelligence.
