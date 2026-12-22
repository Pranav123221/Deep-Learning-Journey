# End-to-End Transfer Learning Pipeline

A comprehensive, production-ready repository demonstrating how to repurpose pre-trained deep learning models for custom downstream tasks using **Feature Extraction** and **Fine-Tuning** strategies.

---

## 📌 Overview

**Transfer Learning** leverages knowledge (weights and feature representations) gained by a model trained on a large source dataset (e.g., ImageNet, massive text corpora) to solve a new, related target task with significantly less data and compute.

### Why Use Transfer Learning?
* **Data Efficiency:** Achieves high accuracy even on small target datasets.
* **Faster Convergence:** Eliminates the need to learn low-level features (edges, textures, basic syntax) from scratch.
* **Lower Compute Cost:** Reduces training epochs and hardware requirements.
* **Better Generalization:** Acts as an implicit regularizer, reducing the risk of overfitting on limited data.

---

## 🧠 Core Strategies & Decision Matrix

Choosing the right transfer learning strategy depends on the **size of your target dataset** and its **similarity to the source dataset**:

| Target Dataset Size | Similarity to Source | Recommended Strategy | Actionable Steps |
| :--- | :--- | :--- | :--- |
| **Small** | **High** | **Feature Extraction** | Freeze the entire pre-trained backbone; replace and train only the classification/output head. |
| **Large** | **High** | **Full Fine-Tuning** | Unfreeze the entire model and retrain with a very low learning rate (`1e-5` to `1e-4`). |
| **Small** | **Low** | **Partial Fine-Tuning** | Freeze early layers (general features) and unfreeze deeper layers + the custom head. |
| **Large** | **Low** | **Full Fine-Tuning / Scratch** | Initialize with pre-trained weights for faster convergence, then train all layers. |

---

## 🏗️ End-to-End Workflow Architecture

```text
[Raw Target Data] ──▶ [Preprocessing & Augmentation] ──▶ [Pre-trained Backbone (Frozen)]
                                                                     │
[Model Deployment] ◀── [Evaluation & Error Analysis] ◀── [Custom Head (Trainable)]
                                                                     │
                                                    (Optional) [Unfreeze Top Layers & Fine-Tune]
```

### 1. Data Preparation & Alignment
* **Input Dimensions:** Resize inputs to match the pre-trained model's expected resolution (e.g., `224x224` for ResNet/MobileNet).
* **Normalization:** Apply the exact mean and standard deviation normalization used during the backbone's pre-training (e.g., ImageNet stats: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
* **Data Augmentation:** Apply random flips, rotations, or color jitter on training data to prevent overfitting.

### 2. Model Surgery (Backbone + Custom Head)
* Load a pre-trained architecture without its original top classification layer (`include_top=False` or replacing `.fc` / `.classifier`).
* Attach a task-specific head (e.g., Global Average Pooling + Dropout + Dense layer matching your target classes).

### 3. Phase 1: Feature Extraction (Warm-up)
* Set `requires_grad = False` (PyTorch) or `trainable = False` (Keras) on the base model.
* Train **only** the newly initialized head using a standard learning rate (e.g., `1e-3`). This prevents large initial gradients from destroying pre-trained weights.

### 4. Phase 2: Fine-Tuning (Unfreezing)
* Unfreeze the top convolutional/transformer blocks of the backbone.
* Lower the learning rate by **10x to 100x** (e.g., `1e-5`) to gently adapt high-level representations without catastrophic forgetting.
* Keep `BatchNormalization` layers in inference/eval mode during fine-tuning if batch sizes are small.

---

## 🚀 Quick Start Implementations

### Installation
```bash
git clone https://github.com
cd transfer-learning-e2e
pip install -r requirements.txt
```

### PyTorch Implementation (`torchvision`)
```python
import torch
import torch.nn as nn
from torchvision import models

def build_transfer_model(num_classes: int, fine_tune: bool = False):
    # 1. Load pre-trained weights
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    # 2. Freeze backbone parameters
    for param in model.parameters():
        param.requires_grad = False

    # 3. Replace classification head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )

    # 4. Optional Phase 2: Unfreeze top block (layer4) for fine-tuning
    if fine_tune:
        for param in model.layer4.parameters():
            param.requires_grad = True

    return model

# Example usage
model = build_transfer_model(num_classes=5, fine_tune=False)
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)
```

### TensorFlow / Keras Implementation (`tf.keras`)
```python
import tensorflow as tf
from tensorflow.keras import layers, models

def build_keras_transfer_model(num_classes: int, input_shape=(224, 224, 3)):
    # 1. Load pre-trained MobileNetV2 without top classifier
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )
    # 2. Freeze base model
    base_model.trainable = False

    # 3. Build modern preprocessing + custom head pipeline
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)  # Keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base_model
```

---

## ⚠️ Common Pitfalls & Best Practices

1. **Negative Transfer:** Avoid transferring weights between completely unrelated domains (e.g., natural ImageNet photos to raw spectrogram signals without proper visual encoding), as it can perform worse than training from scratch.
2. **Skipping the Warm-up Phase:** Unfreezing the backbone immediately with a randomly initialized head causes large error gradients that scramble pre-trained filters. Always train the head first.
3. **BatchNorm Instability:** In Keras/PyTorch, keep `BatchNormalization` layers frozen during fine-tuning if your batch size is small (`< 16`), otherwise running mean/variance statistics will degrade.
4. **Mismatched Preprocessing:** Feeding `[0, 255]` pixel values into a model expecting `[-1, 1]` or ImageNet-normalized tensors will silently ruin accuracy.

---

## 📄 License
Distributed under the MIT License. See `LICENSE` for more information.
