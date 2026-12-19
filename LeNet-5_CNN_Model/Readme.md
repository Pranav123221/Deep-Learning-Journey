# LeNet-5: Pioneering Convolutional Neural Network Architecture

**LeNet-5** is one of the earliest and most influential Convolutional Neural Networks (CNNs), introduced by Yann LeCun et al. in 1998 in the paper *"Gradient-Based Learning Applied to Document Recognition"*. Originally designed for handwritten digit recognition (MNIST), LeNet-5 established the foundational blueprint for modern deep learning computer vision architectures: stacking convolutional layers, subsampling (pooling) layers, and fully connected layers.

---

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Layer-by-Layer Breakdown](#layer-by-layer-breakdown)
3. [Key Architectural Concepts](#key-architectural-concepts)
4. [PyTorch Implementation](#pytorch-implementation)
5. [TensorFlow / Keras Implementation](#tensorflow--keras-implementation)
6. [Historical vs. Modern Variations](#historical-vs-modern-variations)
7. [References](#references)

---

## Architecture Overview

LeNet-5 consists of **7 trainable layers** (excluding the input layer): **3 convolutional layers**, **2 subsampling (average pooling) layers**, and **2 fully connected layers** (including the output layer).

```text
Input (32x32x1) 
  │
  ▼  [C1: 6 filters, 5x5, stride 1]
Feature Maps (28x28x6)
  │
  ▼  [S2: AvgPool, 2x2, stride 2]
Feature Maps (14x14x6)
  │
  ▼  [C3: 16 filters, 5x5, stride 1]
Feature Maps (10x10x16)
  │
  ▼  [S4: AvgPool, 2x2, stride 2]
Feature Maps (5x5x16)
  │
  ▼  [C5: 120 filters, 5x5, stride 1]
Feature Maps (1x1x120) ──► Flatten (120)
  │
  ▼  [F6: Fully Connected]
Dense Layer (84)
  │
  ▼  [Output: Fully Connected / RBF]
Class Scores (10)
```

---

## Layer-by-Layer Breakdown

The original LeNet-5 expects a **32 × 32 grayscale image** (MNIST images of size 28 × 28 are zero-padded to 32 × 32 so that the features of the strokes appear at the center of the receptive fields of the highest-level feature detectors).

| Layer | Type | Input Shape | Kernel / Pool Size | Stride | Padding | Output Shape | Activation | Trainable Params |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Input** | Image | 32 × 32 × 1 | — | — | — | 32 × 32 × 1 | — | 0 |
| **C1** | Conv2D | 32 × 32 × 1 | 5 × 5 (6 filters) | 1 | 0 | 28 × 28 × 6 | Tanh | 156 |
| **S2** | AvgPool2D | 28 × 28 × 6 | 2 × 2 | 2 | 0 | 14 × 14 × 6 | Tanh* | \(12^*\) |
| **C3** | Conv2D | 14 × 14 × 6 | 5 × 5 (16 filters) | 1 | 0 | 10 × 10 × 16 | Tanh | \(1,516^*\) |
| **S4** | AvgPool2D | 10 × 10 × 16 | 2 × 2 | 2 | 0 | 5 × 5 × 16 | Tanh* | \(32^*\) |
| **C5** | Conv2D | 5 × 5 × 16 | 5 × 5 (120 filters) | 1 | 0 | 1 × 1 × 120 | Tanh | 48,120 |
| **F6** | Linear (FC) | 120 | — | — | — | 84 | Tanh | 10,164 |
| **Output** | Linear / RBF | 84 | — | — | — | 10 | RBF / Softmax | 850 |

*\*Note on Original Paper Specifics:*
* **Subsampling (S2, S4):** In the 1998 paper, subsampling layers summed the 2 × 2 neighborhood, multiplied by a trainable coefficient, added a trainable bias, and passed the result through a sigmoid/tanh function (giving 6 × 2 = 12 parameters in S2 and 16 × 2 = 32 parameters in S4). Modern implementations replace this with parameter-free `AvgPool2d` or `MaxPool2d`.
* **Asymmetric Connections in C3:** Originally, C3 did not connect every feature map in S2 to every filter in C3 to reduce computation and force symmetry breaking (yielding 1,516 parameters instead of 6 × 16 × 25 + 16 = 2,416). Modern implementations use standard dense channel connections.
* **Total Parameters:** ≈ 60,850 parameters (or ≈ 61,706 with dense C3 connections and parameter-free pooling).

---

## Key Architectural Concepts

1. **Local Receptive Fields:** Instead of connecting every pixel to every hidden neuron (which explodes parameter counts), convolutional layers extract local spatial features (edges, corners, endpoints) using small 5 × 5 kernels.
2. **Weight Sharing:** A single 5 × 5 filter slides across the entire spatial grid, sharing weights across all locations. This reduces memory footprint and provides **translation equivariance**.
3. **Spatial Subsampling (Pooling):** Alternating convolutions with 2 × 2 pooling halves the spatial resolution (28 → 14 → 5), building invariance to small shifts and distortions while expanding the effective receptive field of deeper layers.
4. **Scaled Hyperbolic Tangent (\(\tanh\)):** LeNet-5 used a scaled activation function \(f(a) = A \tanh(Sa)\) where A = 1.7159 and \(S = \frac{2}{3}\) to keep variance close to 1 and speed up gradient-based convergence.

---

## PyTorch Implementation

Below is a clean, self-contained PyTorch implementation of LeNet-5 (supporting both classic `Tanh` + `AvgPool2d` and modern `ReLU` + `MaxPool2d` variants):

```python
import torch
import torch.nn as nn


class LeNet5(nn.Module):
    def __init__(self, num_classes: int = 10, modern: bool = False):
        super().__init__()
        act_layer = nn.ReLU if modern else nn.Tanh
        pool_layer = nn.MaxPool2d if modern else nn.AvgPool2d

        self.feature_extractor = nn.Sequential(
            # C1: (B, 1, 32, 32) -> (B, 6, 28, 28)
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1),
            act_layer(),
            # S2: (B, 6, 28, 28) -> (B, 6, 14, 14)
            pool_layer(kernel_size=2, stride=2),

            # C3: (B, 6, 14, 14) -> (B, 16, 10, 10)
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1),
            act_layer(),
            # S4: (B, 16, 10, 10) -> (B, 16, 5, 5)
            pool_layer(kernel_size=2, stride=2),

            # C5: (B, 16, 5, 5) -> (B, 120, 1, 1)
            nn.Conv2d(in_channels=16, out_channels=120, kernel_size=5, stride=1),
            act_layer(),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            # F6: (B, 120) -> (B, 84)
            nn.Linear(in_features=120, out_features=84),
            act_layer(),
            # Output: (B, 84) -> (B, num_classes)
            nn.Linear(in_features=84, out_features=num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        logits = self.classifier(x)
        return logits


if __name__ == "__main__":
    model = LeNet5(num_classes=10, modern=False)
    dummy_input = torch.randn(1, 1, 32, 32)
    output = model(dummy_input)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Output shape: {output.shape}")         # torch.Size([1, 10])
    print(f"Trainable parameters: {total_params:,}") # 61,706
```

---

## TensorFlow / Keras Implementation

```python
import tensorflow as tf
from tensorflow.keras import layers, models


def build_lenet5(input_shape=(32, 32, 1), num_classes=10, modern=False):
    activation = "relu" if modern else "tanh"
    PoolLayer = layers.MaxPooling2D if modern else layers.AveragePooling2D

    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            # C1
            layers.Conv2D(6, kernel_size=(5, 5), strides=1, activation=activation, name="C1"),
            # S2
            PoolLayer(pool_size=(2, 2), strides=2, name="S2"),
            # C3
            layers.Conv2D(16, kernel_size=(5, 5), strides=1, activation=activation, name="C3"),
            # S4
            PoolLayer(pool_size=(2, 2), strides=2, name="S4"),
            # C5
            layers.Conv2D(120, kernel_size=(5, 5), strides=1, activation=activation, name="C5"),
            layers.Flatten(),
            # F6
            layers.Dense(84, activation=activation, name="F6"),
            # Output
            layers.Dense(num_classes, activation="softmax", name="Output"),
        ],
        name="LeNet5",
    )
    return model


if __name__ == "__main__":
    lenet = build_lenet5()
    lenet.summary()
```

---

## Historical vs. Modern Variations

When applying LeNet-5 today, several components are typically updated to improve training speed and accuracy:

| Component | Original LeNet-5 (1998) | Modernized LeNet-5 |
| :--- | :--- | :--- |
| **Activation Function** | Scaled `Tanh` | `ReLU` (avoids vanishing gradients, faster compute) |
| **Pooling Layer** | Learnable `Average Pooling` | `Max Pooling` (captures strongest spatial activations) |
| **C3 Connectivity** | Sparse / partial channel connections | Dense (all-to-all) channel connections |
| **Output Layer** | Euclidean Radial Basis Function (RBF) | `Linear` + `Softmax` with Cross-Entropy Loss |
| **Input Resolution** | $32 \times 32 \times 1$ (padded MNIST) | $28 \times 28 \times 1$ (using `padding=2` in C1) or $32 \times 32 \times 3$ (RGB) |

---

## References

* LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-Based Learning Applied to Document Recognition*. Proceedings of the IEEE, 86(11), 2278–2324.
