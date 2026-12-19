# Convolutional Neural Networks (CNNs): Architecture & Implementation Guide

A **Convolutional Neural Network (CNN)** is a deep learning architecture designed to process grid-structured data such as images, video frames, and spectrograms. Unlike standard Multi-Layer Perceptrons (MLPs) that flatten inputs immediately and lose spatial relationships, CNNs preserve 2D/3D spatial topology and learn hierarchical feature representations—progressing from low-level edges and textures in early layers to high-level object parts in deeper layers.

---

## Table of Contents
- [Why CNNs Over Standard MLPs?](#why-cnns-over-standard-mlps)
- [End-to-End Architecture Pipeline](#end-to-end-architecture-pipeline)
- [Core Building Blocks](#core-building-blocks)
- [Spatial Dimension & Parameter Math](#spatial-dimension--parameter-math)
- [Tensor Shape Walkthrough](#tensor-shape-walkthrough)
- [Evolution of Landmark CNN Architectures](#evolution-of-landmark-cnn-architectures)
- [Implementations](#implementations)
  - [PyTorch Implementation](#pytorch-implementation)
  - [TensorFlow / Keras Implementation](#tensorflow--keras-implementation)
- [Training Best Practices](#training-best-practices)

---

## Why CNNs Over Standard MLPs?

1. **Local Receptive Fields (Sparse Connectivity):** Each neuron connects only to a small local region of the input volume rather than every pixel, focusing on local spatial patterns.
2. **Parameter Sharing:** The same filter (kernel) slides across the entire spatial grid. A feature detector learned in one corner of an image is reused everywhere, drastically reducing trainable weights.
3. **Translation Equivariance & Invariance:** Convolution ensures that shifting an object in the input shifts its activation map identically (equivariance), while pooling layers make representations robust to small spatial translations (invariance).

---

## End-to-End Architecture Pipeline

A standard CNN consists of two main stages: an **upstream feature extractor** (convolutional blocks) and a **downstream classifier/head** (dense or global pooling layers).

```text
[Input Image]       (H x W x C_in)
      │
      ▼
┌───────────────────────────────────────────┐
│  Feature Extractor (Repeated N Blocks)    │
│  ┌─────────────────────────────────────┐  │
│  │ Conv2D (3x3 filters)                │  │
│  │   ▼                                 │  │
│  │ Batch Normalization                 │  │
│  │   ▼                                 │  │
│  │ Activation (ReLU / GELU / SiLU)     │  │
│  │   ▼                                 │  │
│  │ Pooling (MaxPool / Strided Conv)    │  │
│  └─────────────────────────────────────┘  │
└───────────────────────────────────────────┘
      │
      ▼
[Flatten / Global Average Pooling]  (1D Feature Vector)
      │
      ▼
[Fully Connected (Dense) + Dropout]
      │
      ▼
[Output Layer (Softmax / Sigmoid)]  (Class Probabilities)
```

---

## Core Building Blocks

### 1. Convolutional Layer (`Conv2D`)
* **Operation:** Slides a set of learnable 3D filters (`F_h × F_w × C_in`) across the width and height of the input volume, computing element-wise multiplication and summation at each position to produce a 2D feature (activation) map per filter.
* **Key Hyperparameters:**
  * **Filter Size (`F`):** Typically `3×3` (modern standard) or `1×1` (channel-wise projection/bottleneck).
  * **Stride (`S`):** Step size of the filter as it slides across the input. `S = 1` preserves resolution; `S = 2` downsamples by half.
  * **Padding (`P`):** Adds border pixels (usually zeros) around the input.
    * `Valid` (`P = 0`): No padding; spatial dimensions shrink after convolution.
    * `Same`: Pads input so output height and width match the input when `S = 1`.

### 2. Activation Functions
* Introduces non-linearity after convolution so the network can approximate complex decision boundaries.
* **Common Choices:** `ReLU` (`max(0, x)`), `Leaky ReLU`, `ELU`, and `SiLU/Swish`.

### 3. Pooling Layer (`MaxPool2D` / `AvgPool2D`)
* Downsamples spatial dimensions (`H` and `W`) independently for each channel to reduce computation, control overfitting, and build spatial invariance.
* **Properties:** Contains **zero trainable parameters**. `2×2` Max Pooling with `Stride = 2` discards 75% of activations per channel while keeping the strongest local response.

### 4. Normalization & Regularization
* **Batch Normalization (`BatchNorm2d`):** Normalizes feature maps across the mini-batch to stabilize gradients and accelerate convergence (commonly placed between `Conv2D` and `ReLU`).
* **Dropout (`Dropout` / `SpatialDropout2D`):** Randomly zeros out neurons or entire feature channels during training to prevent co-adaptation.

### 5. Classification Head (`Flatten` / `GlobalAvgPool` + `Dense`)
* **Flatten:** Reshapes the final 3D tensor `(H × W × C)` into a 1D vector.
* **Global Average Pooling (GAP):** Averages each `H × W` feature map into a single scalar (`1 × 1 × C`), heavily reducing parameters compared to `Flatten` + large `Dense` layers.
* **Output Layer:** Produces raw logits, passed into `Softmax` (multi-class) or `Sigmoid` (binary/multi-label).

---

## Spatial Dimension & Parameter Math

### Output Spatial Dimensions
For an input of size `W_in × H_in`, filter size `F`, padding `P`, and stride `S`:

```text
W_out = floor((W_in - F + 2P) / S) + 1
H_out = floor((H_in - F + 2P) / S) + 1
```

### Trainable Parameters per Conv2D Layer
Each filter spans all input channels (`C_in`) and includes 1 bias term:

```text
Parameters = ((F_h × F_w × C_in) + 1) × C_out
```
*(Note: If followed immediately by Batch Normalization, the bias term in `Conv2D` is redundant and often set to `bias=False`.)*

---

## Tensor Shape Walkthrough

Example forward pass for a `32 × 32 × 3` RGB image (e.g., CIFAR-10) into 10 output classes:

| Layer | Configuration | Output Shape `(H × W × C)` | Trainable Parameters |
| :--- | :--- | :--- | :--- |
| **Input** | RGB Image | `32 × 32 × 3` | `0` |
| **Conv2D_1 + ReLU** | 32 filters, `3×3`, `S=1`, `P=1` (same) | `32 × 32 × 32` | `(3×3×3 + 1) × 32 = 896` |
| **MaxPool2D_1** | `2×2` window, `S=2` | `16 × 16 × 32` | `0` |
| **Conv2D_2 + ReLU** | 64 filters, `3×3`, `S=1`, `P=1` (same) | `16 × 16 × 64` | `(3×3×32 + 1) × 64 = 18,496` |
| **MaxPool2D_2** | `2×2` window, `S=2` | `8 × 8 × 64` | `0` |
| **Flatten** | Reshape 3D tensor to 1D vector | `4,096` | `0` |
| **Dense_1 + ReLU** | 128 hidden units | `128` | `(4,096 + 1) × 128 = 524,416` |
| **Output (Logits)** | 10 class units | `10` | `(128 + 1) × 10 = 1,290` |

**Total Trainable Parameters:** `545,098` *(Notice how the first `Dense` layer accounts for ~96% of all parameters—which is why modern CNNs replace `Flatten` with `GlobalAveragePooling2D`.)*

---

## Evolution of Landmark CNN Architectures

| Architecture | Year | Depth | Key Architectural Innovation | Parameters |
| :--- | :--- | :--- | :--- | :--- |
| **LeNet-5** | 1998 | 5 | Pioneered `Conv -> Subsample -> FC` pipeline for handwritten digits (MNIST). | ~60K |
| **AlexNet** | 2012 | 8 | Popularized ReLU, Dropout, overlapping MaxPool, and multi-GPU training on ImageNet. | ~60M |
| **VGG-16** | 2014 | 16 | Replaced large filters (`11×11`, `5×5`) with deep stacks of uniform `3×3` convolutions. | ~138M |
| **GoogLeNet (Inception-v1)** | 2014 | 22 | Introduced parallel multi-scale filters (`1×1`, `3×3`, `5×5`) and `1×1` bottlenecks. | ~6.8M |
| **ResNet-50** | 2015 | 50 | Introduced residual skip connections (`F(x) + x`) to solve vanishing gradients in very deep nets. | ~25.6M |
| **DenseNet-121** | 2017 | 121 | Concatenated feature maps from all preceding layers within dense blocks for maximum feature reuse. | ~8.0M |

---

## Implementations

### PyTorch Implementation

```python
import torch
import torch.nn as nn


class ModularCNN(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: (B, 3, 32, 32) -> (B, 32, 16, 16)
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: (B, 32, 16, 16) -> (B, 64, 8, 8)
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: (B, 64, 8, 8) -> (B, 128, 8, 8)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Global Average Pooling reduces (B, 128, 8, 8) -> (B, 128, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)  # Returns raw logits for nn.CrossEntropyLoss()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


if __name__ == "__main__":
    model = ModularCNN(in_channels=3, num_classes=10)
    sample_input = torch.randn(4, 3, 32, 32)  # Batch of 4 RGB images
    logits = model(sample_input)
    print(f"Output logits shape: {logits.shape}")  # torch.Size([4, 10])
```

### TensorFlow / Keras Implementation

```python
import tensorflow as tf
from tensorflow.keras import layers, models


def build_modular_cnn(input_shape=(32, 32, 3), num_classes=10) -> tf.keras.Model:
    inputs = layers.Input(shape=input_shape)

    # Block 1
    x = layers.Conv2D(32, kernel_size=3, padding="same", use_bias=False)(inputs)
