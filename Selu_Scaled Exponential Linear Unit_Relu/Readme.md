# SELU (Scaled Exponential Linear Unit)

SELU is a **self-normalizing activation function** introduced by Klambauer et al. (2017) for Self-Normalizing Neural Networks (SNNs). By scaling the ELU function with specific fixed constants, SELU automatically pushes layer activations toward **zero mean and unit variance** as data propagates through deep networks, eliminating the need for Batch Normalization.

---

## Table of Contents
- [Why SELU?](#why-selu)
- [Mathematical Formulation](#mathematical-formulation)
- [How Self-Normalization Works](#how-self-normalization-works)
- [Implementation Examples](#implementation-examples)
  - [NumPy (From Scratch)](#numpy-from-scratch)
  - [PyTorch](#pytorch)
  - [TensorFlow / Keras](#tensorflow--keras)
- [ELU vs. SELU](#elu-vs-selu)
- [Strict Requirements for Self-Normalization](#strict-requirements-for-self-normalization)

---

## Why SELU?

Deep neural networks commonly suffer from **internal covariate shift**, vanishing gradients, and exploding gradients, which typically require external normalization layers like BatchNorm or LayerNorm.

SELU builds normalization directly into the activation function itself. Because the slope for positive inputs is slightly greater than 1 (λ ≈ 1.0507), SELU can amplify variance when it drops too low while damping variance when it grows too high, keeping activations stable across dozens of layers.

---

## Mathematical Formulation

### Forward Pass
\[f(x) = \lambda \begin{cases} x, & \text{if } x > 0 \\ \alpha (e^x - 1), & \text{if } x \le 0 \end{cases}\]

Where λ and α are **fixed mathematical constants** derived from fixed-point equations (not tunable hyperparameters):
- λ ≈ 1.0507009873554804934193349852946
- α ≈ 1.6732632423543772848170429916717

### Backward Pass (Derivative)
\[f'(x) = \lambda \begin{cases} 1, & \text{if } x > 0 \\ \alpha e^x = \frac{f(x)}{\lambda} + \alpha, & \text{if } x \le 0 \end{cases}\]

---

## How Self-Normalization Works

1. **Zero Mean:** Negative outputs from \(\lambda \alpha (e^x - 1)\) balance positive outputs from λ x, pulling the mean activation toward 0.
2. **Unit Variance:** The scaling factor λ > 1 increases variance when input variance is small, while negative saturation reduces variance when input variance is large.
3. **Banach Fixed-Point Theorem:** Under standardized inputs and LeCun Normal weight initialization, layer statistics converge exponentially fast to a fixed point of (μ = 0, σ² = 1).

---

## Implementation Examples

### NumPy (From Scratch)
```python
import numpy as np

ALPHA = 1.6732632423543772848170429916717
LAMBDA = 1.0507009873554804934193349852946

def selu(x):
    return LAMBDA * np.where(x > 0, x, ALPHA * (np.exp(x) - 1))

def selu_derivative(x):
    return LAMBDA * np.where(x > 0, 1.0, ALPHA * np.exp(x))

# Example usage
data = np.array([-3.0, -1.0, 0.0, 2.0, 4.0])
print("Forward:", selu(data))
print("Backward:", selu_derivative(data))
```

### PyTorch
```python
import torch
import torch.nn as nn

# Constants alpha and lambda are hardcoded in PyTorch
activation = nn.SELU()

# Recommended initialization for SELU
layer = nn.Linear(128, 128)
nn.init.kaiming_normal_(layer.weight, nonlinearity="linear")  # Equivalent to LeCun Normal

x = torch.randn(32, 128)
output = activation(layer(x))
print("Mean:", output.mean().item(), "Std:", output.std().item())
```

### TensorFlow / Keras
```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        128,
        activation="selu",
        kernel_initializer="lecun_normal"
    ),
    tf.keras.layers.AlphaDropout(0.1)
])

x = tf.random.normal((32, 128))
output = model(x)
print("Mean:", tf.reduce_mean(output).numpy(), "Std:", tf.math.reduce_std(output).numpy())
```

---

## ELU vs. SELU

| Feature | ELU | SELU |
| :--- | :--- | :--- |
| **Scale Factor ($\lambda$)** | $1.0$ | $\approx 1.0507$ (Fixed) |
| **Negative Alpha ($\alpha$)** | Tunable (default $1.0$) | $\approx 1.6733$ (Fixed) |
| **Positive Slope ($x > 0$)** | $1.0$ | $\approx 1.0507$ (Can amplify variance) |
| **Self-Normalizing** | Partially (zero-centered only) | Yes (zero mean & unit variance) |
| **Dropout Compatibility** | Standard Dropout | Requires **Alpha Dropout** |

---

## Strict Requirements for Self-Normalization

SELU's mathematical guarantees only hold when all four conditions are met:

1. **Standardized Inputs:** Input features must be normalized to zero mean and unit variance ($\mu = 0, \sigma = 1$).
2. **LeCun Normal Initialization:** Weights must be initialized with variance $1 / \text{fan\_in}$ (`lecun_normal` in Keras, or `kaiming_normal_` with `nonlinearity='linear'` in PyTorch).
3. **Use Alpha Dropout:** Standard dropout breaks the mean and variance; always use `nn.AlphaDropout` (PyTorch) or `tf.keras.layers.AlphaDropout` (Keras), which sets dropped units to the negative saturation limit $-\lambda \alpha \approx -1.7581$.
4. **Sequential Feed-Forward Architecture:** Works best in dense MLPs; skip connections (ResNets) or convolutions can disrupt strict self-normalization.
