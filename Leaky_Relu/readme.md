# Leaky ReLU (Leaky Rectified Linear Unit)

Leaky ReLU is an activation function used in deep neural networks to solve the **dying ReLU problem**. Unlike standard ReLU, which outputs zero for all negative inputs, Leaky ReLU allows a small, non-zero gradient when a unit is not active.

---

## Table of Contents
- [Why Leaky ReLU?](#why-leaky-relu)
- [Mathematical Formulation](#mathematical-formulation)
- [Implementation Examples](#implementation-examples)
  - [NumPy (From Scratch)](#numpy-from-scratch)
  - [PyTorch](#pytorch)
  - [TensorFlow / Keras](#tensorflow--keras)
- [ReLU vs. Leaky ReLU](#relu-vs-leaky-relu)
- [Related Variants](#related-variants)
- [When to Use Leaky ReLU](#when-to-use-leaky-relu)

---

## Why Leaky ReLU?

Standard ReLU is defined as \(f(x) = \max(0, x)\). When a neuron receives negative inputs (x ≤ 0), it outputs 0 and its derivative becomes 0. During backpropagation, weights connected to this neuron stop updating, causing the neuron to permanently "die".

Leaky ReLU fixes this by introducing a small negative slope (α), ensuring gradients continue to flow even when inputs are negative.

---

## Mathematical Formulation

### Forward Pass
\[f(x) = \begin{cases} x, & \text{if } x > 0 \\ \alpha x, & \text{if } x \le 0 \end{cases}\]

Alternatively written as:
\[f(x) = \max(\alpha x, x)\]

Where α (`negative_slope`) is a small positive constant, typically set to 0.01.

### Backward Pass (Derivative)
\[f'(x) = \begin{cases} 1, & \text{if } x > 0 \\ \alpha, & \text{if } x \le 0 \end{cases}\]

---

## Implementation Examples

### NumPy (From Scratch)
```python
import numpy as np

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1.0, alpha)

# Example usage
data = np.array([-3.0, -1.0, 0.0, 2.0, 4.0])
print("Forward:", leaky_relu(data))
print("Backward:", leaky_relu_derivative(data))
```

### PyTorch
```python
import torch
import torch.nn as nn

# Default negative_slope in PyTorch is 0.01 (1e-2)
activation = nn.LeakyReLU(negative_slope=0.01)

x = torch.tensor([-2.0, -0.5, 0.0, 1.5, 3.0])
output = activation(x)
print(output)
```

### TensorFlow / Keras
```python
import tensorflow as tf

# Note: Keras defaults negative_slope to 0.3 if unspecified
activation = tf.keras.layers.LeakyReLU(negative_slope=0.01)

x = tf.constant([-2.0, -0.5, 0.0, 1.5, 3.0])
output = activation(x)
print(output.numpy())
```

---

## ReLU vs. Leaky ReLU

| Feature | Standard ReLU | Leaky ReLU |
| :--- | :--- | :--- |
| **Formula ($x > 0$)** | $x$ | $x$ |
| **Formula ($x \le 0$)** | $0$ | $\alpha x$ |
| **Gradient ($x \le 0$)** | $0$ | $\alpha$ |
| **Dying Neuron Risk** | High (with high learning rates) | Very Low |
| **Zero-Centered Output** | No | Closer to zero-centered |
| **Extra Hyperparameters** | None | $\alpha$ (`negative_slope`) |

---

## Related Variants

- **PReLU (Parametric ReLU):** Treats $\alpha$ as a learnable parameter updated via backpropagation rather than a fixed constant.
- **RReLU (Randomized Leaky ReLU):** Samples $\alpha$ randomly from a uniform distribution during training and fixes it during testing.
- **ELU (Exponential Linear Unit):** Uses a smooth exponential curve for negative values instead of a straight line.

---

## When to Use Leaky ReLU

- **Generative Adversarial Networks (GANs):** Widely used in both Generator and Discriminator networks to prevent sparse gradients.
- **Deep Networks with High Learning Rates:** Helps stabilize training when aggressive weight updates push neurons into negative regions.
- **Replacing Stalled ReLU Models:** Ideal drop-in replacement if monitoring reveals a high percentage of zero activations in hidden layers.
