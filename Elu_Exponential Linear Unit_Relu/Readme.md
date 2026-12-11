# ELU (Exponential Linear Unit)

ELU is an activation function designed to speed up learning in deep neural networks and improve classification accuracy. Introduced by Clevert et al. (2015), it uses a **smooth exponential curve** for negative inputs, pushing mean unit activations closer to zero without needing Batch Normalization.

---

## Table of Contents
- [Why ELU?](#why-elu)
- [Mathematical Formulation](#mathematical-formulation)
- [Implementation Examples](#implementation-examples)
  - [NumPy (From Scratch)](#numpy-from-scratch)
  - [PyTorch](#pytorch)
  - [TensorFlow / Keras](#tensorflow--keras)
- [Leaky ReLU vs. ELU](#leaky-relu-vs-elu)
- [Related Variants](#related-variants)
- [When to Use ELU](#when-to-use-elu)

---

## Why ELU?

Standard ReLU produces only non-negative outputs, which shifts the mean activation of a layer away from zero. This creates a **bias shift** for subsequent layers, slowing down gradient descent.

While Leaky ReLU allows negative values, its linear negative slope does not saturate, making it sensitive to large negative noise. ELU solves both issues by smoothly saturating toward -α for large negative inputs, keeping mean activations near zero while providing noise robustness.

---

## Mathematical Formulation

### Forward Pass
\[f(x) = \begin{cases} x, & \text{if } x > 0 \\ \alpha (e^x - 1), & \text{if } x \le 0 \end{cases}\]

Where α is a positive hyperparameter (typically set to 1.0) that controls the saturation value for negative inputs.

### Backward Pass (Derivative)
\[f'(x) = \begin{cases} 1, & \text{if } x > 0 \\ \alpha e^x = f(x) + \alpha, & \text{if } x \le 0 \end{cases}\]

Notice that the derivative is continuous everywhere when α = 1.0 (at x = 0, both left and right derivatives equal 1).

---

## Implementation Examples

### NumPy (From Scratch)
```python
import numpy as np

def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

def elu_derivative(x, alpha=1.0):
    return np.where(x > 0, 1.0, alpha * np.exp(x))

# Example usage
data = np.array([-3.0, -1.0, 0.0, 2.0, 4.0])
print("Forward:", elu(data))
print("Backward:", elu_derivative(data))
```

### PyTorch
```python
import torch
import torch.nn as nn

# Default alpha in PyTorch is 1.0
activation = nn.ELU(alpha=1.0)

x = torch.tensor([-2.0, -0.5, 0.0, 1.5, 3.0])
output = activation(x)
print(output)
```

### TensorFlow / Keras
```python
import tensorflow as tf

# Default alpha in Keras is 1.0
activation = tf.keras.layers.ELU(alpha=1.0)

x = tf.constant([-2.0, -0.5, 0.0, 1.5, 3.0])
output = activation(x)
print(output.numpy())
```

---

## Leaky ReLU vs. ELU

| Feature | Leaky ReLU | ELU |
| :--- | :--- | :--- |
| **Formula ($x \le 0$)** | $\alpha x$ | $\alpha (e^x - 1)$ |
| **Smoothness at $x = 0$** | Non-differentiable kink | Smooth ($C^1$ continuous at $\alpha=1$) |
| **Negative Saturation** | Unbounded ($-\infty$) | Saturates at $-\alpha$ |
| **Zero-Centered Activations** | Partially | Strongly zero-centered |
| **Computational Cost** | Very Fast (multiplication) | Slower (exponential calculation) |

---

## Related Variants

- **SELU (Scaled Exponential Linear Unit):** Multiplies ELU by a fixed scale factor \(\lambda \approx 1.0507\) with \(\alpha \approx 1.6733\) to induce **self-normalizing** properties in feed-forward networks.
- **CELU (Continuously Differentiable ELU):** Reformulates the negative branch as \(\alpha(e^{x/\alpha} - 1)\) so that the derivative remains continuous at \(x = 0\) for *any* value of \(\alpha\).

---

## When to Use ELU

- **Networks Without Batch Normalization:** Ideal when training deep architectures where BatchNorm is impractical (such as small batch sizes or certain recurrent architectures).
- **Noisy Input Data:** Saturation in the negative region prevents extreme negative outliers from destabilizing activations.
- **When Convergence Speed Outweighs Compute Cost:** Worth the extra exponential calculation cost when faster epoch-to-epoch convergence is prioritized over raw per-step throughput.

