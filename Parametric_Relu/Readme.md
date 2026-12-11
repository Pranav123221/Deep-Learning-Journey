# PReLU (Parametric Rectified Linear Unit)

PReLU is an activation function that generalizes Leaky ReLU by treating the negative slope (α) as a **learnable parameter** rather than a fixed constant. Introduced by He et al. (2015), it allows the network to adaptively learn the optimal negative slope during training via backpropagation.

---

## Table of Contents
- [Why PReLU?](#why-prelu)
- [Mathematical Formulation](#mathematical-formulation)
- [Parameter Sharing Modes](#parameter-sharing-modes)
- [Implementation Examples](#implementation-examples)
  - [NumPy (From Scratch)](#numpy-from-scratch)
  - [PyTorch](#pytorch)
  - [TensorFlow / Keras](#tensorflow--keras)
- [Leaky ReLU vs. PReLU](#leaky-relu-vs-prelu)
- [Training Best Practices](#training-best-practices)

---

## Why PReLU?

While Leaky ReLU prevents dying neurons using a hardcoded negative slope (such as 0.01), a single fixed slope may not be optimal for every layer or feature map in a deep network. 

PReLU solves this by letting gradient descent update α alongside weights and biases. Depending on the data, the network can learn to behave like standard ReLU (α → 0), a linear unit (α → 1), or anything in between.

---

## Mathematical Formulation

### Forward Pass
\[f(y_i) = \begin{cases} y_i, & \text{if } y_i > 0 \\ a_i y_i, & \text{if } y_i \le 0 \end{cases}\]

Alternatively written as:
\[f(y_i) = \max(0, y_i) + a_i \min(0, y_i)\]

Where \(y_i\) is the input on the i-th channel and \(a_i\) is the learnable slope parameter (commonly initialized to 0.25).

### Backward Pass (Gradients)

**Gradient with respect to input (\(y_i\)):**
\[\frac{\partial f(y_i)}{\partial y_i} = \begin{cases} 1, & \text{if } y_i > 0 \\ a_i, & \text{if } y_i \le 0 \end{cases}\]

**Gradient with respect to learnable slope (\(a_i\)):**
\[\frac{\partial \mathcal{L}}{\partial a_i} = \sum_{y_i} \frac{\partial \mathcal{L}}{\partial f(y_i)} \frac{\partial f(y_i)}{\partial a_i}\]

Where:
\[\frac{\partial f(y_i)}{\partial a_i} = \begin{cases} 0, & \text{if } y_i > 0 \\ y_i, & \text{if } y_i \le 0 \end{cases}\]

---

## Parameter Sharing Modes

- **Channel-Shared (1 Parameter):** Uses a single scalar α across the entire layer, adding virtually zero computational or memory overhead.
- **Channel-Wise (C Parameters):** Learns a separate \(\alpha_i\) for each feature channel (default in PyTorch), allowing different filters to retain different amounts of negative information.

---

## Implementation Examples

### NumPy (From Scratch)
```python
import numpy as np

class PReLU:
    def __init__(self, alpha_init=0.25):
        self.alpha = np.array(alpha_init, dtype=np.float64)
        self.x = None
        self.d_alpha = None

    def forward(self, x):
        self.x = x
        return np.where(x > 0, x, self.alpha * x)

    def backward(self, grad_output, lr=0.01):
        # Gradient wrt alpha
        self.d_alpha = np.sum(np.where(self.x <= 0, grad_output * self.x, 0.0))
        # Gradient wrt input
        grad_input = np.where(self.x > 0, grad_output, self.alpha * grad_output)
        # Parameter update
        self.alpha -= lr * self.d_alpha
        return grad_input

# Example usage
prelu = PReLU(alpha_init=0.25)
x = np.array([-2.0, -0.5, 0.0, 1.5, 3.0])
out = prelu.forward(x)
grad_in = prelu.backward(np.ones_like(x))
print("Forward:", out)
print("Updated alpha:", prelu.alpha)
```

### PyTorch
```python
import torch
import torch.nn as nn

# num_parameters=1 (channel-shared) or num_parameters=channels (channel-wise)
activation = nn.PReLU(num_parameters=1, init=0.25)

x = torch.tensor([-2.0, -0.5, 0.0, 1.5, 3.0], requires_grad=True)
output = activation(x)
print("Output:", output)
print("Learnable weight:", activation.weight.item())
```

### TensorFlow / Keras
```python
import tensorflow as tf

# shared_axes=[1, 2] shares alpha across spatial dimensions for Conv2D layers
activation = tf.keras.layers.PReLU(
    alpha_initializer=tf.keras.initializers.Constant(0.25)
)

x = tf.constant([[-2.0, -0.5, 0.0, 1.5, 3.0]])
output = activation(x)
print("Output:", output.numpy())
```

---

## Leaky ReLU vs. PReLU

| Feature | Leaky ReLU | PReLU |
| :--- | :--- | :--- |
| **Negative Slope ($\alpha$)** | Fixed hyperparameter (e.g., $0.01$) | Learned via backpropagation |
| **Default Initialization** | $0.01$ (PyTorch) / $0.3$ (Keras) | $0.25$ |
| **Extra Trainable Params** | $0$ | $1$ or $C$ (number of channels) |
| **Overfitting Risk** | Lower | Slightly higher on small datasets |
| **Weight Decay (L2)** | Not applicable | Should be excluded from $\alpha$ |

---

## Training Best Practices

- **Do Not Apply Weight Decay to $\alpha$:** Applying L2 regularization pushes $\alpha$ toward $0$, forcing PReLU to degenerate into standard ReLU.
- **Use He (Kaiming) Initialization:** Pair PReLU with Kaiming Normal/Uniform initialization scaled for the initial slope $a$ to preserve variance across deep layers.
- **Avoid on Very Small Datasets:** Because $\alpha$ is learned from data, PReLU can overfit when training samples are limited; prefer Leaky ReLU or ELU in low-data regimes.
