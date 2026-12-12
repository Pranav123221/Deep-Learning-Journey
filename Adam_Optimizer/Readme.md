# Adaptive Moment Estimation (Adam)

![Python](https://shields.io)
![NumPy](https://shields.io)
![PyTorch](https://shields.io)
![TensorFlow](https://shields.io)

**Adam (Adaptive Moment Estimation)** is the most widely used first-order optimization algorithm in modern deep learning, introduced by Diederik P. Kingma and Jimmy Ba (2014). It combines the directional smoothing of **SGD with Momentum** and the per-parameter step-size scaling of **RMSprop**, stabilized by **early-step bias correction**.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Mathematical Formulation](#mathematical-formulation)
   - [Step-by-Step Update Rules](#step-by-step-update-rules)
   - [Why Bias Correction Is Essential](#why-bias-correction-is-essential)
3. [How Adam Combines Momentum and RMSprop](#how-adam-combines-momentum-and-rmsprop)
4. [Implementations](#implementations)
   - [1. NumPy (From Scratch)](#1-numpy-from-scratch)
   - [2. PyTorch (`torch.optim.Adam`)](#2-pytorch-torchoptimadam)
   - [3. TensorFlow / Keras (`tf.keras.optimizers.Adam`)](#3-tensorflow--keras-tfkerasoptimizersadam)
5. [Comparison: Momentum vs. RMSprop vs. Adam vs. AdamW](#comparison-momentum-vs-rmsprop-vs-adam-vs-adamw)
6. [Hyperparameter Guidelines & Best Practices](#hyperparameter-guidelines--best-practices)
7. [References](#references)

---

## Overview & Motivation

Before Adam, practitioners had to choose between two separate improvements to gradient descent:
* **Momentum** smoothed the **direction** of updates using an Exponentially Weighted Moving Average (EWMA) of past gradients, accelerating through ravines.
* **RMSprop** scaled the **magnitude** of updates per parameter using an EWMA of squared gradients, handling sparse features and steep curvature.

**Adam unifies both:** It tracks both the **first moment** (mean of gradients) and the **second raw moment** (uncentered variance of gradients), then applies bias correction so the initial training steps do not suffer from zero-initialization distortion.

---

## Mathematical Formulation

### Step-by-Step Update Rules

At each time step `t` (starting at `t = 1`), for every parameter `w` with current gradient `g[t]`:

```text
1. Compute current gradient:
   g[t] = ∇L(w[t-1])

2. Update biased first moment estimate (Momentum / Mean):
   m[t] = β1 * m[t-1] + (1 - β1) * g[t]

3. Update biased second raw moment estimate (RMSprop / Uncentered Variance):
   v[t] = β2 * v[t-1] + (1 - β2) * (g[t] ⊙ g[t])

4. Compute bias-corrected first moment:
   m_hat[t] = m[t] / (1 - β1^t)

5. Compute bias-corrected second raw moment:
   v_hat[t] = v[t] / (1 - β2^t)

6. Update model parameters:
   w[t] = w[t-1] - lr * (m_hat[t] / (√v_hat[t] + ε))
```

Where:
* `w[t]` = Model weights at step `t`
* `g[t]` = Gradient at step `t`
* `m[t]` = First moment buffer (initialized to `0`)
* `v[t]` = Second moment buffer (initialized to `0`)
* `β1` = Exponential decay rate for the first moment (default `0.9`)
* `β2` = Exponential decay rate for the second moment (default `0.999`)
* `lr` = Base learning rate (default `0.001` or `1e-3`)
* `ε` (epsilon) = Numerical stability constant (default `1e-8`)
* `⊙` = Element-wise multiplication

### Why Bias Correction Is Essential

Both `m[0]` and `v[0]` are initialized to `0`. With `β2 = 0.999`, on step `t = 1`:

```text
v = 0.999 * (0) + 0.001 * g² = 0.001 * g²
```

Without bias correction, dividing by `√v` would divide by `√0.001 ≈ 0.0316`, blowing up the first parameter update by **~31.6x**! Dividing `v[t]` by `(1 - β2^t)` cancels out this initial zero bias:

```text
v_hat = (0.001 * g²) / (1 - 0.999¹) = (0.001 * g²) / 0.001 = g²
```

As `t` increases, `β1^t` and `β2^t` decay to `0`, and `m_hat[t]` and `v_hat[t]` smoothly transition into standard EWMAs.

---

## How Adam Combines Momentum and RMSprop

Think of the ratio `m_hat[t] / √v_hat[t]` as a **Signal-to-Noise Ratio (SNR)** for each parameter's gradient:

* **Consistent Gradient Direction (High SNR):** `m_hat[t]` and `√v_hat[t]` have similar magnitudes, so the effective step size is close to `lr` (`1.0 * lr`).
* **Noisy / Oscillating Gradient (Low SNR):** Positive and negative gradients cancel out in `m_hat[t]` (making the numerator small), while squared gradients add up in `v_hat[t]` (making the denominator large). Adam **automatically shrinks the step size** in uncertain or high-curvature directions.

---

## Implementations

### 1. NumPy (From Scratch)

```python
import numpy as np


class Adam:
    """
    Adam (Adaptive Moment Estimation) optimizer implemented from scratch in NumPy.
    """

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ):
        if lr <= 0.0:
            raise ValueError("Learning rate must be positive.")
        if not (0.0 <= beta1 < 1.0):
            raise ValueError("beta1 must be in [0, 1).")
        if not (0.0 <= beta2 < 1.0):
            raise ValueError("beta2 must be in [0, 1).")

        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}  # First moment (mean)
        self.v = {}  # Second moment (uncentered variance)
        self.t = 0   # Time step counter

    def step(self, params: dict, grads: dict) -> dict:
        self.t += 1

        for key in params:
            if key not in self.m:
                self.m[key] = np.zeros_like(params[key], dtype=np.float64)
                self.v[key] = np.zeros_like(params[key], dtype=np.float64)

            g = grads[key]

            # 1. Update biased first and second moments
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (g ** 2)

            # 2. Compute bias-corrected moments
            m_hat = self.m[key] / (1.0 - (self.beta1 ** self.t))
            v_hat = self.v[key] / (1.0 - (self.beta2 ** self.t))

            # 3. Update parameters
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

        return params


# Example Usage: Minimizing f(x, y) = 0.5*x^2 + 20*y^2
if __name__ == "__main__":
    params = {"w": np.array([10.0, 10.0])}
    optimizer = Adam(lr=0.5, beta1=0.9, beta2=0.999)

    for step in range(1, 31):
        x, y = params["w"]
        grads = {"w": np.array([1.0 * x, 40.0 * y])}
        params = optimizer.step(params, grads)

        if step % 5 == 0:
            loss = 0.5 * (x ** 2) + 20.0 * (y ** 2)
            print(f"Step {step:02d} | w: {np.round(params['w'], 4)} | Loss: {loss:.6f}")
```

### 2. PyTorch (`torch.optim.Adam`)

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3,             # Default learning rate: 0.001
    betas=(0.9, 0.999),  # (beta1, beta2)
    eps=1e-8,            # Numerical stability constant
    weight_decay=0.0,    # Note: Use AdamW instead if applying weight decay!
    amsgrad=False,       # Optional AMSGrad variant
)

# Simulated training step
x = torch.randn(32, 128)
targets = torch.randint(0, 10, (32,))
criterion = nn.CrossEntropyLoss()

optimizer.zero_grad()
loss = criterion(model(x), targets)
loss.backward()
optimizer.step()

print("PyTorch Adam step completed. Loss:", round(loss.item(), 4))
```

### 3. TensorFlow / Keras (`tf.keras.optimizers.Adam`)

```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation="relu", input_shape=(128,)),
    tf.keras.layers.Dense(10),
])

optimizer = tf.keras.optimizers.Adam(
    learning_rate=0.001,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-7,
    amsgrad=False,
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

print("Keras Adam optimizer configured successfully.")
```

---

## Comparison: Momentum vs. RMSprop vs. Adam vs. AdamW

| Feature | SGD + Momentum | RMSprop | Adam | AdamW |
| :--- | :--- | :--- | :--- | :--- |
| **First Moment (`m[t]`)** | Yes | No | **Yes** | **Yes** |
| **Second Moment (`v[t]`)** | No | Yes | **Yes** | **Yes** |
| **Bias Correction** | No | No | **Yes** | **Yes** |
| **Weight Decay Handling** | Coupled L2 | Coupled L2 | Coupled L2 (flawed) | **Decoupled (Fixed)** |
| **Memory Overhead** | `1x` param size | `1x` param size | `2x` param size | `2x` param size |
| **Primary Domain** | Computer Vision (CNNs) | RNNs, Deep RL | Prototyping, MLPs, GANs | **Transformers, LLMs, ViTs** |

---

## Hyperparameter Guidelines & Best Practices

1. **Karpathy's Baseline (`lr = 3e-4`):** While `1e-3` is the official default, `3e-4` (`0.0003`) is widely used as a safe, reliable learning rate for CNNs and medium-sized networks.
2. **Large Language Models / Transformers:**
   * Use `betas = (0.9, 0.95)` instead of `(0.9, 0.999)` so the second moment adapts faster to shifting gradient distributions in large-batch training.
   * Pair Adam with **Linear Warmup** followed by **Cosine Decay**.
3. **Mixed Precision (`fp16` / `bf16`):** Increase `eps` from `1e-8` to `1e-6` or `1e-5` to prevent underflow in `√v_hat[t]` during half-precision training.
4. **Adam vs. AdamW:** Standard Adam adds L2 regularization directly into the gradient `g[t]`, which gets divided by `√v_hat[t]`—weakening regularization on weights with large gradients. If you need weight decay, always prefer **AdamW**.

---

## References
* Kingma, D. P., & Ba, J. (2014). *Adam: A Method for Stochastic Optimization*. International Conference on Learning Representations (ICLR). arXiv:1412.6980.
