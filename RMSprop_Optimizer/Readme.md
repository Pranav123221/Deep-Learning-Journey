# Root Mean Square Propagation (RMSprop)

![Python](https://shields.io)
![NumPy](https://shields.io)
![PyTorch](https://shields.io)
![TensorFlow](https://shields.io)

**RMSprop (Root Mean Square Propagation)** is an adaptive learning rate optimization algorithm proposed by Geoffrey Hinton (2012). It directly fixes **AdaGrad's diminishing learning rate problem** by replacing the infinite sum of squared gradients with an **Exponentially Weighted Moving Average (EWMA)**, allowing neural networks to train continuously on non-convex, non-stationary objectives.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Mathematical Formulation](#mathematical-formulation)
   - [Standard RMSprop Update Rules](#standard-rmsprop-update-rules)
   - [Centered RMSprop (Graves Variant)](#centered-rmsprop-graves-variant)
3. [How RMSprop Fixes AdaGrad](#how-rmsprop-fixes-adagrad)
4. [Implementations](#implementations)
   - [1. NumPy (From Scratch — Standard & Centered)](#1-numpy-from-scratch--standard--centered)
   - [2. PyTorch (`torch.optim.RMSprop`)](#2-pytorch-torchoptimrmsprop)
   - [3. TensorFlow / Keras (`tf.keras.optimizers.RMSprop`)](#3-tensorflow--keras-tfkerasoptimizersrmsprop)
5. [Comparison: AdaGrad vs. RMSprop vs. Adam](#comparison-adagrad-vs-rmsprop-vs-adam)
6. [Hyperparameter Guidelines & Best Practices](#hyperparameter-guidelines--best-practices)
7. [References](#references)

---

## Overview & Motivation

In **AdaGrad**, the denominator accumulates all past squared gradients forever (`G[t] = G[t-1] + g[t]²`). In deep neural networks, this sum grows without bound, causing the effective learning rate (`lr / √G[t]`) to shrink toward zero and stall training early.

**RMSprop's Core Idea:** Instead of remembering every gradient since step 1, maintain a **leaking moving average (EWMA)** of recent squared gradients. Old gradients decay exponentially, so the denominator reflects only the **recent local curvature** of the loss landscape.

### Key Benefits
* **Prevents Premature Stalling:** Because old squared gradients are forgotten, the learning rate can grow back up when entering flat regions.
* **Tames Steep Oscillations:** Parameters with large, oscillating gradients get divided by a larger root-mean-square value, damping zig-zagging in ravines.
* **Excels on Non-Stationary & Recurrent Tasks:** Historically the go-to optimizer for **RNNs, LSTMs, and Deep Reinforcement Learning** (e.g., DQN, A3C).

---

## Mathematical Formulation

### Standard RMSprop Update Rules

At each time step `t`, for every parameter `w` with current gradient `g[t]`:

```text
1. Compute current gradient:
   g[t] = ∇L(w[t-1])

2. Update EWMA of squared gradients:
   s[t] = β * s[t-1] + (1 - β) * (g[t] ⊙ g[t])

3. Update parameters scaled by the Root Mean Square (RMS):
   w[t] = w[t-1] - (lr / (√s[t] + ε)) ⊙ g[t]
```

Where:
* `w[t]` = Model parameters at step `t`
* `g[t]` = Gradient vector at step `t`
* `s[t]` = Exponentially weighted moving average of squared gradients (`s[0] = 0`)
* `β` (often denoted `rho` or `alpha` in frameworks) = Decay rate (typically `0.9` or `0.99`)
* `lr` = Base learning rate (typically `0.001`)
* `ε` (epsilon) = Numerical stability constant (typically `1e-8`)
* `⊙` = Element-wise multiplication

### Centered RMSprop (Graves Variant)

Alex Graves (2013) introduced **Centered RMSprop**, which normalizes the gradient by its **running variance** rather than its uncentered second moment:

```text
1. Update EWMA of gradients (first moment):
   m[t] = β * m[t-1] + (1 - β) * g[t]

2. Update EWMA of squared gradients (second moment):
   s[t] = β * s[t-1] + (1 - β) * (g[t] ⊙ g[t])

3. Compute running variance:
   v_centered[t] = s[t] - (m[t] ⊙ m[t])

4. Update parameters:
   w[t] = w[t-1] - (lr / (√v_centered[t] + ε)) ⊙ g[t]
```

Centered RMSprop can produce smoother updates when gradients have a strong non-zero mean, though it requires storing an extra buffer (`m[t]`).

---

## How RMSprop Fixes AdaGrad

Compare how both algorithms compute their normalization denominator:

| Aspect | AdaGrad | RMSprop |
| :--- | :--- | :--- |
| **Accumulator Formula** | `G[t] = G[t-1] + g[t]²` | `s[t] = β * s[t-1] + (1 - β) * g[t]²` |
| **Weight on Past Gradients** | Equal weight (`1.0`) forever | Decays exponentially (`β^k`) |
| **Effective Memory Window** | Infinite (`t` steps) | Finite (`≈ 1 / (1 - β)` steps; `10` steps for `β = 0.9`) |
| **Behavior in Flat Plateaus** | `G[t]` stays huge -> LR stays dead | `s[t]` shrinks toward `0` -> **LR recovers** |

---

## Implementations

### 1. NumPy (From Scratch — Standard & Centered)

```python
import numpy as np

class RMSprop:
  """
    RMSprop optimizer implemented from scratch in NumPy.
    Supports both standard and centered variants.
    """

  def __init__(
      self,
      lr: float = 0.001,
      beta: float = 0.9,
      eps: float = 1e-8,
      centered: bool = False,
  ):
    if lr <= 0.0:
      raise ValueError("Learning rate must be positive.")
    if not (0.0 <= beta < 1.0):
      raise ValueError("Beta (decay rate) must be in [0, 1).")

    self.lr = lr
    self.beta = beta
    self.eps = eps
    self.centered = centered
    self.s = {}  # EWMA of squared gradients
    self.m = {}  # EWMA of gradients (used only if centered=True)

  def step(self, params: dict, grads: dict) -> dict:
    for key in params:
      if key not in self.s:
        self.s[key] = np.zeros_like(params[key], dtype=np.float64)
        if self.centered:
          self.m[key] = np.zeros_like(params[key], dtype=np.float64)

      g = grads[key]

      # 1. Update EWMA of squared gradients: s[t] = beta * s[t-1] + (1 - beta) * g^2
      self.s[key] = self.beta * self.s[key] + (1.0 - self.beta) * (g**2)

      if self.centered:
        # 2a. Centered variance: s[t] - m[t]^2
        self.m[key] = self.beta * self.m[key] + (1.0 - self.beta) * g
        denom = np.sqrt(np.maximum(self.s[key] - (self.m[key] ** 2), 0.0)) + self.eps
      else:
        # 2b. Standard RMS denominator: sqrt(s[t]) + eps
        denom = np.sqrt(self.s[key]) + self.eps

      # 3. Update parameters
      params[key] -= (self.lr / denom) * g

    return params

# Example Usage: Minimizing an elongated ravine f(x, y) = 0.5*x^2 + 20*y^2
if __name__ == "__main__":
  params = {"w": np.array([4.0, 4.0])}
  optimizer = RMSprop(lr=0.1, beta=0.9, centered=False)

  for step in range(1, 31):
    x, y = params["w"]
    grads = {"w": np.array([1.0 * x, 40.0 * y])}
    params = optimizer.step(params, grads)

    if step % 5 == 0:
      loss = 0.5 * (x**2) + 20.0 * (y**2)
      print(
          f"Step {step:02d} | w: {np.round(params['w'], 4)} | Loss: {loss:.6f}"
      )
```

### 2. PyTorch (`torch.optim.RMSprop`)

*Note: In PyTorch, the EWMA decay parameter `β` is named `alpha` (default `0.99`).*

```python
import torch
import torch.nn as nn

# Example Recurrent Neural Network (classic use case for RMSprop)
model = nn.Sequential(
    nn.LSTM(input_size=16, hidden_size=32, batch_first=True),
)
classifier = nn.Linear(32, 5)

optimizer = torch.optim.RMSprop(
    list(model.parameters()) + list(classifier.parameters()),
    lr=0.001,          # Base learning rate
    alpha=0.99,        # EWMA decay factor (beta)
    eps=1e-8,          # Numerical stability constant
    weight_decay=0.0,  # L2 penalty
    momentum=0.0,      # Optional momentum buffer
    centered=False,    # Set True for Graves centered variant
)

# Simulated training step
x = torch.randn(8, 10, 16)
targets = torch.randint(0, 5, (8,))
criterion = nn.CrossEntropyLoss()

optimizer.zero_grad()
out, _ = model(x)
loss = criterion(classifier(out[:, -1, :]), targets)
loss.backward()
optimizer.step()

print("PyTorch RMSprop step completed. Loss:", round(loss.item(), 4))
```

### 3. TensorFlow / Keras (`tf.keras.optimizers.RMSprop`)

*Note: In Keras, the EWMA decay parameter `β` is named `rho` (default `0.9`).*

```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.LSTM(32, input_shape=(10, 16)),
    tf.keras.layers.Dense(5),
])

optimizer = tf.keras.optimizers.RMSprop(
    learning_rate=0.001,
    rho=0.9,           # EWMA decay factor (beta)
    momentum=0.0,
    epsilon=1e-7,
    centered=False,
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

print("Keras RMSprop optimizer configured successfully.")
```

---

## Comparison: AdaGrad vs. RMSprop vs. Adam

| Feature | AdaGrad | RMSprop | Adam |
| :--- | :--- | :--- | :--- |
| **Second Moment (Gradient Scale)** | Infinite sum `G[t]` | **EWMA `s[t]`** | **EWMA `v[t]`** |
| **First Moment (Momentum)** | None | Optional (not built-in by default) | **Built-in EWMA `m[t]`** |
| **Bias Correction** | None | None | **Yes (`1 - β^t`)** |
| **Memory Overhead** | `1x` parameter state | `1x` (`2x` if `centered=True`) | `2x` parameter state (`m` and `v`) |
| **Best Use Cases** | Sparse features, embeddings | **RNNs, LSTMs, Reinforcement Learning** | **General deep learning, CNNs, Transformers** |

---

## Hyperparameter Guidelines & Best Practices

1. **Default Learning Rate (`lr = 0.001`):** Unlike SGD (`0.01 - 0.1`), RMSprop divides gradients by their root mean square, which often scales updates upward in flat regions. Start with `lr = 1e-3` (or `2.5e-4` in Deep RL like DQN).
2. **Decay Factor (`β` / `alpha` / `rho`):**
   * Use `0.9` (Keras default) for shorter memory (`~10` steps) and faster adaptation on highly non-stationary tasks.
   * Use `0.99` (PyTorch default) for smoother, less noisy gradient scaling (`~100` steps).
