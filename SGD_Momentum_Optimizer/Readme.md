# Stochastic Gradient Descent (SGD) with Momentum

![Python](https://shields.io)
![NumPy](https://shields.io)
![PyTorch](https://shields.io)
![TensorFlow](https://shields.io)

**SGD with Momentum** is an optimization algorithm that accelerates standard Stochastic Gradient Descent by accumulating an **Exponentially Weighted Moving Average (EWMA)** of past gradients. It helps neural networks navigate ravines, dampen oscillations across steep slopes, and escape shallow local minima or saddle points.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Mathematical Formulation](#mathematical-formulation)
   - [1. EWMA Formulation (Deep Learning Standard)](#1-ewma-formulation-deep-learning-standard)
   - [2. Classical Physics / PyTorch Formulation](#2-classical-physics--pytorch-formulation)
   - [3. Nesterov Accelerated Gradient (NAG)](#3-nesterov-accelerated-gradient-nag)
3. [Geometric Intuition: Why Momentum Works](#geometric-intuition-why-momentum-works)
4. [Implementations](#implementations)
   - [1. NumPy (From Scratch)](#1-numpy-from-scratch)
   - [2. PyTorch (`torch.optim.SGD`)](#2-pytorch-torchoptimsgd)
   - [3. TensorFlow / Keras (`tf.keras.optimizers.SGD`)](#3-tensorflow--keras-tfkerassgd)
5. [Comparison: Vanilla SGD vs. Momentum vs. Nesterov](#comparison-vanilla-sgd-vs-momentum-vs-nesterov)
6. [Hyperparameter Tuning & Best Practices](#hyperparameter-tuning--best-practices)
7. [References](#references)

---

## Overview & Motivation

Standard (Vanilla) SGD updates model parameters using only the gradient computed on the current mini-batch:

```text
w[t] = w[t-1] - lr * g[t]
```

This creates two major bottlenecks during training:
1. **Oscillation in Ravines:** Loss landscapes often have steep curvature in one direction and gentle curvature in another. Vanilla SGD bounces back and forth across the steep walls while making slow progress toward the minimum.
2. **Noisy Mini-Batch Gradients:** Small batch sizes introduce high variance, causing erratic updates and stalling near flat saddle points.

**Momentum** solves this by treating optimization like a heavy ball rolling down a hill: consistent gradient directions build up velocity, while opposing oscillations cancel each other out.

---

## Mathematical Formulation

There are two common ways to write the Momentum update rules. Both produce the exact same optimization trajectory up to a constant scaling of the learning rate.

### 1. EWMA Formulation (Deep Learning Standard)

This formulation directly applies an Exponentially Weighted Moving Average to the gradients (`g[t]`):

```text
v[t] = β * v[t-1] + (1 - β) * g[t]
w[t] = w[t-1] - lr * v[t]
```

Where:
* `w[t]` = Model weights/parameters at step `t`
* `g[t]` = Gradient of the loss with respect to `w[t-1]`
* `v[t]` = Velocity vector (initialized to `0`)
* `β` = Momentum decay factor (typically `0.9`)
* `lr` = Learning rate (`η`)

### 2. Classical Physics / PyTorch Formulation

PyTorch and TensorFlow omit the `(1 - β)` multiplier on the current gradient, allowing velocity to scale by `1 / (1 - β)`:

```text
v[t] = β * v[t-1] + g[t]
w[t] = w[t-1] - lr * v[t]
```

* **Note on Equivalence:** If `β = 0.9`, the velocity `v[t]` in the PyTorch formulation is `10x` larger than in the EWMA formulation. Therefore, using `lr = 0.01` in PyTorch corresponds to `lr = 0.1` in the EWMA formulation.

### 3. Nesterov Accelerated Gradient (NAG)

Standard momentum computes the gradient at the current position `w[t-1]` and then takes a big jump. **Nesterov Momentum** looks ahead to where the momentum is about to carry the weights, computes the gradient there, and makes a correction:

```text
w_lookahead = w[t-1] - lr * β * v[t-1]
g_lookahead = ∇L(w_lookahead)

v[t] = β * v[t-1] + g_lookahead
w[t] = w[t-1] - lr * v[t]
```

---

## Geometric Intuition: Why Momentum Works

Unrolling the velocity equation reveals how past gradients contribute to the current step:

```text
v[t] = g[t] + β * g[t-1] + β² * g[t-2] + β³ * g[t-3] + ...
```

* **Along the Ravine (Consistent Direction):** If the gradient points in the same direction (`+g`) every step, the velocity builds up to a terminal speed of `g / (1 - β)`. For `β = 0.9`, the effective step size becomes **10x larger** along flat directions.
* **Across the Ravine (Oscillating Direction):** If the gradient alternates signs (`+g, -g, +g, -g`), successive terms cancel out (`g - 0.9g + 0.81g - ...`), **damping the vertical zig-zagging**.

---

## Implementations

### 1. NumPy (From Scratch)

```python
import numpy as np

class SGDMomentum:
  """
    SGD with Momentum optimizer implemented from scratch in NumPy
    (matches PyTorch's classical velocity formulation).
    """

  def __init__(
      self, lr: float = 0.01, momentum: float = 0.9, nesterov: bool = False
  ):
    if lr <= 0.0:
      raise ValueError("Learning rate must be positive.")
    if not (0.0 <= momentum < 1.0):
      raise ValueError("Momentum must be in [0, 1).")

    self.lr = lr
    self.momentum = momentum
    self.nesterov = nesterov
    self.velocity = {}

  def step(self, params: dict, grads: dict) -> dict:
    for key in params:
      if key not in self.velocity:
        self.velocity[key] = np.zeros_like(params[key])

      # Update velocity: v = beta * v + g
      self.velocity[key] = self.momentum * self.velocity[key] + grads[key]

      if self.nesterov:
        # Nesterov update: w = w - lr * (g + beta * v)
        update = grads[key] + self.momentum * self.velocity[key]
      else:
        # Standard momentum update: w = w - lr * v
        update = self.velocity[key]

      params[key] -= self.lr * update

    return params

# Example Usage: Minimizing f(x, y) = x^2 + 10*y^2 (an elongated ravine)
if __name__ == "__main__":
  params = {"w": np.array([5.0, 5.0])}
  optimizer = SGDMomentum(lr=0.02, momentum=0.9, nesterov=True)

  for epoch in range(1, 21):
    # Gradient of f(x, y) = x^2 + 10*y^2 is [2x, 20y]
    grads = {"w": np.array([2 * params["w"], 20 * params["w"]])}
    params = optimizer.step(params, grads)
    if epoch % 5 == 0:
      loss = params["w"] ** 2 + 10 * (params["w"] ** 2)
      print(
          f"Step {epoch:02d} | w: {np.round(params['w'], 4)} | Loss: {loss:.6f}"
      )
```

### 2. PyTorch (`torch.optim.SGD`)

PyTorch includes built-in support for standard Momentum, Nesterov Momentum, dampening, and weight decay.

```python
import torch
import torch.nn as nn

# Define a simple neural network
model = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))

# Standard SGD with Momentum
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,  # Typical default: 0.9
    dampening=0.0,  # Set to 0.9 to match exact EWMA (1 - beta) scaling
    weight_decay=1e-4,  # L2 regularization
    nesterov=True,  # Enables Nesterov Accelerated Gradient (requires dampening=0)
)

# Simulated training step
x = torch.randn(32, 128)
y = torch.randint(0, 10, (32,))
criterion = nn.CrossEntropyLoss()

optimizer.zero_grad()
loss = criterion(model(x), y)
loss.backward()
optimizer.step()

print("PyTorch SGD+Momentum step completed. Loss:", round(loss.item(), 4))
```

### 3. TensorFlow / Keras (`tf.keras.optimizers.SGD`)

```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation="relu", input_shape=(128,)),
    tf.keras.layers.Dense(10),
])

optimizer = tf.keras.optimizers.SGD(
    learning_rate=0.01,
    momentum=0.9,
    nesterov=True,  # Enables Nesterov momentum
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

print("Keras SGD+Momentum configured successfully.")
```

---

## Comparison: Vanilla SGD vs. Momentum vs. Nesterov

| Feature | Vanilla SGD | SGD + Momentum | SGD + Nesterov (NAG) |
| :--- | :--- | :--- | :--- |
| **Memory Overhead** | `0` extra buffers | `1x` parameter size (`v`) | `1x` parameter size (`v`) |
| **Ravine Oscillations** | High (slow convergence) | Low (damped oscillations) | Lowest (anticipates turns) |
| **Overshooting Risk** | Low | Moderate (carries inertia past minimum) | Low (brakes before sharp upward slopes) |
| **Saddle Point Escape** | Very slow | Fast (carries momentum across flat regions) | Fast |
| **Generalization** | Strong | **State-of-the-art** (especially in CNNs / ResNets) | **State-of-the-art** |

---

## Hyperparameter Tuning & Best Practices

1. **Default Starting Point:** Start with `momentum = 0.9` and `lr = 0.01` (or `0.1` with a learning rate scheduler for image classification).
2. **Increasing Momentum (`0.95` to `0.99`):** Useful when training with very noisy gradients or huge batch sizes, though you must typically **reduce the learning rate** to prevent overshooting.
3. **Pair with Learning Rate Decay:** Unlike adaptive optimizers (Adam), SGD with Momentum does not shrink step sizes automatically near convergence. Pair it with **Cosine Annealing** or **StepLR** so the accumulated velocity does not cause the model to bounce around the minimum at the end of training.
4. **Vision vs. NLP:**
   * **Computer Vision (CNNs, ResNets):** SGD + Momentum often achieves slightly better test generalization than Adam.
   * **Transformers / NLP / LLMs:** Adaptive optimizers like **AdamW** are preferred because attention gradients are sparse and poorly conditioned for uniform learning rates.

---

## References
* Polyak, B. T. (1964). *Some methods of speeding up the convergence of iteration methods*. USSR Computational Mathematics and Mathematical Physics.
