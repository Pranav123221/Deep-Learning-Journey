# Nesterov Accelerated Gradient (NAG)

![Python](https://shields.io)
![NumPy](https://shields.io)
![PyTorch](https://shields.io)
![TensorFlow](https://shields.io)

**Nesterov Accelerated Gradient (NAG)**—also known as **Nesterov Momentum**—is an enhanced first-order optimization algorithm introduced by Yurii Nesterov. Unlike classical momentum, which evaluates the gradient at the current position and blindly jumps forward, NAG **"looks ahead"** to where its accumulated momentum is about to carry the parameters, computes the gradient at that future point, and applies a corrective steering update.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Mathematical Formulation](#mathematical-formulation)
   - [1. Intuitive Look-Ahead Formulation](#1-intuitive-look-ahead-formulation)
   - [2. Practical Reformulation (PyTorch / TensorFlow Standard)](#2-practical-reformulation-pytorch--tensorflow-standard)
3. [Why Look-Ahead Works: Classical Momentum vs. NAG](#why-look-ahead-works-classical-momentum-vs-nag)
4. [Convergence Rate Advantage](#convergence-rate-advantage)
5. [Implementations](#implementations)
   - [1. NumPy (From Scratch — Both Formulations)](#1-numpy-from-scratch--both-formulations)
   - [2. PyTorch (`torch.optim.SGD` with `nesterov=True`)](#2-pytorch-torchoptimsgd-with-nesterovtrue)
   - [3. TensorFlow / Keras (`tf.keras.optimizers.SGD`)](#3-tensorflow--keras-tfkerassgd)
6. [Comparison: Classical Momentum vs. NAG](#comparison-classical-momentum-vs-nag)
7. [Hyperparameter Guidelines & Limitations](#hyperparameter-guidelines--limitations)
8. [References](#references)

---

## Overview & Motivation

In classical **SGD with Momentum**, the optimizer combines two steps at position `w[t-1]`:
1. Take a big jump along the accumulated velocity vector (`β * v[t-1]`).
2. Take a small step down the slope measured at the **starting point** (`w[t-1]`).

**The Problem:** If the accumulated momentum is about to carry the parameters **up** the opposite wall of a valley or past a sharp minimum, classical momentum does not know until it has already overshot. It builds too much inertia and oscillates around the minimum.

**The Solution (NAG):** Since the optimizer already knows it is going to move by at least `-lr * β * v[t-1]`, NAG evaluates the gradient at that **predicted future position**. If the future slope starts curving upward, the look-ahead gradient points backward and acts as an **automatic brake** before overshooting happens.

---

## Mathematical Formulation

### 1. Intuitive Look-Ahead Formulation

In the direct physical formulation, NAG first computes a temporary "look-ahead" weight vector (`w_ahead`), evaluates the gradient there, and updates the velocity and weights:

```text
w_ahead = w[t-1] - lr * β * v[t-1]
g_ahead = ∇L(w_ahead)

v[t] = β * v[t-1] + g_ahead
w[t] = w[t-1] - lr * v[t]
```

Where:
* `w[t]` = Model parameters at step `t`
* `w_ahead` = Predicted future parameters after applying momentum alone
* `g_ahead` = Gradient of the loss `L` evaluated at `w_ahead`
* `v[t]` = Velocity buffer (initialized to `0`)
* `β` = Momentum decay factor (typically `0.9`)
* `lr` = Learning rate

### 2. Practical Reformulation (PyTorch / TensorFlow Standard)

In standard deep learning frameworks, backpropagation naturally computes gradients at the current weights `w[t-1]` rather than `w_ahead`. By applying a simple change of variables (Sutskever et al., 2013), NAG can be computed **using only the standard current gradient `g[t] = ∇L(w[t-1])`** without an extra forward/backward pass:

```text
v[t] = β * v[t-1] + g[t]
w[t] = w[t-1] - lr * (g[t] + β * v[t])
```

Notice the difference compared to classical momentum (`w[t] = w[t-1] - lr * v[t]`):
* **Classical Momentum** updates weights using `v[t] = g[t] + β * v[t-1]`.
* **Nesterov Momentum** updates weights using `g[t] + β * v[t]`, effectively applying the momentum decay factor twice to smooth out sudden direction changes.

---

## Why Look-Ahead Works: Classical Momentum vs. NAG

Visualize a ball rolling down into a narrow bowl and up the other side:

```text
Classical Momentum (Evaluates gradient BEFORE jumping):
  Start (w[t-1]) ──► Measure slope here ──► Big Momentum Jump ──► Overshoots up the wall!

Nesterov Momentum (Evaluates gradient AFTER jumping):
  Start (w[t-1]) ──► Big Momentum Jump (w_ahead) ──► Measure slope here (points back!) ──► Brakes early!
```

* **Before a sharp turn:** NAG senses the upcoming change in curvature one step early and adjusts trajectory.
* **Near a minimum:** As gradients shrink, NAG decelerates much faster than classical momentum, preventing wasteful orbiting around the optimal point.

---

## Convergence Rate Advantage

For smooth convex functions, Nesterov proved that NAG achieves the **theoretically optimal convergence rate** among all first-order gradient methods:

| Algorithm | Gradient Evaluations to Reach Error `ε` | Convergence Rate (After `k` Steps) |
| :--- | :--- | :--- |
| **Vanilla Gradient Descent** | `O(1 / ε)` | `O(1 / k)` |
| **Nesterov Accelerated Gradient (NAG)** | `O(1 / √ε)` | **`O(1 / k²)`** |

While deep neural networks are non-convex, this quadratic acceleration translates directly into faster early training progress and tighter convergence in narrow loss valleys.

---

## Implementations

### 1. NumPy (From Scratch — Both Formulations)

```python
import numpy as np

class NesterovOptimizer:
  """
    Nesterov Accelerated Gradient (NAG) implemented from scratch in NumPy.
    Uses the standard deep learning reformulation (matching PyTorch/Keras).
    """

  def __init__(self, lr: float = 0.01, momentum: float = 0.9):
    if lr <= 0.0:
      raise ValueError("Learning rate must be positive.")
    if not (0.0 <= momentum < 1.0):
      raise ValueError("Momentum must be in [0, 1).")

    self.lr = lr
    self.momentum = momentum
    self.velocity = {}

  def step(self, params: dict, grads: dict) -> dict:
    for key in params:
      if key not in self.velocity:
        self.velocity[key] = np.zeros_like(params[key])

      g = grads[key]
      # 1. Update velocity buffer: v[t] = beta * v[t-1] + g[t]
      self.velocity[key] = self.momentum * self.velocity[key] + g

      # 2. Look-ahead parameter update: w[t] = w[t-1] - lr * (g[t] + beta * v[t])
      nesterov_grad = g + self.momentum * self.velocity[key]
      params[key] -= self.lr * nesterov_grad

    return params

# Example Usage: Minimizing a steep quadratic ravine f(x, y) = 0.5*x^2 + 15*y^2
if __name__ == "__main__":
  params = {"w": np.array([10.0, 10.0])}
  optimizer = NesterovOptimizer(lr=0.04, momentum=0.9)

  for step in range(1, 26):
    x, y = params["w"]
    grads = {"w": np.array([1.0 * x, 30.0 * y])}
    params = optimizer.step(params, grads)

    if step % 5 == 0:
      loss = 0.5 * (x**2) + 15.0 * (y**2)
      print(
          f"Step {step:02d} | w: {np.round(params['w'], 4)} | Loss: {loss:.6f}"
      )
```

### 2. PyTorch (`torch.optim.SGD` with `nesterov=True`)

In PyTorch, Nesterov momentum is enabled via `nesterov=True` inside `torch.optim.SGD`. Note that PyTorch strictly requires `momentum > 0` and `dampening = 0` when `nesterov=True`.

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    dampening=0.0,  # Must be 0.0 for Nesterov in PyTorch
    weight_decay=1e-4,  # L2 penalty
    nesterov=True,  # Enables Nesterov Accelerated Gradient
)

# Simulated training step
inputs = torch.randn(16, 64)
targets = torch.randint(0, 10, (16,))
loss_fn = nn.CrossEntropyLoss()

optimizer.zero_grad()
outputs = model(inputs)
loss = loss_fn(outputs, targets)
loss.backward()
optimizer.step()

print("PyTorch NAG update completed. Loss:", round(loss.item(), 4))
```

### 3. TensorFlow / Keras (`tf.keras.optimizers.SGD`)

```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation="relu", input_shape=(64,)),
    tf.keras.layers.Dense(10),
])

optimizer = tf.keras.optimizers.SGD(
    learning_rate=0.01, momentum=0.9, nesterov=True
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

print("Keras NAG optimizer ready.")
```

---

## Comparison: Classical Momentum vs. NAG

| Feature | Classical Momentum | Nesterov Accelerated Gradient (NAG) |
| :--- | :--- | :--- |
| **Gradient Evaluation Point** | Current weights `w[t-1]` | Predicted look-ahead weights `w[t-1] - lr * β * v[t-1]` |
| **Update Vector** | `v[t] = β * v[t-1] + g[t]` | `g[t] + β * (β * v[t-1] + g[t])` |
| **Overshooting Behavior** | Higher tendency to overshoot sharp minima | Built-in braking reduces overshooting |
| **Convex Convergence** | `O(1 / k)` | **`O(1 / k²)`** (Optimal first-order rate) |
| **Computational Cost** | `1x` gradient per step | `1x` gradient per step (via reformulation) |
| **Memory Footprint** | `1x` parameter state (`v[t]`) | `1x` parameter state (`v[t]`) |

---

## Hyperparameter Guidelines & Limitations

1. **Default Settings:** Use `momentum = 0.9` as a reliable baseline. In large-scale computer vision training (e.g., ResNet on ImageNet), `lr = 0.1` with `momentum = 0.9` and `nesterov = True` is a standard benchmark configuration.
2. **Higher Momentum (`0.95 - 0.99`):** Because NAG brakes more effectively than classical momentum, it often tolerates higher momentum values (`0.95+`) with less instability.
