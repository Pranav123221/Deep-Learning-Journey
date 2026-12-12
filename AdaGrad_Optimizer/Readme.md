# Adaptive Gradient Algorithm (AdaGrad)

![Python](https://shields.io)
![NumPy](https://shields.io)
![PyTorch](https://shields.io)
![TensorFlow](https://shields.io)

**AdaGrad (Adaptive Gradient Algorithm)** is a first-order optimization algorithm introduced by Duchi et al. (2011) that **adapts the learning rate individually for every parameter** based on the historical sum of its squared gradients. It performs larger updates for infrequent (sparse) features and smaller updates for frequent (dense) features, making it a foundational algorithm for NLP, recommender systems, and sparse data.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Mathematical Formulation](#mathematical-formulation)
   - [Step-by-Step Update Rules](#step-by-step-update-rules)
   - [How Per-Parameter Scaling Works](#how-per-parameter-scaling-works)
3. [Strengths & The Diminishing Learning Rate Problem](#strengths--the-diminishing-learning-rate-problem)
4. [Implementations](#implementations)
   - [1. NumPy (From Scratch)](#1-numpy-from-scratch)
   - [2. PyTorch (`torch.optim.Adagrad`)](#2-pytorch-torchoptimadagrad)
   - [3. TensorFlow / Keras (`tf.keras.optimizers.Adagrad`)](#3-tensorflow--keras-tfkerasoptimizersadagrad)
5. [Comparison: SGD vs. Momentum vs. AdaGrad](#comparison-sgd-vs-momentum-vs-adagrad)
6. [Hyperparameter Guidelines & Best Practices](#hyperparameter-guidelines--best-practices)
7. [References](#references)

---

## Overview & Motivation

Standard SGD and Momentum apply a **single global learning rate (`lr`)** to all weights in a neural network. However, real-world datasets often contain features with vastly different frequencies:
* **Dense / Frequent Features:** Appear in almost every training batch, receiving constant gradient updates.
* **Sparse / Rare Features:** Appear only occasionally (e.g., rare words in text embeddings or niche items in recommendation engines).

If you set a small global learning rate, rare features barely learn anything. If you set a large global learning rate, frequent features overshoot and diverge.

**AdaGrad solves this automatically:** It keeps a running sum of past squared gradients for every single parameter and divides the learning rate by the square root of that sum.

---

## Mathematical Formulation

### Step-by-Step Update Rules

At each time step `t`, for every parameter `w` with current gradient `g[t]`:

```text
1. Compute current gradient:
   g[t] = ∇L(w[t-1])

2. Accumulate squared gradients element-wise:
   G[t] = G[t-1] + (g[t] ⊙ g[t])

3. Update parameters with scaled learning rate:
   w[t] = w[t-1] - (lr / (√G[t] + ε)) ⊙ g[t]
```

Where:
* `w[t]` = Parameter vector at step `t`
* `g[t]` = Gradient vector at step `t`
* `G[t]` = Accumulator storing the sum of squared historical gradients (`G[0] = 0`)
* `lr` = Global base learning rate (typically `0.01`)
* `ε` (epsilon) = Small smoothing constant (e.g., `1e-8` or `1e-10`) to prevent division by zero
* `⊙` = Element-wise multiplication (Hadamard product)

### How Per-Parameter Scaling Works

Unrolling `G[t]` shows why AdaGrad acts as an automatic feature-frequency balancer:

```text
G[t] = g[1]² + g[2]² + g[3]² + ... + g[t]²
```

* **High-Gradient / Frequent Parameter:** `G[t]` grows large rapidly -> `lr / √G[t]` becomes **small** -> gentle, stable updates without overshooting.
* **Low-Gradient / Sparse Parameter:** `G[t]` stays very small -> `lr / √G[t]` remains **large** -> aggressive updates whenever the rare feature finally appears.

---

## Strengths & The Diminishing Learning Rate Problem

### Key Strengths
* **No Manual Learning Rate Tuning:** Eliminates the need to manually decay the learning rate schedule in convex problems.
* **Ideal for Sparse Data:** Excels in word embeddings (GloVe), click-through rate (CTR) prediction, and large-scale linear/logistic models.

### Critical Limitation: Premature Stopping
Because `g[t]²` is always non-negative (`>= 0`), the accumulator `G[t]` **monotonically increases** throughout training and never shrinks:

```text
As t → ∞ :  G[t] → ∞   ⟹   (lr / √G[t]) → 0
```

In deep neural networks that require thousands of epochs, the effective learning rate eventually shrinks so close to zero that **training stalls completely** before reaching an optimal solution. *(This exact flaw motivated the creation of **RMSprop**, **AdaDelta**, and **Adam**, which replace the infinite sum with an EWMA).*

---

## Implementations

### 1. NumPy (From Scratch)

```python
import numpy as np

class AdaGrad:
  """
    AdaGrad optimizer implemented from scratch in NumPy.
    """

  def __init__(
      self, lr: float = 0.01, eps: float = 1e-8, initial_accumulator: float = 0.0
  ):
    if lr <= 0.0:
      raise ValueError("Learning rate must be positive.")
    if eps <= 0.0:
      raise ValueError("Epsilon must be positive.")

    self.lr = lr
    self.eps = eps
    self.initial_accumulator = initial_accumulator
    self.G = {}

  def step(self, params: dict, grads: dict) -> dict:
    for key in params:
      if key not in self.G:
        self.G[key] = np.full_like(
            params[key], self.initial_accumulator, dtype=np.float64
        )

      g = grads[key]
      # 1. Accumulate squared gradients: G[t] = G[t-1] + g^2
      self.G[key] += g**2

      # 2. Compute adaptive learning rate and update weights
      adapted_lr = self.lr / (np.sqrt(self.G[key]) + self.eps)
      params[key] -= adapted_lr * g

    return params

# Example Usage: Demonstrating sparse vs. frequent feature updates
if __name__ == "__main__":
  # w[0] is a frequent feature, w[1] is a rare/sparse feature
  params = {"w": np.array()}
  optimizer = AdaGrad(lr=0.5)

  for step in range(1, 11):
    # w[0] gets gradient every step; w[1] only gets gradient on step 5 and step 10
    g_freq = 2.0 * params["w"]
    g_sparse = 2.0 * params["w"] if step % 5 == 0 else 0.0

    grads = {"w": np.array([g_freq, g_sparse])}
    params = optimizer.step(params, grads)

    eff_lr = optimizer.lr / (np.sqrt(optimizer.G["w"]) + optimizer.eps)
    print(
        f"Step {step:02d} | Weights: {np.round(params['w'], 4)} | Effective LR:"
        f" {np.round(eff_lr, 4)}"
    )
```

### 2. PyTorch (`torch.optim.Adagrad`)

```python
import torch
import torch.nn as nn

# Example model with an Embedding layer (classic use case for AdaGrad)
model = nn.Sequential(
    nn.Embedding(num_embeddings=1000, embedding_dim=16),
    nn.Flatten(),
    nn.Linear(16 * 5, 2),
)

optimizer = torch.optim.Adagrad(
    model.parameters(),
    lr=0.01,  # Default learning rate in PyTorch
    lr_decay=0.0,  # Optional extra learning rate decay
    weight_decay=0.0,  # L2 penalty
    initial_accumulator_value=0.0,
    eps=1e-10,
)

# Simulated training step with token indices
token_ids = torch.randint(0, 1000, (8, 5))
targets = torch.randint(0, 2, (8,))
criterion = nn.CrossEntropyLoss()

optimizer.zero_grad()
loss = criterion(model(token_ids), targets)
loss.backward()
optimizer.step()

print("PyTorch AdaGrad step completed. Loss:", round(loss.item(), 4))
```

### 3. TensorFlow / Keras (`tf.keras.optimizers.Adagrad`)

```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Embedding(input_dim=1000, output_dim=16, input_length=5),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(2),
])

optimizer = tf.keras.optimizers.Adagrad(
    learning_rate=0.01, initial_accumulator_value=0.1, epsilon=1e-7
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

print("Keras AdaGrad optimizer configured successfully.")
```

---

## Comparison: SGD vs. Momentum vs. AdaGrad

| Feature | Vanilla SGD | SGD + Momentum | AdaGrad |
| :--- | :--- | :--- | :--- |
| **Learning Rate Type** | Global (same for all weights) | Global (same for all weights) | **Per-parameter adaptive** |
| **Historical Memory** | None | EWMA of gradients (`v[t]`) | **Infinite sum** of squared gradients (`G[t]`) |
| **Memory Overhead** | `0` extra buffers | `1x` parameter size | `1x` parameter size |
| **Sparse Feature Handling** | Poor | Poor | **Excellent** |
| **Deep Non-Convex Training** | Good (with LR schedule) | **Excellent** | Poor (LR decays to zero too early) |

---

## Hyperparameter Guidelines & Best Practices

1. **Base Learning Rate (`lr`):** Unlike Adam (`lr = 1e-3`), AdaGrad typically requires a **larger initial learning rate**—commonly `0.01` to `0.1`—because the denominator `√G[t]` immediately scales it down after the first few steps.
2. **Initial Accumulator Value:** Setting a small positive initial value (e.g., `initial_accumulator_value = 0.1` in Keras) prevents excessively huge jumps on the very first gradient step when `G[0] = 0`.
3. **When to Choose AdaGrad:**
   * **Use AdaGrad** for sparse linear models, matrix factorization, recommender systems, and shallow embedding layers.
   * **Avoid AdaGrad** for deep CNNs, RNNs, or Transformers—use **RMSprop** or **AdamW** instead so the learning rate does not die mid-training.

---

## References
* Duchi, J., Hazan, E., & Singer, Y. (2011). *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*. Journal of Machine Learning Research (JMLR), 12, 2121–2159.
* Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation* (trained using AdaGrad). EMNLP.
**
