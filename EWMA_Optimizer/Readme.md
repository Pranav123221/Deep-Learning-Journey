# Exponentially Weighted Moving Average (EWMA)

![Python](https://shields.io)
![NumPy](https://shields.io)
![Pandas](https://shields.io)
![PyTorch](https://shields.io)

An **Exponentially Weighted Moving Average (EWMA)**—also known as an Exponential Moving Average (EMA)—is a first-order infinite impulse response filter that applies weighting factors that decrease exponentially. It is a foundational technique used across **time-series forecasting**, **deep learning optimization** (such as Momentum, RMSprop, and Adam), **financial technical analysis**, and **statistical process control**.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Mathematical Formulation](#mathematical-formulation)
   - [Standard Recurrence Relation](#standard-recurrence-relation)
   - [Decay Factor (β) vs. Smoothing Factor (α)](#decay-factor-β-vs-smoothing-factor-α)
   - [Bias Correction](#bias-correction)
3. [Why Exponential Weighting Works](#why-exponential-weighting-works)
4. [Implementations](#implementations)
   - [1. Pure Python & NumPy (From Scratch)](#1-pure-python--numpy-from-scratch)
   - [2. Pandas (`ewm`)](#2-pandas-ewm)
   - [3. PyTorch (Model Weight Averaging)](#3-pytorch-model-weight-averaging)
5. [Comparison: SMA vs. WMA vs. EWMA](#comparison-sma-vs-wma-vs-ewma)
6. [Hyperparameter Selection Guide](#hyperparameter-selection-guide)
7. [Key Use Cases](#key-use-cases)
8. [References](#references)

---

## Overview & Motivation

In noisy sequential data, raw observations fluctuate wildly, making it difficult to identify the underlying trend. While a Simple Moving Average (SMA) treats all observations within a fixed window equally, **EWMA prioritizes recent observations** while gradually forgetting older ones.

### Key Advantages
* **O(1) Memory Complexity:** Unlike SMA, EWMA does not need to store a sliding window of past `N` observations. It only requires the previous average `v[t-1]` and the current observation `θ[t]`.
* **Smooth Responsiveness:** Reacts faster to recent regime shifts than an SMA of equivalent window size.
* **Differentiable & Gradient-Friendly:** Directly powers modern neural network optimizers and Batch Normalization running statistics.

---

## Mathematical Formulation

### Standard Recurrence Relation

In **deep learning and optimization literature**, EWMA is typically parameterized by a decay factor `β` (beta) between `0` and `1`:

```text
v[t] = β * v[t-1] + (1 - β) * θ[t]
```

Where:
* `θ[t]` is the raw observation (e.g., gradient, loss, or stock price) at time step `t`.
* `v[t]` is the exponentially weighted moving average at time step `t` (initialized with `v[0] = 0`).
* `β` controls how much weight is given to past history versus the current observation.

### Decay Factor (β) vs. Smoothing Factor (α)

In **statistics, signal processing, and finance** (e.g., Pandas), the formula is written using a smoothing factor `α = 1 - β`:

```text
v[t] = α * θ[t] + (1 - α) * v[t-1]
```

| Parameter | Domain | Relationship to Span (`N`) | Behavior as Value Increases |
| :--- | :--- | :--- | :--- |
| **β (Decay)** | Deep Learning | `β ≈ 1 - (1 / N)` | Smoother curve, longer memory, more lag |
| **α (Smoothing)** | Statistics / Finance | `α = 2 / (N + 1)` | Reacts faster to recent data, less smoothing |

### Bias Correction

When initialized at `v[0] = 0`, the early estimates (`t = 1, 2, ...`) are heavily biased toward zero. For example, if `β = 0.98` and `θ[1] = 40`, then:

```text
v[1] = 0.98 * (0) + 0.02 * (40) = 0.8
```

This is far below the true starting value of `40`. To fix this during initial steps (as seen in the **Adam** optimizer), apply **bias correction**:

```text
v_corrected[t] = v[t] / (1 - β^t)
```

As `t` grows larger, `β^t` approaches `0`, so `v_corrected[t]` naturally converges to `v[t]`.

---

## Why Exponential Weighting Works

Unrolling the recurrence relation reveals how past observations are weighted:

```text
v[t] = (1 - β) * θ[t] + (1 - β) * β * θ[t-1] + (1 - β) * β² * θ[t-2] + ... + (1 - β) * β^(t-1) * θ[1]
```

* Each observation's weight decays geometrically by a factor of `β`.
* Because `(1 - ε)^(1 / ε) ≈ 1 / e ≈ 0.3679`, an EWMA effectively averages over approximately:

```text
Effective Window Size (N) ≈ 1 / (1 - β)
```

For example, setting `β = 0.9` averages roughly the last **10** steps (`1 / 0.1 = 10`), while `β = 0.99` averages roughly the last **100** steps (`1 / 0.01 = 100`).

---

## Implementations

### 1. Pure Python & NumPy (From Scratch)

```python
import numpy as np

def compute_ewma(
    data: np.ndarray, beta: float = 0.9, bias_correction: bool = True
) -> np.ndarray:
  """
    Computes the Exponentially Weighted Moving Average (EWMA) for a 1D array.

    Args:
        data: 1D NumPy array of sequential observations.
        beta: Decay rate in [0, 1). Higher values produce smoother curves.
        bias_correction: Whether to apply early-step bias correction.

    Returns:
        1D NumPy array of EWMA values.
    """
  if not (0.0 <= beta < 1.0):
    raise ValueError("beta must be in the range [0, 1).")

  ewma = np.zeros_like(data, dtype=np.float64)
  v = 0.0

  for t, theta in enumerate(data, start=1):
    v = beta * v + (1.0 - beta) * theta
    if bias_correction:
      ewma[t - 1] = v / (1.0 - (beta**t))
    else:
      ewma[t - 1] = v

  return ewma

if __name__ == "__main__":
  np.random.seed(42)
  # Generate a noisy sine wave
  t = np.linspace(0, 4 * np.pi, 100)
  noisy_signal = np.sin(t) + np.random.normal(0, 0.3, size=t.shape)

  smoothed_corrected = compute_ewma(
      noisy_signal, beta=0.9, bias_correction=True
  )
  smoothed_raw = compute_ewma(noisy_signal, beta=0.9, bias_correction=False)

  print(f"First 5 Raw Values:       {np.round(noisy_signal[:5], 3)}")
  print(f"First 5 EWMA (No Corr):   {np.round(smoothed_raw[:5], 3)}")
  print(f"First 5 EWMA (Corrected): {np.round(smoothed_corrected[:5], 3)}")
```

### 2. Pandas (`ewm`)

Pandas provides built-in, Cython-optimized EWMA calculations via `.ewm()`. Note that `adjust=True` applies bias correction automatically.

```python
import pandas as pd

# Create sample time-series DataFrame
df = pd.DataFrame({"price":})

# Using span (common in finance: alpha = 2 / (span + 1))
df["EMA_span_5"] = df["price"].ewm(span=5, adjust=True).mean()

# Using direct alpha (equivalent to 1 - beta)
df["EMA_alpha_0.2"] = df["price"].ewm(alpha=0.2, adjust=False).mean()

print(df)
```

### 3. PyTorch (Model Weight Averaging)

In deep learning, EWMA is widely used to maintain an **Exponential Moving Average of model parameters** (popularized in **Mean Teacher**, **BYOL**, and **Diffusion Models / Stable Diffusion**) to improve generalization and inference stability.

```python
import copy
import torch
import torch.nn as nn

class ModelEMA:
  """
    Maintains an Exponential Moving Average (EMA) of PyTorch model parameters.
    """

  def __init__(self, model: nn.Module, decay: float = 0.999):
    self.ema_model = copy.deepcopy(model)
    self.ema_model.eval()
    self.decay = decay

    for param in self.ema_model.parameters():
      param.requires_grad_(False)

  @torch.no_grad()
  def update(self, model: nn.Module):
    msd = model.state_dict()
    for k, ema_v in self.ema_model.state_dict().items():
      model_v = msd[k].detach()
      if ema_v.dtype.is_floating_point:
        ema_v.copy_(ema_v * self.decay + (1.0 - self.decay) * model_v)
      else:
        ema_v.copy_(model_v)

# Example Usage
if __name__ == "__main__":
  model = nn.Linear(10, 2)
  ema = ModelEMA(model, decay=0.995)

  # Simulated training step
  optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
  x = torch.randn(16, 10)
  loss = model(x).sum()
  loss.backward()
  optimizer.step()

  # Update EMA weights after optimizer step
  ema.update(model)

  # Use ema.ema_model for validation/inference
  with torch.no_grad():
    predictions = ema.ema_model(x)
  print("EMA Inference Output Shape:", predictions.shape)
```

---

## Comparison: SMA vs. WMA vs. EWMA

| Feature | Simple Moving Average (SMA) | Weighted Moving Average (WMA) | Exponentially Weighted Moving Average (EWMA) |
| :--- | :--- | :--- | :--- |
| **Weighting Scheme** | Equal weight (`1 / N`) to last `N` points | Linearly decreasing weights | Exponentially decreasing weights |
| **Memory Required** | `O(N)` (must store window) | `O(N)` (must store window) | **`O(1)`** (only needs `v[t-1]`) |
| **Lag / Responsiveness** | High lag | Moderate lag | **Low lag** (reacts quickly to recent shifts) |
| **Sensitivity to Outliers** | Drops abruptly when outlier exits window | Drops linearly | Decays smoothly to zero over time |
| **Primary Domain** | Long-term trend baselines | Short-term signal smoothing | Deep learning optimizers, finance, telemetry |

---

## Hyperparameter Selection Guide

Choosing `β` (or `α`) balances **noise reduction** against **responsiveness**:

* **`β = 0.50` (`α = 0.50`, Window ≈ `2`):** Very noisy, follows raw data almost immediately. Useful for ultra-fast anomaly detection.
* **`β = 0.90` (`α = 0.10`, Window ≈ `10`):** Standard default for **SGD with Momentum** and **Adam's first moment (`β1`)**. Smooths short-term jitter without heavy lag.
* **`β = 0.98 - 0.99` (`α = 0.02 - 0.01`, Window ≈ `50 - 100`):** Used for **Batch Normalization** running statistics and **RMSprop / Adam's second moment (`β2 = 0.999`)**. Captures long-term variance.
* **`β = 0.999 - 0.9999` (Window ≈ `1,000 - 10,000`):** Standard for **Model Weight EMA** in Diffusion models, Vision Transformers, and Self-Supervised Learning.

