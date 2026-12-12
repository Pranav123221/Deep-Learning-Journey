# Xavier (Glorot) and He (Kaiming) Weight Initialization

Weight initialization sets the starting values of neural network weights before training begins. Picking the right initialization keeps signal variance steady across layers, helping avoid vanishing or exploding gradients during forward and backward passes.

---

## Why Weight Initialization Matters

* **Too small:** Activations and gradients shrink toward zero across deep layers (vanishing gradients), slowing or stalling learning.
* **Too large:** Activations and gradients blow up (exploding gradients), causing unstable updates or `NaN` values.
* **All equal (e.g., all zeros):** Neurons in the same layer compute identical outputs and gradients, preventing symmetry breaking.

---

## 1. Xavier (Glorot) Initialization

Introduced by Xavier Glorot and Yoshua Bengio (2010), Xavier initialization balances variance across both forward and backward passes using both input (`fan_in`) and output (`fan_out`) layer sizes.

* **Best for:** `tanh`, `sigmoid`, and linear layers.
* **Normal distribution:** Mean 0, standard deviation \(\sigma = \sqrt{\frac{2}{\text{fan\_in} + \text{fan\_out}}}\) (variance \(\frac{2}{\text{fan\_in} + \text{fan\_out}}\)).
* **Uniform distribution:** Drawn from \([-a, a]\), where \(a = \sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}\).

---

## 2. He (Kaiming) Initialization

Introduced by Kaiming He et al. (2015), He initialization accounts for rectifiers like ReLU zeroing out negative values (which roughly halves signal variance) by doubling the variance factor and scaling with `fan_in`.

* **Best for:** `ReLU`, `Leaky ReLU`, `PReLU`, and similar rectified activations.
* **Normal distribution:** Mean 0, standard deviation \(\sigma = \sqrt{\frac{2}{\text{fan\_in}}}\) (variance \(\frac{2}{\text{fan\_in}}\)).
* **Uniform distribution:** Drawn from \([-a, a]\), where \(a = \sqrt{\frac{6}{\text{fan\_in}}}\).

---

## Quick Comparison

| Feature | Xavier (Glorot) | He (Kaiming) |
| :--- | :--- | :--- |
| **Reference** | Glorot & Bengio (2010) | He et al. (2015) |
| **Target Variance** | \(\frac{2}{\text{fan\_in} + \text{fan\_out}}\) | \(\frac{2}{\text{fan\_in}}\) |
| **Normal Std Dev (σ)** | \(\sqrt{\frac{2}{\text{fan\_in} + \text{fan\_out}}}\) | \(\sqrt{\frac{2}{\text{fan\_in}}}\) |
| **Uniform Bound (a)** | \(\sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}\) | \(\sqrt{\frac{6}{\text{fan\_in}}}\) |
| **Typical Activations** | `tanh`, `sigmoid`, linear | `ReLU`, `Leaky ReLU`, `PReLU` |

---

## Code Implementations

### NumPy (From Scratch)

```python
import numpy as np


def xavier_normal(fan_in: int, fan_out: int) -> np.ndarray:
  std = np.sqrt(2.0 / (fan_in + fan_out))
  return np.random.normal(loc=0.0, scale=std, size=(fan_in, fan_out))


def xavier_uniform(fan_in: int, fan_out: int) -> np.ndarray:
  limit = np.sqrt(6.0 / (fan_in + fan_out))
  return np.random.uniform(low=-limit, high=limit, size=(fan_in, fan_out))


def he_normal(fan_in: int, fan_out: int) -> np.ndarray:
  std = np.sqrt(2.0 / fan_in)
  return np.random.normal(loc=0.0, scale=std, size=(fan_in, fan_out))


def he_uniform(fan_in: int, fan_out: int) -> np.ndarray:
  limit = np.sqrt(6.0 / fan_in)
  return np.random.uniform(low=-limit, high=limit, size=(fan_in, fan_out))
```

### PyTorch

```python
import torch.nn as nn


def init_weights(m: nn.Module) -> None:
  if isinstance(m, (nn.Linear, nn.Conv2d)):
    # Use He normal for ReLU / Leaky ReLU layers
    nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
    if m.bias is not None:
      nn.init.zeros_(m.bias)


def init_tanh_layer(layer: nn.Module) -> None:
  if isinstance(layer, (nn.Linear, nn.Conv2d)):
    # Use Xavier normal for tanh / sigmoid layers
    nn.init.xavier_normal_(layer.weight)
    if layer.bias is not None:
      nn.init.zeros_(layer.bias)
```

### TensorFlow / Keras

```python
import tensorflow as tf

# Xavier (Glorot) initializers
xavier_norm_init = tf.keras.initializers.GlorotNormal()
xavier_unif_init = tf.keras.initializers.GlorotUniform()

# He (Kaiming) initializers
he_norm_init = tf.keras.initializers.HeNormal()
he_unif_init = tf.keras.initializers.HeUniform()

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, kernel_initializer=he_norm_init, activation="relu"),
    tf.keras.layers.Dense(64, kernel_initializer=xavier_norm_init, activation="tanh"),
    tf.keras.layers.Dense(10, kernel_initializer=xavier_unif_init),
])
```

---

## Practical Tips

* **Match activation to initializer:** Pair `ReLU` and its variants with He initialization, and `tanh` / `sigmoid` with Xavier initialization.
* **Biases usually start at zero:** Initializing biases to `0` is standard practice alongside proper weight scaling.
* **Check framework defaults:** Many layers already use sensible defaults (for example, PyTorch layers use a Kaiming-style uniform default and Keras `Dense` often defaults to `glorot_uniform`), though setting them explicitly makes intent clear.
* **Normalization and residuals help:** Batch/Layer Normalization and residual connections also stabilize deep signal flow, reducing sensitivity to small initialization differences.
