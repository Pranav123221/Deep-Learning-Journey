# Backpropagation in Convolutional Neural Networks (CNNs)

An end-to-end technical guide explaining the mathematical intuition, gradient flow, pooling backward passes, and from-scratch NumPy implementation of Backpropagation in CNNs—written strictly in plain text and Unicode math (no LaTeX).

---

## Table of Contents
1. [Core Intuition](#core-intuition)
2. [Forward Pass Recap](#forward-pass-recap)
3. [Backward Pass: Convolutional Layer](#backward-pass-convolutional-layer)
   - [Gradient with Respect to Filters (dL/dK)](#1-gradient-with-respect-to-filters-dldk)
   - [Gradient with Respect to Bias (dL/db)](#2-gradient-with-respect-to-bias-dldb)
   - [Gradient with Respect to Input (dL/dX)](#3-gradient-with-respect-to-input-dldx)
4. [Backward Pass: Pooling Layers](#backward-pass-pooling-layers)
   - [Max Pooling Backward Pass](#max-pooling-backward-pass)
   - [Average Pooling Backward Pass](#average-pooling-backward-pass)
5. [Step-by-Step Numerical Walkthrough](#step-by-step-numerical-walkthrough)
6. [Complete From-Scratch NumPy Implementation](#complete-from-scratch-numpy-implementation)
7. [Key Architectural Takeaways](#key-architectural-takeaways)

---

## Core Intuition

In a standard Multi-Layer Perceptron (MLP), every weight connects one input neuron to one output neuron. In a **Convolutional Neural Network (CNN)**, two core properties change how gradients are computed:

1. **Local Connectivity:** Each output pixel only depends on a small local patch (receptive field) of the input.
2. **Weight Sharing:** The same filter (kernel) slides across the entire spatial dimension of the input.

Because a single filter weight affects *every* spatial location in the output feature map, **the gradient for a filter weight is the sum of gradients across all spatial positions where that weight was applied.**

---

## Forward Pass Recap

Consider a 2D single-channel input matrix `X` of shape `(H, W)` and a filter `K` of shape `(kH, kW)` with stride `S = 1` and padding `P = 0`.

The output feature map `Y` has dimensions:
* `H_out = H - kH + 1`
* `W_out = W - kW + 1`

At any spatial position `(i, j)` in the output `Y`:

```text
Y[i, j] = sum_m sum_n ( X[i + m, j + n] * K[m, n] ) + b
```

Where:
* `m` ranges from `0` to `kH - 1`
* `n` ranges from `0` to `kW - 1`
* `b` is the scalar bias for that filter

---

## Backward Pass: Convolutional Layer

Suppose the subsequent layer passes back the upstream gradient `dL/dY` (also called `delta_Y`) of shape `(H_out, W_out)`, representing how much the final loss `L` changes with respect to each element of `Y`.

We need to compute three gradients:
1. `dL/dK`: To update the filter weights.
2. `dL/db`: To update the bias.
3. `dL/dX`: To pass the error backward to the previous layer.

---

### 1. Gradient with Respect to Filters (dL/dK)

Using the chain rule, a specific weight `K[m, n]` contributes to every output element `Y[i, j]`. Therefore, we sum its contributions over all valid `(i, j)`:

```text
dL/dK[m, n] = sum_i sum_j ( (dL/dY[i, j]) * (dY[i, j] / dK[m, n]) )
```

Since `dY[i, j] / dK[m, n] = X[i + m, j + n]`:

```text
dL/dK[m, n] = sum_i sum_j ( X[i + m, j + n] * dL/dY[i, j] )
```

**Key Observation:**
This equation is mathematically identical to a **valid cross-correlation (convolution) between the input `X` and the upstream gradient `dL/dY`**, where `dL/dY` acts as the sliding filter!

---

### 2. Gradient with Respect to Bias (dL/db)

Since the bias `b` is added equally to every spatial position `(i, j)` in `Y`:

```text
dY[i, j] / db = 1
```

Summing over all output positions:

```text
dL/db = sum_i sum_j ( dL/dY[i, j] )
```

---

### 3. Gradient with Respect to Input (dL/dX)

Each input pixel `X[p, q]` participates in multiple sliding windows during the forward pass. Specifically, `X[p, q]` affects `Y[i, j]` whenever `p = i + m` and `q = j + n` (meaning `i = p - m` and `j = q - n`):

```text
dL/dX[p, q] = sum_m sum_n ( dL/dY[p - m, q - n] * K[m, n] )
```

**Key Observation:**
Notice the negative signs (`p - m` and `q - n`). This operation is a **Full Convolution** between the zero-padded upstream gradient `dL/dY` and the **180-degree rotated filter `rot180(K)`**:

```text
dL/dX = Full_Conv( pad(dL/dY, padding = kH - 1), rot180(K) )
```

*(Note: Flipping `K` horizontally and vertically converts cross-correlation into true mathematical convolution.)*

---

## Backward Pass: Pooling Layers

Pooling layers have **no learnable parameters** (`dL/dK` and `dL/db` do not exist). Their only job during backpropagation is routing `dL/dY` back to `dL/dX`.

### Max Pooling Backward Pass
* **Forward:** Selects the maximum value within each window and records its `(row, col)` index.
* **Backward:** Routes `100%` of the upstream gradient `dL/dY[i, j]` exclusively to the exact position that held the maximum value during the forward pass. All other positions in that window receive `0`.

```text
Input Patch:       Max Mask:         Upstream Grad:    Routed dL/dX:
[ 1   3 ]          [ 0   0 ]                           [ 0   0 ]
[ 9   2 ]   --->   [ 1   0 ]    *         5      --->  [ 5   0 ]
```

### Average Pooling Backward Pass
* **Forward:** Computes the mean of all elements in a window of size `kH × kW`.
* **Backward:** Distributes the upstream gradient equally across every element in the window by dividing by the window area (`kH * kW`).

```text
Upstream Grad:     Window Size: 2x2       Routed dL/dX:
                                          [ 2.0   2.0 ]
     8.0        ------------------->      [ 2.0   2.0 ]
```

---

## Step-by-Step Numerical Walkthrough

Let's compute a complete forward and backward pass by hand.

### Given Inputs
* **Input `X` (3×3):**
```text
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```
* **Filter `K` (2×2):**
```text
[ 1  0 ]
[ 0 -1 ]
```
* **Bias `b`:** `0`
* **Upstream Gradient `dL/dY` (2×2):**
```text
[ 1  2 ]
[ 3  4 ]
```

### Step 1: Forward Pass (`Y = X * K`)
* `Y[0, 0] = (1×1) + (2×0) + (4×0) + (5×-1) = 1 - 5 = -4`
* `Y[0, 1] = (2×1) + (3×0) + (5×0) + (6×-1) = 2 - 6 = -4`
* `Y[1, 0] = (4×1) + (5×0) + (7×0) + (8×-1) = 4 - 8 = -4`
* `Y[1, 1] = (5×1) + (6×0) + (8×0) + (9×-1) = 5 - 9 = -4`

```text
Y = [ -4  -4 ]
    [ -4  -4 ]
```

### Step 2: Filter Gradient (`dL/dK = X * dL/dY`)
Slide `dL/dY` (2×2) over `X` (3×3):
* `dL/dK[0, 0] = (1×1) + (2×2) + (4×3) + (5×4) = 1 + 4 + 12 + 20 = 37`
* `dL/dK[0, 1] = (2×1) + (3×2) + (5×3) + (6×4) = 2 + 6 + 15 + 24 = 47`
* `dL/dK[1, 0] = (4×1) + (5×2) + (7×3) + (8×4) = 4 + 10 + 21 + 32 = 67`
* `dL/dK[1, 1] = (5×1) + (6×2) + (8×3) + (9×4) = 5 + 12 + 24 + 36 = 77`

```text
dL/dK = [ 37  47 ]
        [ 67  77 ]
```

### Step 3: Bias Gradient (`dL/db`)
```text
dL/db = 1 + 2 + 3 + 4 = 10
```

### Step 4: Input Gradient (`dL/dX`)
1. Rotate `K` by 180 degrees:
```text
rot180(K) = [ -1  0 ]
            [  0  1 ]
```
2. Pad `dL/dY` with `kH - 1 = 1` zero on all sides (4×4):
```text
padded_dY = [ 0  0  0  0 ]
            [ 0  1  2  0 ]
            [ 0  3  4  0 ]
            [ 0  0  0  0 ]
```
3. Slide `rot180(K)` across `padded_dY` to produce `dL/dX` (3×3):
```text
dL/dX = [  1   2   0 ]
        [  3   3  -2 ]
        [  0  -3  -4 ]
```

---

## Complete From-Scratch NumPy Implementation

Below is a full multi-channel forward and backward implementation for `Conv2D` and `MaxPool2D` using only NumPy.

```python
import numpy as np


class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = kernel_size

        # He initialization
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.weights = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale
        self.bias = np.zeros((out_channels, 1))
        self.cache = None

    def forward(self, x):
        """
        x shape: (batch_size, in_channels, H, W)
        returns: (batch_size, out_channels, H_out, W_out)
        """
        self.cache = x
        N, C, H, W = x.shape
        H_out = H - self.k + 1
        W_out = W - self.k + 1

        out = np.zeros((N, self.out_channels, H_out, W_out))

        for n in range(N):
            for f in range(self.out_channels):
                for i in range(H_out):
                    for j in range(W_out):
                        patch = x[n, :, i:i + self.k, j:j + self.k]
                        out[n, f, i, j] = np.sum(patch * self.weights[f]) + self.bias[f, 0]
        return out

    def backward(self, dout, lr=0.01):
        """
        dout shape: (batch_size, out_channels, H_out, W_out)
        returns dx shape: (batch_size, in_channels, H, W)
        """
        x = self.cache
        N, C, H, W = x.shape
        _, F, H_out, W_out = dout.shape

        dx = np.zeros_like(x)
        dw = np.zeros_like(self.weights)
        db = np.zeros_like(self.bias)

        # Compute db
        db = np.sum(dout, axis=(0, 2, 3)).reshape(F, 1)

        # Compute dw and dx
        for n in range(N):
            for f in range(F):
                for i in range(H_out):
                    for j in range(W_out):
                        grad_val = dout[n, f, i, j]
                        patch = x[n, :, i:i + self.k, j:j + self.k]

                        # Accumulate filter gradient
                        dw[f] += patch * grad_val

                        # Accumulate input gradient
                        dx[n, :, i:i + self.k, j:j + self.k] += self.weights[f] * grad_val

        # Average gradients over batch and update parameters
        self.weights -= lr * (dw / N)
        self.bias -= lr * (db / N)

        return dx


class MaxPool2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride
        self.cache = None

    def forward(self, x):
        self.cache = x
        N, C, H, W = x.shape
        H_out = (H - self.pool_size) // self.stride + 1
        W_out = (W - self.pool_size) // self.stride + 1

