# Backpropagation Through Time (BPTT) in Recurrent Neural Networks

An end-to-end guide covering the intuition, mathematical formulation, failure modes, and from-scratch vs. framework implementations of **Backpropagation Through Time (BPTT)** for Recurrent Neural Networks (RNNs).

---

## Table of Contents
- [1. Overview](#1-overview)
- [2. Forward Pass Equations](#2-forward-pass-equations)
- [3. Mathematical Derivation of BPTT](#3-mathematical-derivation-of-bptt)
  - [Output Layer Gradients](#output-layer-gradients)
  - [Recurrent & Input Weight Gradients](#recurrent--input-weight-gradients)
  - [Why Vanishing & Exploding Gradients Happen](#why-vanishing--exploding-gradients-happen)
- [4. Practical Mitigations](#4-practical-mitigations)
- [5. End-to-End NumPy Implementation (From Scratch)](#5-end-to-end-numpy-implementation-from-scratch)
- [6. TensorFlow / Keras Implementation](#6-tensorflow--keras-implementation)
- [7. PyTorch Implementation](#7-pytorch-implementation)
- [8. Summary Cheat Sheet](#8-summary-cheat-sheet)

---

## 1. Overview

Unlike feedforward neural networks, an RNN processes sequential data x₁, x₂, ..., x_T by maintaining a hidden state h_t that acts as memory across time steps. Because the **same weight matrices** (W_xh, W_hh, W_hy) are reused at every time step, standard backpropagation cannot be applied directly to the cyclic graph.

**Backpropagation Through Time (BPTT)** solves this by:
1. **Unrolling** the RNN across all T time steps into a deep feedforward computational graph with shared weights.
2. **Computing the forward pass** step-by-step while caching intermediate activations (h_t).
3. **Applying the chain rule backward** from t = T down to t = 1 and **summing the gradients** across every time step where each shared parameter was used.

---

## 2. Forward Pass Equations

At each time step t ∈ {1, 2, ..., T}, a vanilla RNN computes:

    a_t = W_xh · x_t + W_hh · h_(t-1) + b_h
    h_t = tanh(a_t)
    y_hat_t = W_hy · h_t + b_y

Where:
- **x_t** (shape: D × 1): Input vector at time t
- **h_t** (shape: H × 1): Hidden state at time t (initialized with h₀ = 0)
- **y_hat_t** (shape: O × 1): Predicted output at time t
- **W_xh** (H × D), **W_hh** (H × H), **W_hy** (O × H): Shared weight matrices
- **b_h** (H × 1), **b_y** (O × 1): Shared bias vectors

For a **many-to-many** task, the total sequence loss is the sum of losses at every time step:

    L = ∑ (from t=1 to T) L_t(y_hat_t, y_t)

*(For a **many-to-one** task, loss is only evaluated at the final step: L = L_T(y_hat_T, y_T).)*

---

## 3. Mathematical Derivation of BPTT

Because weights are shared across time, the total gradient of the loss L with respect to any parameter θ is the sum of its contributions from all time steps:

    ∂L / ∂θ = ∑ (from t=1 to T) ∂L_t / ∂θ

### Output Layer Gradients
W_hy and b_y only affect the output at the current step t (no temporal dependency):

    ∂L / ∂W_hy = ∑ (from t=1 to T) (∂L_t / ∂y_hat_t) · h_tᵀ
    ∂L / ∂b_y  = ∑ (from t=1 to T) (∂L_t / ∂y_hat_t)

### Recurrent & Input Weight Gradients
W_hh and W_xh influence L_t not only through h_t, but also through every earlier hidden state h₁, h₂, ..., h_(t-1):

    ∂L_t / ∂W_hh = ∑ (from k=1 to t) (∂L_t / ∂h_t) · [ ∏ (from j=k+1 to t) (∂h_j / ∂h_(j-1)) ] · (∂⁺h_k / ∂W_hh)
    ∂L_t / ∂W_xh = ∑ (from k=1 to t) (∂L_t / ∂h_t) · [ ∏ (from j=k+1 to t) (∂h_j / ∂h_(j-1)) ] · (∂⁺h_k / ∂W_xh)

Where (∂⁺h_k / ∂W) denotes the **immediate (direct)** derivative holding h_(k-1) constant, and each single-step state Jacobian is:

    ∂h_j / ∂h_(j-1) = diag(1 - h_j²) · W_hh

In practice, we compute this cleanly in O(T) backward steps by maintaining a running hidden-state gradient δh_t = ∂L / ∂h_t:

    δh_t = W_hyᵀ · (∂L_t / ∂y_hat_t) + W_hhᵀ · δa_(t+1)
    δa_t = δh_t ⊙ (1 - h_t²)

    ∂L / ∂W_hh = ∑ (from t=1 to T) δa_t · h_(t-1)ᵀ
    ∂L / ∂W_xh = ∑ (from t=1 to T) δa_t · x_tᵀ
    ∂L / ∂b_h  = ∑ (from t=1 to T) δa_t

*(Note: ⊙ denotes element-wise Hadamard multiplication.)*

### Why Vanishing & Exploding Gradients Happen
Notice the repeated Jacobian product across (t - k) steps:

    ∏ (from j=k+1 to t) (∂h_j / ∂h_(j-1)) = ∏ (from j=k+1 to t) diag(1 - h_j²) · W_hh

- **Vanishing Gradients (λ_max < 1):** Since 0 ≤ 1 - tanh²(a_j) ≤ 1, if the largest singular value of W_hh is ≤ 1, the product decays exponentially toward 0 as (t - k) grows. The network fails to learn long-range dependencies.
- **Exploding Gradients (λ_max > 1):** If the largest singular value of W_hh is > 1, the product grows exponentially, causing huge weight updates and NaN losses.

---

## 4. Practical Mitigations

| Challenge | Solution | How It Works |
| :--- | :--- | :--- |
| **Exploding Gradients** | **Gradient Clipping** | Rescales the gradient vector if its L2 norm exceeds a threshold τ: `g ← (τ / ||g||) * g` |
| **High Memory / Long Sequences** | **Truncated BPTT (TBPTT)** | Carries h_t forward across the whole sequence, but only backpropagates for a fixed window of k steps |
| **Vanishing Gradients** | **Gated Architectures (LSTM / GRU)** | Introduces additive cell-state highways (`∂c_t / ∂c_(t-1) ≈ f_t`) that preserve gradient flow |
| **Unstable Early Training** | **Orthogonal Initialization** | Initializes W_hh as an orthogonal matrix so its eigenvalues start near 1 |

---

## 5. End-to-End NumPy Implementation (From Scratch)

This standalone script trains a **many-to-many** vanilla RNN on a sequence task using explicit forward unrolling, backward time-step accumulation, and L2 gradient norm clipping.

~~~python
import numpy as np

np.random.seed(42)

# 1. Synthetic Sequence Dataset (Many-to-Many: shift/accumulate pattern)
T = 6   # Sequence length
D = 3   # Input feature dimension
H = 8   # Hidden state dimension
O = 2   # Output dimension

X = np.random.randn(T, D)
Y = np.tanh(X @ np.random.randn(D, O))  # Target sequence of shape (T, O)

# 2. Initialize Shared Weights (Orthogonal init for W_hh)
W_xh = np.random.randn(H, D) * 0.1
Q, _ = np.linalg.qr(np.random.randn(H, H))
W_hh = Q
b_h  = np.zeros((H, 1))

W_hy = np.random.randn(O, H) * 0.1
b_y  = np.zeros((O, 1))


def clip_gradients(grads, max_norm=5.0):
    total_norm = np.sqrt(sum(np.sum(g ** 2) for g in grads))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for g in grads:
            g *= scale


lr = 0.02
epochs = 300

for epoch in range(1, epochs + 1):
    # --- FORWARD PASS ---
    h = {-1: np.zeros((H, 1))}
    y_hat = {}
    loss = 0.0

    for t in range(T):
        x_t = X[t].reshape(D, 1)
        y_t = Y[t].reshape(O, 1)

        h[t] = np.tanh(W_xh @ x_t + W_hh @ h[t - 1] + b_h)
        y_hat[t] = W_hy @ h[t] + b_y
        loss += 0.5 * np.sum((y_hat[t] - y_t) ** 2)

    # --- BACKWARD PASS THROUGH TIME (BPTT) ---
    dW_xh = np.zeros_like(W_xh)
    dW_hh = np.zeros_like(W_hh)
    db_h  = np.zeros_like(b_h)
    dW_hy = np.zeros_like(W_hy)
    db_y  = np.zeros_like(b_y)

    dh_next = np.zeros((H, 1))  # Gradient flowing from t+1 to t

    for t in reversed(range(T)):
        x_t = X[t].reshape(D, 1)
        y_t = Y[t].reshape(O, 1)

        # 1. Output layer gradients at step t
        dy = y_hat[t] - y_t
        dW_hy += dy @ h[t].T
        db_y  += dy

        # 2. Total gradient entering h[t] (from output y_hat[t] + future state h[t+1])
        dh = W_hy.T @ dy + dh_next

        # 3. Backprop through tanh nonlinearity
        da = dh * (1.0 - h[t] ** 2)

        # 4. Accumulate gradients for shared recurrent & input parameters
        db_h  += da
        dW_xh += da @ x_t.T
        dW_hh += da @ h[t - 1].T

        # 5. Pass gradient backward to h[t-1]
        dh_next = W_hh.T @ da

    # Gradient clipping
    grads = [dW_xh, dW_hh, db_h, dW_hy, db_y]
    clip_gradients(grads, max_norm=5.0)

    # SGD Parameter Update
    for param, grad in zip([W_xh, W_hh, b_h, W_hy, b_y], grads):
        param -= lr * grad

    if epoch % 50 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Loss: {loss:.6f}")
~~~

---

## 6. TensorFlow / Keras Implementation

In Keras, `SimpleRNN` with `return_sequences=True` executes full BPTT automatically, and `clipnorm` in the optimizer applies L2 gradient norm clipping during every backward pass.

~~~python
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Input shape: (batch_size=1, timesteps=6, features=3)
X_batch = np.random.randn(1, 6, 3).astype(np.float32)
Y_batch = np.random.randn(1, 6, 2).astype(np.float32)

model = Sequential([
    SimpleRNN(
        units=8,
        activation="tanh",
        recurrent_initializer="orthogonal",
        return_sequences=True,
        input_shape=(6, 3),
    ),
    Dense(2),
])

# clipnorm=1.0 prevents exploding gradients during BPTT
optimizer = tf.keras.optimizers.Adam(learning_rate=0.02, clipnorm=1.0)
model.compile(optimizer=optimizer, loss="mse")

model.fit(X_batch, Y_batch, epochs=300, verbose=0)
print("Final Keras MSE:", model.evaluate(X_batch, Y_batch, verbose=0))
~~~

---

## 7. PyTorch Implementation

PyTorch builds the unrolled computation graph dynamically during the forward pass and executes BPTT when `loss.backward()` is called.

~~~python
import torch
import torch.nn as nn

torch.manual_seed(42)

# Shape: (batch_size=1, timesteps=6, features=3)
X = torch.randn(1, 6, 3)
Y = torch.randn(1, 6, 2)


class VanillaRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.rnn = nn.RNN(input_dim, hidden_dim, nonlinearity="tanh", batch_first=True)
        nn.init.orthogonal_(self.rnn.weight_hh_l0)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h_seq, _ = self.rnn(x)   # h_seq: (batch, T, hidden_dim)
        return self.fc(h_seq)    # out:   (batch, T, output_dim)


