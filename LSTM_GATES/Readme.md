# Long Short-Term Memory (LSTM) Gates: End-to-End Guide

An end-to-end technical guide and implementation reference for **Long Short-Term Memory (LSTM)** networks and their internal gating mechanisms.

---

## 1. Overview & Motivation

Standard Recurrent Neural Networks (RNNs) struggle to learn long-range dependencies due to the **vanishing and exploding gradient problems** during Backpropagation Through Time (BPTT). Because gradients are multiplied repeatedly by the recurrent weight matrix across time steps, signals from early time steps either shrink to zero or blow up.

**LSTMs** (Hochreiter & Schmidhuber, 1997) solve this by introducing:
1. **The Cell State (C_t):** A dedicated memory highway running through the entire sequence with only minor linear interactions, allowing gradients to flow unchanged across many time steps.
2. **Three Regulatory Gates:** Neural network layers with sigmoid activations that learn when to keep, discard, or expose information in the cell state.

---

## 2. Core Components & Equations

At each time step `t`, an LSTM cell takes three inputs:
* `x_t`: Current input vector of shape `(input_size,)`
* `h_(t-1)`: Previous hidden state (short-term memory) of shape `(hidden_size,)`
* `C_(t-1)`: Previous cell state (long-term memory) of shape `(hidden_size,)`

And outputs two updated states:
* `h_t`: Current hidden state
* `C_t`: Current cell state

### Notation
* `σ(z)`: Sigmoid activation function `1 / (1 + e^(-z))`, outputs values in `(0, 1)`
* `tanh(z)`: Hyperbolic tangent activation function, outputs values in `(-1, 1)`
* `[h_(t-1), x_t]`: Concatenation of previous hidden state and current input
* `⊙`: Element-wise multiplication (Hadamard product)
* `W_f, W_i, W_c, W_o`: Weight matrices for each gate
* `b_f, b_i, b_c, b_o`: Bias vectors for each gate

---

### Step 1: Forget Gate (`f_t`)
**Purpose:** Decides what information to throw away from the previous cell state `C_(t-1)`.
* Output near `0` = Completely forget this component.
* Output near `1` = Completely keep this component.

```text
f_t = σ(W_f · [h_(t-1), x_t] + b_f)
```

---

### Step 2: Input Gate (`i_t`) & Candidate Cell State (`C̃_t`)
**Purpose:** Decides what new information to store in the cell state.

1. **Input Gate (`i_t`):** Determines which values will be updated (`0` to `1`).
2. **Candidate Cell State (`C̃_t`):** Creates a vector of new candidate values (`-1` to `1`) that could be added to the state.

```text
i_t = σ(W_i · [h_(t-1), x_t] + b_i)
C̃_t = tanh(W_c · [h_(t-1), x_t] + b_c)
```

---

### Step 3: Cell State Update (`C_t`)
**Purpose:** Updates the old cell state `C_(t-1)` into the new cell state `C_t`.
* Multiplies old state by `f_t` (forgetting irrelevant parts).
* Adds `i_t ⊙ C̃_t` (adding scaled new candidate values).

```text
C_t = (f_t ⊙ C_(t-1)) + (i_t ⊙ C̃_t)
```

---

### Step 4: Output Gate (`o_t`) & Hidden State (`h_t`)
**Purpose:** Decides what part of the updated cell state will be output as the new hidden state `h_t`.
* `o_t` filters the cell state.
* `tanh(C_t)` pushes cell state values between `-1` and `1`.

```text
o_t = σ(W_o · [h_(t-1), x_t] + b_o)
h_t = o_t ⊙ tanh(C_t)
```

---

## 3. Gate Summary Table

| Component | Symbol | Activation | Output Range | Primary Role |
| :--- | :--- | :--- | :--- | :--- |
| **Forget Gate** | `f_t` | Sigmoid (`σ`) | `(0, 1)` | Filters out irrelevant past memory from `C_(t-1)` |
| **Input Gate** | `i_t` | Sigmoid (`σ`) | `(0, 1)` | Controls how much new information enters `C_t` |
| **Candidate State** | `C̃_t` | `tanh` | `(-1, 1)` | Proposes new memory values based on `x_t` and `h_(t-1)` |
| **Cell State** | `C_t` | Linear + `⊙` | Unbounded | Long-term memory conveyor belt across time steps |
| **Output Gate** | `o_t` | Sigmoid (`σ`) | `(0, 1)` | Controls how much of `C_t` is exposed to `h_t` |
| **Hidden State** | `h_t` | `tanh` + `⊙` | `(-1, 1)` | Short-term memory & output passed to next step/layer |

---

## 4. Parameter Count Formula

For an LSTM layer with input dimension `d` and hidden dimension `h`, there are **4 sets of weights and biases** (`f`, `i`, `c`, `o`):

```text
Total Parameters = 4 × [ (h × d) + (h × h) + h ]
                 = 4 × h × (d + h + 1)
```

* `h × d`: Input-to-hidden weights (`W_ih`)
* `h × h`: Hidden-to-hidden recurrent weights (`W_hh`)
* `h`: Bias terms (`b_ih + b_hh` combined)

---

## 5. Implementation From Scratch (NumPy)

```python
import numpy as np

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

class LSTMCellNumPy:
    def __init__(self, input_size, hidden_size, seed=42):
        rng = np.random.default_rng(seed)
        self.input_size = input_size
        self.hidden_size = hidden_size
        concat_size = input_size + hidden_size

        # Xavier/Glorot initialization
        scale = np.sqrt(1.0 / concat_size)
        self.W_f = rng.normal(0, scale, (hidden_size, concat_size))
        self.b_f = np.ones((hidden_size, 1))  # Forget bias initialized to 1

        self.W_i = rng.normal(0, scale, (hidden_size, concat_size))
        self.b_i = np.zeros((hidden_size, 1))

        self.W_c = rng.normal(0, scale, (hidden_size, concat_size))
        self.b_c = np.zeros((hidden_size, 1))

        self.W_o = rng.normal(0, scale, (hidden_size, concat_size))
        self.b_o = np.zeros((hidden_size, 1))

    def step(self, x_t, h_prev, c_prev):
        """
        Single time-step forward pass.
        x_t:    shape (input_size, 1)
        h_prev: shape (hidden_size, 1)
        c_prev: shape (hidden_size, 1)
        """
        concat = np.vstack((h_prev, x_t))  # (hidden_size + input_size, 1)

        # 1. Forget gate
        f_t = sigmoid(self.W_f @ concat + self.b_f)

        # 2. Input gate & candidate cell state
        i_t = sigmoid(self.W_i @ concat + self.b_i)
        c_tilde = np.tanh(self.W_c @ concat + self.b_c)

        # 3. Update cell state
        c_t = (f_t * c_prev) + (i_t * c_tilde)

        # 4. Output gate & hidden state
        o_t = sigmoid(self.W_o @ concat + self.b_o)
        h_t = o_t * np.tanh(c_t)

        cache = {"f_t": f_t, "i_t": i_t, "c_tilde": c_tilde, "o_t": o_t}
        return h_t, c_t, cache

    def forward(self, x_seq):
        """
        Full sequence forward pass.
        x_seq: shape (seq_len, input_size)
        """
        seq_len = x_seq.shape[0]
        h_t = np.zeros((self.hidden_size, 1))
        c_t = np.zeros((self.hidden_size, 1))

        hidden_states = []
        for t in range(seq_len):
            x_t = x_seq[t].reshape(self.input_size, 1)
            h_t, c_t, _ = self.step(x_t, h_t, c_t)
            hidden_states.append(h_t.flatten())

        return np.array(hidden_states), h_t.flatten(), c_t.flatten()

# Example Usage
if __name__ == "__main__":
    seq_len, input_size, hidden_size = 5, 3, 4
    x_dummy = np.random.randn(seq_len, input_size)

    lstm = LSTMCellNumPy(input_size=input_size, hidden_size=hidden_size)
    all_h, last_h, last_c = lstm.forward(x_dummy)

    print("All hidden states shape:", all_h.shape)  # (5, 4)
    print("Final hidden state shape:", last_h.shape)  # (4,)
    print("Final cell state shape:", last_c.shape)    # (4,)
```

---

## 6. Production Implementations

### PyTorch (`torch.nn.LSTM`)
```python
import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        # out shape: (batch_size, seq_len, hidden_size)
        # h_n, c_n shapes: (num_layers, batch_size, hidden_size)
        out, (h_n, c_n) = self.lstm(x)
        logits = self.fc(out[:, -1, :])  # Take final time step
        return logits

# Verify parameter count: 4 * 16 * (10 + 16 + 1) = 1728
model = LSTMClassifier(input_size=10, hidden_size=16, num_layers=1, num_classes=2)
sample_input = torch.randn(8, 20, 10)  # (batch=8, seq_len=20, features=10)
output = model(sample_input)
print("PyTorch output shape:", output.shape)  # torch.Size([8, 2])
```

### TensorFlow / Keras (`tf.keras.layers.LSTM`)
```python
import tensorflow as tf
from tensorflow.keras import layers, models

def build_lstm_model(seq_len, input_size, hidden_size, num_classes):
    model = models.Sequential([
        layers.Input(shape=(seq_len, input_size)),
        layers.LSTM(hidden_size, return_sequences=False, return_state=False),
        layers.Dense(num_classes)
    ])
    return model

keras_model = build_lstm_model(seq_len=20, input_size=10, hidden_size=16, num_classes=2)
sample_x = tf.random.normal((8, 20, 10))
preds = keras_model(sample_x)
print("Keras output shape:", preds.shape)  # (8, 2)
```

---

## 7. Training Best Practices & Caveats

* **Initialize Forget Gate Bias to `1.0`:** By default, random weights produce `f_t ≈ 0.5`, causing the cell state to decay exponentially (`0.5^t`) early in training. Setting `b_f = 1.0` encourages remembering by default until the network learns what to forget (Jozefowicz et al., 2015).
* **Gradient Clipping:** While LSTMs solve vanishing gradients via the additive cell state path (`C_t`), exploding gradients can still occur. Always apply gradient clipping (`torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`).
