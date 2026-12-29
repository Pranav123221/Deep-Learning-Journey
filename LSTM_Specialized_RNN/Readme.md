# Long Short-Term Memory (LSTM): End-to-End Guide & Implementation

An **end-to-end repository guide** covering the theory, mathematical architecture, and full implementation of **Long Short-Term Memory (LSTM)** networks in PyTorch and TensorFlow/Keras.

---

## Table of Contents
1. [Overview & Motivation](#overview--motivation)
2. [LSTM Architecture & Math](#lstm-architecture--math)
3. [LSTM vs. Vanilla RNN vs. GRU](#lstm-vs-vanilla-rnn-vs-gru)
4. [End-to-End PyTorch Implementation](#end-to-end-pytorch-implementation)
5. [End-to-End TensorFlow/Keras Implementation](#end-to-end-tensorflowkeras-implementation)
6. [Training Best Practices](#training-best-practices)

---

## Overview & Motivation

Standard Recurrent Neural Networks (RNNs) struggle to learn long-range dependencies due to the **vanishing and exploding gradient problems** during Backpropagation Through Time (BPTT).

**LSTMs** solve this by introducing a dedicated **Cell State (\(C_t\))**—an information highway that runs straight down the sequence—regulated by three learned gating mechanisms:
* **Forget Gate (\(f_t\)):** Decides what past information to discard from the cell state.
* **Input Gate (\(i_t\)):** Decides what new information to store in the cell state.
* **Output Gate (\(o_t\)):** Decides what part of the cell state to expose as the hidden state (\(h_t\)).

---

## LSTM Architecture & Math

At each time step t, given the current input \(x_t\), previous hidden state \(h_{t-1}\), and previous cell state \(C_{t-1}\):

### 1. Forget Gate
\[f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)\]

### 2. Input Gate & Candidate Cell State
\[i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)\]
\[\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)\]

### 3. Cell State Update
\[C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t\]

### 4. Output Gate & Hidden State Update
\[o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)\]
\[h_t = o_t \odot \tanh(C_t)\]

*(Where σ is the sigmoid function and \(\odot\) denotes element-wise Hadamard multiplication.)*

---

## LSTM vs. Vanilla RNN vs. GRU

| Feature | Vanilla RNN | LSTM | GRU |
| :--- | :--- | :--- | :--- |
| **Internal States** | Hidden state (\(h_t\)) | Hidden state (\(h_t\)) + Cell state (\(C_t\)) | Hidden state (\(h_t\)) |
| **Number of Gates** | 0 | 3 (Forget, Input, Output) | 2 (Reset, Update) |
| **Long-Range Memory** | Weak (vanishing gradients) | Strong | Strong |
| **Parameter Count** | Low | High (~4x RNN) | Medium (~3x RNN) |
| **Best Use Case** | Very short sequences | Complex, long sequences (NLP, time series) | Faster training on medium/large datasets |

---

## End-to-End PyTorch Implementation

Below is a complete, runnable pipeline for sequence classification (e.g., sentiment analysis) using `torch.nn.LSTM`.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. Hyperparameters
VOCAB_SIZE = 5000
EMBED_DIM = 64
HIDDEN_DIM = 128
OUTPUT_DIM = 1
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Synthetic Dataset (Replace with real tokenized text/sequences)
X_train = torch.randint(1, VOCAB_SIZE, (1000, 50))  # (num_samples, seq_len)
y_train = torch.randint(0, 2, (1000, 1)).float()

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)

# 3. LSTM Model Definition
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        
        # lstm_out: (batch_size, seq_len, hidden_dim)
        # hidden: (num_layers, batch_size, hidden_dim)
        lstm_out, (hidden, cell) = self.lstm(embedded)
        
        # Extract the final layer's last hidden state
        last_hidden = self.dropout(hidden[-1])  # (batch_size, hidden_dim)
        logits = self.fc(last_hidden)
        return logits

model = LSTMClassifier(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, OUTPUT_DIM, NUM_LAYERS, DROPOUT).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# 4. Training Loop with Gradient Clipping
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        predictions = model(batch_x)
        loss = criterion(predictions, batch_y)
        loss.backward()
        
        # Prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss / len(train_loader):.4f}")

# 5. Inference
model.eval()
with torch.no_grad():
    sample_input = torch.randint(1, VOCAB_SIZE, (1, 50)).to(device)
    prob = torch.sigmoid(model(sample_input)).item()
    print(f"Predicted Probability: {prob:.4f}")
```

---

## End-to-End TensorFlow/Keras Implementation

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Hyperparameters
VOCAB_SIZE = 5000
EMBED_DIM = 64
HIDDEN_DIM = 128
MAX_LEN = 50

# 2. Synthetic Data
X_train = np.random.randint(1, VOCAB_SIZE, size=(1000, MAX_LEN))
y_train = np.random.randint(0, 2, size=(1000, 1))

# 3. Build Stacked LSTM Model
model = models.Sequential([
    layers.Input(shape=(MAX_LEN,)),
    layers.Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, mask_zero=True),
    layers.LSTM(HIDDEN_DIM, return_sequences=True, dropout=0.2),
    layers.LSTM(HIDDEN_DIM // 2, return_sequences=False, dropout=0.2),
    layers.Dense(1, activation="sigmoid")
])

# 4. Compile & Train
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0)
model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])

model.fit(X_train, y_train, batch_size=32, epochs=5, validation_split=0.2)
```

---

## Training Best Practices

* **Gradient Clipping:** Always apply gradient clipping (`clip_grad_norm_` in PyTorch or `clipnorm` in Keras) to safeguard against exploding gradients on long sequences.
* **Padding & Masking:** When batching variable-length sequences, pad shorter inputs and use `pack_padded_sequence` (PyTorch) or `mask_zero=True` (Keras) so padding tokens do not corrupt the cell state.
* **Bidirectional LSTMs:** Set `bidirectional=True` (PyTorch) or wrap in `layers.Bidirectional(...)` (Keras) for tasks where full sequence context is available (e.g., text classification, NER), avoiding it for causal forecasting.
* **Forget Gate Bias Initialization:** Initializing the forget gate bias $b_f$ to `1.0` helps the network retain memory early in training before weights converge.
