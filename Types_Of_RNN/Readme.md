# Types of Recurrent Neural Networks (RNNs)

Recurrent Neural Networks (RNNs) are designed to process sequential data by maintaining an internal hidden state (memory) across time steps. Depending on the structure of the inputs and outputs—as well as the internal gating mechanisms—RNNs are categorized by **sequence architecture** and **cell architecture**.

---

## Table of Contents
1. [Classification by Sequence Architecture (Input-to-Output Mapping)](#1-classification-by-sequence-architecture-input-to-output-mapping)
   - [One-to-One](#11-one-to-one)
   - [One-to-Many](#12-one-to-many)
   - [Many-to-One](#13-many-to-one)
   - [Many-to-Many (Synchronized)](#14-many-to-many-synchronized)
   - [Many-to-Many (Encoder-Decoder / Asynchronized)](#15-many-to-many-encoder-decoder--asynchronized)
2. [Classification by Internal Cell Architecture](#2-classification-by-internal-cell-architecture)
   - [Vanilla (Simple) RNN](#21-vanilla-simple-rnn)
   - [Long Short-Term Memory (LSTM)](#22-long-short-term-memory-lstm)
   - [Gated Recurrent Unit (GRU)](#23-gated-recurrent-unit-gru)
   - [Bidirectional RNN (BiRNN)](#24-bidirectional-rnn-birnn)
   - [Deep (Stacked) RNN](#25-deep-stacked-rnn)
3. [Summary Comparison Table](#3-summary-comparison-table)
4. [PyTorch Implementation Examples](#4-pytorch-implementation-examples)

---

## 1. Classification by Sequence Architecture (Input-to-Output Mapping)

RNNs can handle variable-length sequences by changing how inputs (`x`) map to outputs (`y`) over time steps (`t = 1, 2, ..., T`).

### 1.1 One-to-One
- **Structure:** Fixed-size input -> Fixed-size output (`x → y`).
- **Description:** Standard feedforward neural network behavior without sequential recurrence. Included as the baseline architecture.
- **Use Cases:** Image classification, tabular binary classification.

### 1.2 One-to-Many
- **Structure:** Single fixed input -> Sequence of outputs (`x → y₁, y₂, ..., yₜ`).
- **Description:** The model takes one input vector (often passed at `t = 1` or repeated at every step) and generates a sequence until an end-of-sequence token is produced.
- **Use Cases:** Image captioning (Image -> Sentence), music generation from a single genre/note seed.

### 1.3 Many-to-One
- **Structure:** Sequence of inputs -> Single fixed output (`x₁, x₂, ..., xₜ → y`).
- **Description:** The network reads an entire sequence step-by-step, updating its hidden state, and produces a single prediction only at the final time step `T`.
- **Use Cases:** Sentiment analysis (Movie review -> Positive/Negative), spam detection, video activity classification.

### 1.4 Many-to-Many (Synchronized)
- **Structure:** Sequence of inputs -> Sequence of outputs of equal length (`x₁, x₂, ..., xₜ → y₁, y₂, ..., yₜ`).
- **Description:** At every time step `t`, the network consumes `xₜ` and immediately outputs `yₜ`. Input length equals output length.
- **Use Cases:** Named Entity Recognition (NER), Part-of-Speech (POS) tagging, frame-by-frame video labeling.

### 1.5 Many-to-Many (Encoder-Decoder / Asynchronized)
- **Structure:** Sequence of inputs -> Sequence of outputs of different length (`x₁, ..., xₙ → y₁, ..., yₘ`).
- **Description:** Consists of two RNNs:
  1. **Encoder:** Reads the full input sequence (`N` steps) and compresses it into a final context vector `hₙ`.
  2. **Decoder:** Takes the context vector and generates the output sequence (`M` steps) one token at a time.
- **Use Cases:** Machine translation (English -> Hindi/French), text summarization, conversational chatbots.

---

## 2. Classification by Internal Cell Architecture

### 2.1 Vanilla (Simple) RNN
- **Mechanism:** Uses a single `tanh` activation layer to combine the current input `xₜ` and previous hidden state `hₜ₋₁`.
- **Update Formula:**
  `hₜ = tanh(Wₓₕ · xₜ + Wₕₕ · hₜ₋₁ + bₕ)`
  `yₜ = Wₕᵧ · hₜ + bᵧ`
- **Limitation:** Suffers from **vanishing and exploding gradients** during Backpropagation Through Time (BPTT), making it unable to learn long-term dependencies beyond ~10–15 steps.

### 2.2 Long Short-Term Memory (LSTM)
- **Mechanism:** Introduces a dedicated **Cell State (`Cₜ`)** acting as a memory highway, regulated by three multiplicative gates (`σ` = sigmoid):
  1. **Forget Gate (`fₜ`):** Decides what information to discard from `Cₜ₋₁`.
     `fₜ = σ(Wf · [hₜ₋₁, xₜ] + bf)`
  2. **Input Gate (`iₜ`):** Decides what new candidate information (`C̃ₜ`) to store.
     `iₜ = σ(Wi · [hₜ₋₁, xₜ] + bi)`
     `C̃ₜ = tanh(Wc · [hₜ₋₁, xₜ] + bc)`
  3. **Cell State Update:**
     `Cₜ = (fₜ ⊙ Cₜ₋₁) + (iₜ ⊙ C̃ₜ)`  *(where `⊙` is element-wise multiplication)*
  4. **Output Gate (`oₜ`):** Decides what part of the cell state becomes the hidden state `hₜ`.
     `oₜ = σ(Wo · [hₜ₋₁, xₜ] + bo)`
     `hₜ = oₜ ⊙ tanh(Cₜ)`
- **Advantage:** Solves the vanishing gradient problem via additive cell state updates, capturing long-range dependencies effectively.

### 2.3 Gated Recurrent Unit (GRU)
- **Mechanism:** A streamlined variant of LSTM that merges the cell state and hidden state into a single vector `hₜ` and uses only **two gates**:
  1. **Reset Gate (`rₜ`):** Controls how much past information to forget.
     `rₜ = σ(Wr · [hₜ₋₁, xₜ] + br)`
  2. **Update Gate (`zₜ`):** Balances between keeping the previous hidden state and adopting the new candidate state.
     `zₜ = σ(Wz · [hₜ₋₁, xₜ] + bz)`
  3. **Candidate & Final Hidden State:**
     `h̃ₜ = tanh(Wh · [rₜ ⊙ hₜ₋₁, xₜ] + bh)`
     `hₜ = (1 - zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ`
- **Advantage:** Fewer parameters than LSTM, faster training, and comparable performance on medium-sized datasets.

### 2.4 Bidirectional RNN (BiRNN / BiLSTM / BiGRU)
- **Mechanism:** Runs two independent recurrent layers in opposite directions over the sequence:
  - **Forward Layer (`h⃗ₜ`):** Processes from `t = 1` to `T`.
  - **Backward Layer (`h⃖ₜ`):** Processes from `t = T` down to `1`.
  - **Combined Representation:** `hₜ = [h⃗ₜ ; h⃖ₜ]` (concatenation).
- **Advantage:** Provides both past and future context at every time step. Cannot be used for real-time autoregressive generation where future tokens are unknown.

### 2.5 Deep (Stacked) RNN
- **Mechanism:** Stacks multiple recurrent layers (`L ≥ 2`) vertically. The hidden state output `hₜ⁽ˡ⁾` of layer `l` serves as the input sequence to layer `l + 1`.
- **Advantage:** Learns hierarchical temporal representations (lower layers capture local syntax/patterns; upper layers capture high-level semantics).

---

## 3. Summary Comparison Table

| Architecture | Gates / States | Parameter Count | Long-Term Memory | Best Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla RNN** | 0 gates, 1 state (`hₜ`) | Lowest (`1x`) | Poor (vanishing gradients) | Very short sequences, baseline testing |
| **GRU** | 2 gates, 1 state (`hₜ`) | Medium (`3x`) | Strong | Smaller datasets, faster training needs |
| **LSTM** | 3 gates, 2 states (`hₜ, Cₜ`) | Highest (`4x`) | Very Strong | Complex, long sequences (NLP, time series) |
| **BiLSTM / BiGRU** | Forward + Backward pass | Double (`2x` base) | Very Strong (full context) | NER, sentiment analysis, offline transcription |

---

## 4. PyTorch Implementation Examples

```python
import torch
import torch.nn as nn

# Hyperparameters
batch_size = 16
seq_len = 20
input_size = 64
hidden_size = 128
num_classes = 2

# Dummy sequential input: shape (batch_size, seq_len, input_size)
x = torch.randn(batch_size, seq_len, input_size)

# 1. Vanilla RNN (Many-to-One)
vanilla_rnn = nn.RNN(input_size, hidden_size, batch_first=True)
out_rnn, h_n = vanilla_rnn(x)
logits_rnn = nn.Linear(hidden_size, num_classes)(h_n[-1])

# 2. LSTM (Many-to-One)
lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
out_lstm, (h_n, c_n) = lstm(x)
logits_lstm = nn.Linear(hidden_size, num_classes)(h_n[-1])

# 3. GRU (Many-to-One)
gru = nn.GRU(input_size, hidden_size, batch_first=True)
out_gru, h_n = gru(x)
logits_gru = nn.Linear(hidden_size, num_classes)(h_n[-1])

# 4. Bidirectional Stacked LSTM (Many-to-Many Synchronized)
bi_lstm = nn.LSTM(
    input_size=input_size,
    hidden_size=hidden_size,
    num_layers=2,
    bidirectional=True,
    batch_first=True
)
out_bi, _ = bi_lstm(x)  # Shape: (batch_size, seq_len, hidden_size * 2)
token_logits = nn.Linear(hidden_size * 2, num_classes)(out_bi)

print("Many-to-One Output Shape:", logits_lstm.shape)      # torch.Size([16, 2])
print("Many-to-Many Output Shape:", token_logits.shape)   # torch.Size([16, 20, 2])
```
