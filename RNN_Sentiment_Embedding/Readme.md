# Recurrent Neural Networks (RNN) for Sentiment Analysis: Embedding & Encoding

A complete guide and reference implementation for building **Recurrent Neural Network (RNN)** models for **Sentiment Analysis**, focusing on **text tokenization, integer encoding, word embeddings**, and sequential modeling using **TensorFlow/Keras** and **PyTorch**.

---

## 📌 Overview

Sentiment analysis classifies text (e.g., movie reviews, tweets, product feedback) into sentiment polarities such as **Positive**, **Negative**, or **Neutral**. Because natural language is sequential and context-dependent, standard feedforward networks fail to capture word order.

An RNN sentiment pipeline solves this in three core stages:

1. **Integer Encoding:** Converting raw text tokens into numerical vocabulary indices with fixed sequence padding.
2. **Word Embedding:** Mapping sparse integer indices into dense, low-dimensional semantic vectors.
3. **Sequential Encoding (RNN / LSTM / GRU):** Processing embeddings step-by-step while maintaining a hidden state memory to capture context before final classification.

---

## 🧠 Architecture Pipeline

```text
Raw Text: "The movie was surprisingly good!"
   │
   ▼  1. Tokenization & Integer Encoding (Padding / Truncation)
[14, 89, 23, 512, 41, 0, 0, 0]   (Shape: [batch_size, max_len])
   │
   ▼  2. Embedding Layer (Lookup Table: Vocab_Size × Embed_Dim)
[[0.12, -0.45, ...], [0.88, 0.03, ...], ...]   (Shape: [batch_size, max_len, embed_dim])
   │
   ▼  3. Recurrent Layer (SimpleRNN / LSTM / GRU)
Final Hidden State h_T   (Shape: [batch_size, hidden_units])
   │
   ▼  4. Dense Output Layer (Sigmoid / Softmax)
0.94  ──► Positive Sentiment
```

---

## 🔢 Mathematical Formulation

### 1. Integer Encoding & Padding
Given a vocabulary V of size \(\vert{}V\vert{}\), each word \(w_t\) at time step t is mapped to an integer index \(x_t \in \{0, 1, \dots, \vert{}V\vert{}-1\}\). Sequences are standardized to a fixed length T via post-padding (`0`) or truncation.

### 2. Embedding Layer
An embedding matrix \(E \in \mathbb{R}^{\vert{}V\vert{} \times d}\) projects each discrete token index \(x_t\) into a continuous dense vector \(\mathbf{e}_t \in \mathbb{R}^d\):

\[\mathbf{e}_t = E[x_t]\]

* **Learned Embeddings:** E is initialized randomly and updated via backpropagation.
* **Pre-trained Embeddings:** E is initialized with static or fine-tuned vectors (e.g., GloVe, Word2Vec, FastText).

### 3. Recurrent State Update
At each time step \(t \in \{1, \dots, T\}\), the RNN updates its hidden state \(\mathbf{h}_t \in \mathbb{R}^h\) using the current word embedding \(\mathbf{e}_t\) and previous hidden state \(\mathbf{h}_{t-1}\):

\[\mathbf{h}_t = \tanh\left(W_{xh}\mathbf{e}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h\right)\]

### 4. Sentiment Classification Head
For binary sentiment classification, the final hidden state \(\mathbf{h}_T\) is passed through a linear projection with a sigmoid activation:

\[\hat{y} = \sigma\left(\mathbf{w}_y^\top \mathbf{h}_T + b_y\right)\]

---

## ⚖️ Encoding & Embedding Comparison

| Technique | Representation Type | Dimensionality | Semantic Awareness | Memory Footprint |
| :--- | :--- | :--- | :--- | :--- |
| **One-Hot Encoding** | Sparse binary vector | \(\mathbb{R}^{\vert{}V\vert{}}\) (e.g., 10,000+) | None (all words orthogonal) | Very High |
| **TF-IDF / BoW** | Sparse frequency vector | \(\mathbb{R}^{\vert{}V\vert{}}\) | Low (ignores word order) | High |
| **Learned Embedding** | Dense continuous vector | \(\mathbb{R}^d\) (e.g., 64–300) | High (task-specific) | Low |
| **Pre-trained (GloVe)** | Dense continuous vector | \(\mathbb{R}^d\) (e.g., 100–300) | High (general corpus semantics) | Low |

---

## 💻 Implementations

### 1. TensorFlow / Keras (End-to-End IMDB Sentiment)

```python
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Hyperparameters
VOCAB_SIZE = 10000
MAX_LEN = 200
EMBED_DIM = 128
HIDDEN_UNITS = 64

# 2. Load & Pad Integer-Encoded Dataset
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
x_train = pad_sequences(x_train, maxlen=MAX_LEN, padding="post", truncating="post")
x_test = pad_sequences(x_test, maxlen=MAX_LEN, padding="post", truncating="post")

# 3. Build Model (Embedding + SimpleRNN)
model = models.Sequential([
    layers.Input(shape=(MAX_LEN,)),
    layers.Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, mask_zero=True),
    layers.SimpleRNN(HIDDEN_UNITS, dropout=0.2, recurrent_dropout=0.2),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 4. Train
history = model.fit(
    x_train, y_train,
    validation_split=0.2,
    epochs=5,
    batch_size=64
)
```

---

### 2. Custom Text Encoding & Embedding Pipeline (Keras `TextVectorization`)

For raw string datasets (CSV/text files), use `TextVectorization` to handle tokenization, vocabulary indexing, and padding directly inside the model graph:

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

raw_texts = np.array([
    "This product is amazing and works perfectly",
    "Terrible experience, completely broken on arrival",
    "Average quality, nothing special"
])
labels = np.array([1, 0, 0])

# 1. Text Encoding Layer
vectorizer = layers.TextVectorization(
    max_tokens=5000,
    output_mode="int",
    output_sequence_length=20
)
vectorizer.adapt(raw_texts)

# 2. Full Pipeline
model = tf.keras.Sequential([
    vectorizer,
    layers.Embedding(input_dim=5000, output_dim=64, mask_zero=True),
    layers.LSTM(32),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(raw_texts, labels, epochs=5)
```

---

### 3. PyTorch Implementation (`nn.Embedding` + `nn.RNN`)

```python
import torch
import torch.nn as nn

class RNNSentimentClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, pad_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx
        )
        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            nonlinearity="tanh"
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, text_indices: torch.Tensor) -> torch.Tensor:
        # text_indices: [batch_size, seq_len]
        embedded = self.embedding(text_indices)          # [batch_size, seq_len, embed_dim]
        output, hidden = self.rnn(embedded)              # hidden: [1, batch_size, hidden_dim]
        last_hidden = hidden.squeeze(0)                  # [batch_size, hidden_dim]
        logits = self.fc(last_hidden)                    # [batch_size, 1]
        return torch.sigmoid(logits)

# Example Forward Pass
model = RNNSentimentClassifier(vocab_size=10000, embed_dim=128, hidden_dim=64)
sample_input = torch.randint(1, 10000, (16, 50))  # Batch of 16 sequences, length 50
predictions = model(sample_input)
print(predictions.shape)  # torch.Size([16, 1])
```

---

## 🛠️ Best Practices & Pitfalls

* **Always Enable Padding Masks:** Use `mask_zero=True` in Keras or `padding_idx=0` + `pack_padded_sequence` in PyTorch so zero-padded tokens do not corrupt the final hidden state.
* **Vanishing Gradients in Vanilla RNNs:** Standard `SimpleRNN` struggles with reviews longer than ~20–30 words. Swap `SimpleRNN` with **`LSTM`** or **`GRU`** for long-range sentiment dependencies (e.g., *"The plot started slow and boring, **but the ending was phenomenal**"*).
* **Out-of-Vocabulary (OOV) Tokens:** Reserve index `0` for `<PAD>` and index `1` for `<UNK>` so unseen test words do not crash inference.
* **Gradient Clipping:** Apply gradient clipping (`clipnorm=1.0` in Keras or `torch.nn.utils.clip_grad_norm_` in PyTorch) to prevent exploding gradients during backpropagation through time (BPTT).
