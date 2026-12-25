# Recurrent Neural Networks (RNN)

An end-to-end guide to **Recurrent Neural Networks (RNNs)**—covering core intuition, plain-text mathematical formulations, Backpropagation Through Time (BPTT), vanishing/exploding gradients, architectural patterns, and full implementations in **NumPy**, **PyTorch**, and **TensorFlow / Keras**.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [How an RNN Works](#how-an-rnn-works)
3. [Mathematical Formulation (Plain Text)](#mathematical-formulation-plain-text)
4. [Training via Backpropagation Through Time (BPTT)](#training-via-backpropagation-through-time-bptt)
5. [The Vanishing & Exploding Gradient Problem](#the-vanishing--exploding-gradient-problem)
6. [RNN Sequence Architectures](#rnn-sequence-architectures)
7. [Implementations](#implementations)
   - [1. From Scratch in NumPy](#1-from-scratch-in-numpy)
   - [2. PyTorch Implementation](#2-pytorch-implementation)
   - [3. TensorFlow / Keras Implementation](#3-tensorflow--keras-implementation)
8. [RNN vs. LSTM vs. GRU](#rnn-vs-lstm-vs-gru)
9. [Best Practices & Hyperparameters](#best-practices--hyperparameters)
10. [Pros, Cons & Use Cases](#pros-cons--use-cases)

---

## Overview & Motivation

Standard Feedforward Neural Networks (MLPs) assume all inputs and outputs are independent of each other. This breaks down when dealing with **sequential data**, where order and context matter—such as text, speech, sensor logs, and financial time series.

**Recurrent Neural Networks (RNNs)** solve this by introducing a **hidden state** (memory) that loops back into the network at every time step. The network processes one element of a sequence at a time while carrying forward a summary of everything it has seen so far.

### Key Properties
- **Parameter Sharing Across Time:** The exact same weight matrices are reused at every time step, allowing the model to generalize across sequences of varying lengths.
- **Sequential Memory:** The hidden state `h(t)` acts as a compressed representation of past inputs `x(1), x(2), ..., x(t)`.

---

## How an RNN Works

At each time step `t`, an RNN cell takes two inputs:
1. The current input vector `x(t)`
2. The previous hidden state `h(t-1)`

It combines them to produce:
1. The updated hidden state `h(t)` (passed to the next time step `t+1`)
2. An optional output `y_hat(t)` at the current time step

