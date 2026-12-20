# 🧠 Deep Learning Journey

<p align="center">
  <strong>Complete Deep Learning journey from Neural Networks to RNN, GRU, and LSTM</strong>
</p>

<p align="center">
  A practical and mathematical exploration of Deep Learning — understanding how neural networks learn, optimize parameters, extract representations, model sequences, and generalize to unseen data.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Deep%20Learning-blueviolet?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Language-Python-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Focus-Practical%20Implementation-success?style=for-the-badge" />
</p>

---

# 📍 Deep Learning Journey — Visual Overview

<p align="center">
  <img src="https://placehold.co/1100x300/101827/FFFFFF?text=DEEP+LEARNING+JOURNEY%0A%0AMathematics+%E2%86%92+CNNs+%E2%86%92+Transfer+Learning+%E2%86%92+RNN+%E2%86%92+GRU+%E2%86%92+LSTM" width="100%" alt="Deep Learning Journey" />
</p>

## 🎯 About This Repository

This repository documents my structured Deep Learning learning and revision journey, focusing on mathematical understanding, implementation from scratch, architecture analysis, and practical experimentation.

The objective is not simply to learn how to train neural networks, but to understand the computational and mathematical mechanisms responsible for learning.

The journey covers:

- Mathematical foundations of neural networks.
- Artificial neurons and multilayer architectures.
- Forward propagation and computational graphs.
- Activation functions and nonlinear transformations.
- Loss functions and optimization objectives.
- Backpropagation and automatic differentiation.
- Gradient-based optimization algorithms.
- Deep Neural Networks and representation learning.
- Regularization and generalization.
- Convolutional Neural Networks.
- CNN architectures and computer vision.
- Training optimization and model evaluation.
- Transfer Learning and Fine-Tuning.
- Recurrent Neural Networks (RNN) and Backpropagation Through Time (BPTT).
- Gated Recurrent Units (GRU).
- Long Short-Term Memory (LSTM) networks.

**Learning Philosophy:**

Understand the Mathematics → Implement the Mechanism → Visualize the Computation → Run Experiments → Evaluate the Results.

---

# 01. Mathematical Foundations

Understanding the mathematical operations behind Deep Learning models.

### Linear Algebra

- Scalars, vectors, matrices, and tensors.
- Matrix multiplication and dot products.
- Matrix transformations.
- Transpose and broadcasting.
- Tensor dimensions and reshaping.
- Eigenvalues and eigenvectors.

### Calculus

- Derivatives and partial derivatives.
- Chain rule.
- Multivariable calculus.
- Gradients and gradient vectors.
- Computational graphs.
- Numerical differentiation.

### Probability and Statistics

- Probability distributions.
- Expected value and variance.
- Gaussian distribution.
- Conditional probability.
- Likelihood estimation.
- Maximum Likelihood Estimation (MLE).

### Mathematical Formulations

**Dot Product**

<div align="center">

**a · b = Σᵢ₌₁ⁿ aᵢbᵢ**

</div>

**Matrix Multiplication**

<div align="center">

**C = A × B**

**Cᵢⱼ = Σₖ₌₁ⁿ AᵢₖBₖⱼ**

</div>

**Gradient of a Function**

<div align="center">

**∇L(θ) = [∂L/∂θ₁, ∂L/∂θ₂, ..., ∂L/∂θₙ]ᵀ**

</div>

### Practical Implementations

- Matrix operations using NumPy.
- Tensor manipulation using PyTorch.
- Gradient calculations.
- Numerical differentiation.
- Computational graph experiments.

---

# 02. Artificial Neurons and Neural Network Fundamentals

Understanding the basic computational unit of an artificial neural network.

### Core Concepts

- Biological vs Artificial Neurons.
- McCulloch-Pitts Neuron.
- Perceptron Architecture.
- Single-Layer Perceptron.
- Multi-Layer Perceptron (MLP).
- Input, Hidden, and Output Layers.
- Weights and Biases.
- Trainable Parameters.
- Linear and Nonlinear Decision Boundaries.

### Mathematical Representation

An artificial neuron receives input features and performs a weighted linear transformation.

**Weighted Sum:**

<div align="center">

**z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b**

</div>

**Activation:**

<div align="center">

**a = f(z)**

</div>

**Vectorized Representation:**

<div align="center">

**z = wᵀx + b**

</div>

Where:

- x = Input feature vector.
- w = Trainable weight vector.
- b = Bias.
- f = Activation function.
- a = Neuron activation.

### Perceptron Learning Rule

**Weight Update:**

<div align="center">

**wᵢ(new) = wᵢ(old) + η(y − ŷ)xᵢ**

</div>

**Bias Update:**

<div align="center">

**b(new) = b(old) + η(y − ŷ)**

</div>

### Practical Experiments

- Implement a single artificial neuron.
- Build a perceptron from scratch.
- Implement binary classification.
- Solve AND and OR logic gates.
- Investigate why a single perceptron cannot solve XOR.
- Visualize nonlinear decision boundaries.

---

# 03. Activation Functions and Nonlinear Transformations

Activation functions introduce nonlinearity into neural networks, allowing them to learn complex patterns.

### Activation Functions

- Linear.
- Binary Step.
- Sigmoid.
- Tanh.
- ReLU.
- Leaky ReLU.
- Parametric ReLU.
- ELU.
- GELU.
- Softmax.

### Mathematical Formulations

**1. Sigmoid**

<div align="center">

**σ(x) = 1 / (1 + e⁻ˣ)**

</div>

Derivative:

<div align="center">

**σ'(x) = σ(x) × (1 − σ(x))**

</div>

**2. Tanh**

<div align="center">

**tanh(x) = (eˣ − e⁻ˣ) / (eˣ + e⁻ˣ)**

</div>

Derivative:

<div align="center">

**tanh'(x) = 1 − tanh²(x)**

</div>

**3. ReLU**

<div align="center">

**f(x) = max(0, x)**

</div>

Derivative:

<div align="center">

**f'(x) = 0, when x < 0**

**f'(x) = 1, when x > 0**

</div>

**4. Leaky ReLU**

<div align="center">

**f(x) = αx, when x < 0**

**f(x) = x, when x ≥ 0**

</div>

**5. Softmax**

<div align="center">

**P(yᵢ | x) = eᶻⁱ / Σⱼ₌₁ᶜ eᶻʲ**

</div>

### Practical Experiments

- Implement activation functions using NumPy.
- Calculate derivatives.
- Plot activation and derivative curves.
- Compare saturation behavior.
- Investigate vanishing gradients.
- Compare ReLU, Leaky ReLU, and GELU.

### Visualizations

- Activation function curves.
- Derivative plots.
- Gradient behavior.
- Output activation distributions.

---

# 04. Forward Propagation

Forward propagation calculates predictions by passing input data through successive neural network layers.

### Technical Concepts

- Layer-wise computation.
- Linear transformations.
- Weight matrices and bias vectors.
- Activation transformations.
- Batch processing.
- Tensor dimensions.
- Computational graphs.

### Mathematical Formulation

For layer l:

**Linear Transformation:**

<div align="center">

**Z⁽ˡ⁾ = W⁽ˡ⁾A⁽ˡ⁻¹⁾ + b⁽ˡ⁾**

</div>

**Activation Transformation:**

<div align="center">

**A⁽ˡ⁾ = f⁽ˡ⁾(Z⁽ˡ⁾)**

</div>

**Input Layer:**

<div align="center">

**A⁽⁰⁾ = X**

</div>

**Final Prediction:**

<div align="center">

**Ŷ = A⁽ᴸ⁾**

</div>

### Practical Experiments

- Implement forward propagation using NumPy.
- Build a multilayer network.
- Perform batch-wise computation.
- Verify intermediate tensor shapes.
- Compare manual calculations with PyTorch outputs.

### Visualizations

- Forward propagation architecture.
- Layer-wise activations.
- Computational graph.
- Intermediate feature transformations.

---

# 05. Loss Functions and Optimization Objectives

Loss functions measure the difference between predicted outputs and actual targets.

### Regression Loss Functions

- Mean Squared Error.
- Mean Absolute Error.
- Huber Loss.

**Mean Squared Error (MSE)**

<div align="center">

**MSE = (1/N) × Σᵢ₌₁ᴺ (yᵢ − ŷᵢ)²**

</div>

**Mean Absolute Error (MAE)**

<div align="center">

**MAE = (1/N) × Σᵢ₌₁ᴺ |yᵢ − ŷᵢ|**

</div>

### Classification Loss Functions

- Binary Cross-Entropy.
- Categorical Cross-Entropy.
- Sparse Categorical Cross-Entropy.
- Negative Log-Likelihood.

**Binary Cross-Entropy**

<div align="center">

**BCE = −(1/N) × Σᵢ₌₁ᴺ [yᵢ log(ŷᵢ) + (1−yᵢ) log(1−ŷᵢ)]**

</div>

**Categorical Cross-Entropy**

<div align="center">

**CE = −Σᵢ₌₁ᶜ yᵢ log(ŷᵢ)**

</div>

### Technical Concepts

- Prediction error.
- Empirical risk minimization.
- Maximum likelihood estimation.
- Log probabilities.
- Loss landscapes.
- Optimization objectives.

### Practical Experiments

- Implement loss functions from scratch.
- Compare regression and classification losses.
- Visualize loss curves.
- Analyze prediction confidence.
- Experiment with different objectives.

---

# 06. Backpropagation and Gradient Computation

Backpropagation calculates the gradients of the loss function with respect to neural network parameters using the chain rule.

### Technical Concepts

- Computational graphs.
- Chain rule.
- Partial derivatives.
- Gradient propagation.
- Weight gradients.
- Bias gradients.
- Error propagation.
- Automatic differentiation.
- Gradient checking.

### Mathematical Foundation

**Error Gradient:**

<div align="center">

**δ⁽ˡ⁾ = (W⁽ˡ⁺¹⁾)ᵀδ⁽ˡ⁺¹⁾ ⊙ f'(Z⁽ˡ⁾)**

</div>

**Weight Gradients:**

<div align="center">

**∂L/∂W⁽ˡ⁾ = δ⁽ˡ⁾ × (A⁽ˡ⁻¹⁾)ᵀ**

</div>

**Bias Gradients:**

<div align="center">

**∂L/∂b⁽ˡ⁾ = δ⁽ˡ⁾**

</div>

**Weight Update:**

<div align="center">

**W⁽ˡ⁾ ← W⁽ˡ⁾ − η × ∂L/∂W⁽ˡ⁾**

</div>

**Bias Update:**

<div align="center">

**b⁽ˡ⁾ ← b⁽ˡ⁾ − η × ∂L/∂b⁽ˡ⁾**

</div>

### Practical Experiments

- Derive gradients for a single neuron.
- Implement backpropagation manually.
- Build an MLP using NumPy.
- Compare analytical and numerical gradients.
- Perform gradient checking.
- Compare manual gradients with PyTorch autograd.

### Visualizations

- Computational graph.
- Gradient propagation.
- Weight gradient distributions.
- Vanishing and exploding gradients.

---

# 07. Optimization Algorithms

Optimization algorithms update model parameters to minimize the loss function.

### Algorithms

- Batch Gradient Descent.
- Stochastic Gradient Descent.
- Mini-Batch Gradient Descent.
- Momentum.
- Nesterov Accelerated Gradient.
- AdaGrad.
- RMSprop.
- Adam.
- AdamW.

### Mathematical Formulations

**1. Gradient Descent**

<div align="center">

**θₜ₊₁ = θₜ − η × ∇L(θₜ)**

</div>

**2. Momentum**

<div align="center">

**vₜ = βvₜ₋₁ + (1−β)gₜ**

**θₜ = θₜ₋₁ − ηvₜ**

</div>

**3. RMSprop**

<div align="center">

**sₜ = βsₜ₋₁ + (1−β)gₜ²**

**θₜ = θₜ₋₁ − ηgₜ / (√sₜ + ε)**

</div>

**4. Adam**

First Moment:

<div align="center">

**mₜ = β₁mₜ₋₁ + (1−β₁)gₜ**

</div>

Second Moment:

<div align="center">

**vₜ = β₂vₜ₋₁ + (1−β₂)gₜ²**

</div>

Bias Correction:

<div align="center">

**m̂ₜ = mₜ / (1−β₁ᵗ)**

**v̂ₜ = vₜ / (1−β₂ᵗ)**

</div>

Parameter Update:

<div align="center">

**θₜ = θₜ₋₁ − ηm̂ₜ / (√v̂ₜ + ε)**

</div>

### Practical Experiments

- Implement SGD from scratch.
- Implement Momentum.
- Compare RMSprop and Adam.
- Experiment with learning rates.
- Analyze convergence speed.
- Visualize optimizer trajectories.

---

# 08. Deep Neural Networks

Understanding deeper neural architectures and hierarchical feature learning.

### Technical Concepts

- Deep Feedforward Networks.
- Multilayer Perceptrons.
- Network depth and width.
- Hierarchical representations.
- Parameter initialization.
- Xavier/Glorot initialization.
- He initialization.
- Vanishing gradients.
- Exploding gradients.
- Network capacity.

### Weight Initialization

**Xavier Initialization**

<div align="center">

**Var(W) = 2 / (nᵢₙ + nₒᵤₜ)**

</div>

**He Initialization**

<div align="center">

**Var(W) = 2 / nᵢₙ**

</div>

### Practical Experiments

- Build a deep neural network.
- Compare shallow and deep networks.
- Train on MNIST and Fashion-MNIST.
- Experiment with network width.
- Analyze initialization strategies.
- Monitor gradient magnitudes.

### Evaluation Metrics

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion Matrix.
- Training and validation loss.
- Generalization performance.

---

# 09. Regularization and Generalization

Regularization controls model complexity and helps prevent overfitting.

### Techniques

- L1 Regularization.
- L2 Regularization.
- Weight Decay.
- Dropout.
- Early Stopping.
- Data Augmentation.
- Label Smoothing.
- Noise Injection.

### Mathematical Formulations

**L1 Regularization**

<div align="center">

**L_total = L_data + λ × Σᵢ |wᵢ|**

</div>

**L2 Regularization**

<div align="center">

**L_total = L_data + λ × Σᵢ wᵢ²**

</div>

**Dropout with Inverted Scaling**

<div align="center">

**ã = (m ⊙ a) / (1−p)**

</div>

Where p is the dropout probability and m is a random binary mask during training.

### Technical Concepts

- Bias-variance tradeoff.
- Overfitting and underfitting.
- Generalization gap.
- Model capacity.
- Parameter constraints.
- Regularized optimization.

### Practical Experiments

- Compare models with and without regularization.
- Implement dropout.
- Analyze L1 and L2 penalties.
- Experiment with early stopping.
- Compare training and validation performance.

---

# 10. Convolutional Neural Networks (CNN)

CNNs learn spatial patterns and hierarchical representations from image data using convolutional operations.

### Core Concepts

- Image tensors.
- Channels and feature dimensions.
- Convolution operation.
- Kernels and filters.
- Stride and padding.
- Feature maps.
- Receptive fields.
- Pooling operations.
- Flattening.
- Fully Connected Layers.

### Convolution Operation

A 2D convolution can be represented as:

<div align="center">

**Y(i,j) = Σₘ Σₙ X(i+m, j+n) × K(m,n)**

</div>

### Output Dimension

<div align="center">

**Output = ⌊(I + 2P − K) / S⌋ + 1**

</div>

Where:

- I = Input dimension.
- P = Padding.
- K = Kernel size.
- S = Stride.

### Pooling Operations

- Max Pooling.
- Average Pooling.
- Global Average Pooling.

### Practical Experiments

- Implement convolution using NumPy.
- Visualize kernel operations.
- Build a CNN from scratch.
- Implement CNN using PyTorch.
- Train image classifiers.
- Compare kernel sizes and pooling strategies.

### Visualizations

- Input image.
- Kernel movement.
- Feature map extraction.
- Activation maps.
- Pooling transformations.
- CNN architecture diagrams.

---

# 11. CNN Architectures and Computer Vision

Study important convolutional architectures and their contributions to computer vision.

### Architectures

| Architecture | Important Concept |
|---|---|
| LeNet-5 | Early CNN architecture |
| AlexNet | Deep CNN and ReLU |
| VGG16 | Small convolution filters |
| VGG19 | Deeper VGG architecture |
| GoogLeNet | Inception modules |
| ResNet | Residual connections |
| ResNet18 | Lightweight residual network |
| ResNet50 | Bottleneck residual blocks |
| MobileNet | Efficient depthwise separable convolutions |

### Technical Concepts

- Hierarchical feature extraction.
- Convolutional blocks.
- Residual connections.
- Skip connections.
- Bottleneck blocks.
- Feature reuse.
- Computational efficiency.
- Parameter efficiency.

### Residual Learning

<div align="center">

**y = F(x, W) + x**

</div>

Where F(x, W) represents the learned residual mapping and x is the identity shortcut.

### Practical Experiments

- Implement a basic CNN.
- Study different CNN architectures.
- Compare model depth.
- Analyze intermediate feature maps.
- Compare parameter counts.
- Evaluate accuracy and inference time.

---

# 12. Training Optimization and Model Performance

Understand techniques that improve training stability, computational efficiency, and reproducibility.

### Technical Concepts

- Batch Normalization.
- Layer Normalization.
- Learning Rate Scheduling.
- StepLR.
- ExponentialLR.
- Cosine Annealing.
- Learning Rate Warm-up.
- Gradient Clipping.
- Mixed Precision Training.
- GPU Acceleration.
- Model Checkpointing.
- Early Stopping.

### Batch Normalization

**Mini-Batch Mean**

<div align="center">

**μᴮ = (1/m) × Σᵢ₌₁ᵐ xᵢ**

</div>

**Mini-Batch Variance**

<div align="center">

**σ²ᴮ = (1/m) × Σᵢ₌₁ᵐ (xᵢ − μᴮ)²**

</div>

**Normalization**

<div align="center">

**x̂ᵢ = (xᵢ − μᴮ) / √(σ²ᴮ + ε)**

</div>

**Scale and Shift**

<div align="center">

**yᵢ = γx̂ᵢ + β**

</div>

### Learning Rate Scheduling

**Exponential Decay**

<div align="center">

**ηₜ = η₀ × e⁻ᵏᵗ**

</div>

### Practical Experiments

- Compare training with and without Batch Normalization.
- Experiment with batch sizes.
- Implement learning-rate schedulers.
- Monitor gradient norms.
- Compare CPU and GPU execution.
- Save and restore model checkpoints.

---

# 13. Transfer Learning and Fine-Tuning

Understanding how pretrained neural networks can transfer previously learned representations to new tasks.

### Core Concepts

- Transfer Learning.
- Pretrained Models.
- Source and Target Domains.
- Feature Extraction.
- Frozen Layers.
- Trainable Layers.
- Fine-Tuning.
- Domain Adaptation.
- Representation Reuse.
- Knowledge Transfer.

### Transfer Learning Approaches

**1. Feature Extraction**

Use a pretrained backbone as a fixed feature extractor and train a new classification head.

**2. Partial Fine-Tuning**

Freeze early layers and selectively train deeper layers to adapt representations.

**3. Full Fine-Tuning**

Unfreeze the complete pretrained network and optimize its parameters on the target dataset.

### Architectures to Explore

- ResNet18.
- ResNet50.
- VGG16.
- MobileNetV2.
- EfficientNet.

### Mathematical Perspective

A pretrained model learns a feature representation:

<div align="center">

**h = fθ(x)**

</div>

A task-specific classification head produces predictions:

<div align="center">

**ŷ = gφ(h)**

</div>

Complete model:

<div align="center">

**ŷ = gφ(fθ(x))**

</div>

**During Feature Extraction:**

<div align="center">

**θ = Frozen**

**Only φ is trainable.**

</div>

**During Fine-Tuning:**

<div align="center">

**θ and φ are trainable.**

</div>

### Practical Implementation

- Load pretrained model weights.
- Replace the classification head.
- Freeze backbone parameters.
- Train a custom classification head.
- Unfreeze selected layers.
- Perform fine-tuning.
- Compare pretrained and randomly initialized models.

### Practical Experiments

- Train a CNN from scratch.
- Load a pretrained ResNet.
- Compare feature extraction and fine-tuning.
- Experiment with different learning rates.
- Evaluate model accuracy and training time.
- Compare frozen and unfrozen layers.

### Visualizations

- Pretrained model architecture.
- Frozen vs trainable layers.
- Feature extraction pipeline.
- Fine-tuning workflow.
- Training and validation curves.
- Confusion matrices.
- Prediction comparisons.

---

# 14. Recurrent Neural Networks (RNN)

RNNs process sequential data by maintaining a recurrent hidden state that carries information across time steps.

### Core Concepts

- Sequential modeling and temporal dependencies.
- Hidden state recurrence and parameter sharing across time.
- Sequence-to-One, One-to-Sequence, Sequence-to-Sequence, and Many-to-Many topologies.
- Backpropagation Through Time (BPTT).
- Truncated BPTT.
- Vanishing and exploding gradients in long sequences.
- Gradient norm clipping.
- Bidirectional RNNs.

### Mathematical Formulation

At time step t:

**Hidden State Update**

<div align="center">

**hₜ = tanh(Wₕₕhₜ₋₁ + Wₓₕxₜ + bₕ)**

</div>

**Output Prediction**

<div align="center">

**ŷₜ = Wₕᵧhₜ + bᵧ**

</div>

**BPTT Gradient Through Time (Jacobian Product)**

<div align="center">

**∂Lₜ / ∂hₖ = (∂Lₜ / ∂hₜ) × ∏ⱼ₌ₖ₊₁ᵗ (∂hⱼ / ∂hⱼ₋₁)**

</div>

Where:

- xₜ = Input tensor at time step t.
- hₜ₋₁ = Previous hidden state.
- hₜ = Current hidden state.
- Wₕₕ, Wₓₕ, Wₕᵧ = Shared recurrent, input, and output weight matrices.

### Practical Experiments

- Implement a vanilla RNN cell from scratch in NumPy.
- Train a character-level language model in PyTorch.
- Compare full BPTT vs truncated BPTT.
- Observe gradient norms across sequence lengths (T = 10, 50, 200).
- Apply gradient clipping to stabilize training.

### Visualizations

- Unrolled RNN computation graph across time steps.
- Hidden state activations heatmap.
- Gradient norm decay/explosion plots over time.

---

# 15. Gated Recurrent Units (GRU)

GRUs simplify gated sequence modeling by merging the cell and hidden states and using two gating mechanisms to regulate information flow.

### Core Concepts

- Gated recurrence for mitigating vanishing gradients.
- Update gate and reset gate mechanics.
- Candidate hidden state computation.
- Fewer parameters than LSTM for faster convergence on medium-length sequences.
- Layer normalization and dropout in recurrent layers.

### Mathematical Formulation

At time step t:

**Update Gate**

<div align="center">

**zₜ = σ(Wᵤxₜ + Uᵤhₜ₋₁ + bᵤ)**

</div>

**Reset Gate**

<div align="center">

**rₜ = σ(Wᵣxₜ + Uᵣhₜ₋₁ + bᵣ)**

</div>

**Candidate Hidden State**

<div align="center">

**h̃ₜ = tanh(Wₕxₜ + Uₕ(rₜ ⊙ hₜ₋₁) + bₕ)**

</div>

**Final Hidden State**

<div align="center">

**hₜ = (1 − zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ**

</div>

Where:

- ⊙ = Element-wise (Hadamard) product.
- zₜ = Controls how much past information is retained vs overwritten.
- rₜ = Controls how much past state is ignored when computing the candidate state.

### Practical Experiments

- Implement a GRU cell from scratch with NumPy/PyTorch.
- Benchmark parameter count and training speed vs Vanilla RNN.
- Evaluate on time-series forecasting and sentiment classification.
- Inspect update-gate activations across noisy vs salient tokens.

### Visualizations

- GRU gate diagrams (zₜ and rₜ flow).
- Gate activation trajectories over a sequence.
- Loss convergence comparison (RNN vs GRU).

---

# 16. Long Short-Term Memory (LSTM)

LSTMs introduce an explicit memory cell state regulated by three gates to preserve long-range dependencies across extended sequences.

### Core Concepts

- Constant Error Carousel (CEC) and additive cell-state updates.
- Forget, input, and output gate mechanisms.
- Separation of long-term memory (cell state cₜ) and short-term working state (hidden state hₜ).
- Stacked and bidirectional LSTMs.
- Peephole variants and sequence-to-sequence encoder-decoder foundations.

### Mathematical Formulation

At time step t:

**Forget Gate**

<div align="center">

**fₜ = σ(Wᶠxₜ + Uᶠhₜ₋₁ + bᶠ)**

</div>

**Input Gate**

<div align="center">

**iₜ = σ(Wⁱxₜ + Uⁱhₜ₋₁ + bⁱ)**

</div>

**Candidate Cell State**

<div align="center">

**c̃ₜ = tanh(Wᶜxₜ + Uᶜhₜ₋₁ + bᶜ)**

</div>

**Cell State Update**

<div align="center">

**cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ**

</div>

**Output Gate**

<div align="center">

**oₜ = σ(Wᵒxₜ + Uᵒhₜ₋₁ + bᵒ)**

</div>

**Hidden State Update**

<div align="center">

**hₜ = oₜ ⊙ tanh(cₜ)**

</div>

### Sequence Architecture Comparison

| Architecture | State Vector(s) | Gates | Relative Params (same hidden size) | Best Fit |
|---|---|---|---|---|
| Vanilla RNN | hₜ | None | ~1× | Short sequences, BPTT intuition |
| GRU | hₜ | Reset, Update | ~3× | Balanced speed/accuracy, moderate context |
| LSTM | cₜ, hₜ | Forget, Input, Output | ~4× | Long-range dependencies, complex state tracking |

### Practical Experiments

- Implement an LSTM cell from scratch and verify against `nn.LSTM`.
- Test long-range copy/recall tasks where Vanilla RNN fails.
- Tune forget-gate bias initialization for long-horizon stability.
- Compare GRU vs LSTM on perplexity, latency, and peak VRAM.

### Visualizations

- LSTM memory cell and gate flow diagram.
- Cell state (cₜ) vs hidden state (hₜ) norms over time.
- Gate saturation histograms across epochs.

---

# 🧪 Practical Experimentation

| Experiment | Learning Objective |
|---|---|
| Single Neuron | Understand artificial computation |
| Perceptron | Implement binary classification |
| MLP from Scratch | Understand multilayer learning |
| Activation Functions | Study nonlinear transformations |
| Forward Propagation | Implement neural computations |
| Backpropagation | Calculate gradients |
| Optimizer Comparison | Analyze convergence |
| Deep Neural Network | Study network depth |
| Regularization | Improve generalization |
| CNN Classifier | Learn spatial feature extraction |
| CNN Architecture Comparison | Analyze architecture performance |
| Transfer Learning | Reuse pretrained representations |
| Fine-Tuning | Adapt pretrained models |
| Vanilla RNN & BPTT | Model sequential data and diagnose vanishing gradients |
| GRU Sequence Model | Compare gated recurrence efficiency and convergence |
| LSTM Long-Context Task | Preserve long-range dependencies with cell-state gating |

---

# 📊 Visualization and Model Analysis

Visualizations are an essential part of this journey.

### Mathematical Visualizations

- Activation curves.
- Derivative curves.
- Loss functions.
- Gradient distributions.
- Optimization trajectories.

### Neural Network Visualizations

- Artificial neuron diagrams.
- Network architecture.
- Forward propagation.
- Backpropagation.
- Computational graphs.

### Training Visualizations

- Training vs validation loss.
- Accuracy vs epochs.
- Learning-rate schedules.
- Gradient norms.
- Optimizer convergence.

### Computer Vision Visualizations

- Input images.
- Convolution kernels.
- Feature maps.
- Activation maps.
- Pooling outputs.
- CNN architecture.

### Sequence Model Visualizations

- Unrolled RNN / GRU / LSTM graphs.
- Gate activation heatmaps (forget, input, update, reset, output).
- Cell state vs hidden state trajectories.
- Gradient flow across time steps.

### Evaluation Visualizations

- Confusion matrices.
- Classification reports.
- Prediction samples.
- Misclassified images.
- Performance comparisons.

---

# 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Visualization | Matplotlib, Seaborn |
| Deep Learning Framework | PyTorch |
| Computer Vision | Torchvision, OpenCV |
| Sequence & NLP Utilities | Tokenizers, Datasets |
| Image Processing | Pillow |
| Machine Learning Utilities | Scikit-learn |
| Development Environment | Jupyter Notebook |
| Cloud Computing | Google Colab |
| Version Control | Git and GitHub |

---

# 🎯 Learning Objectives

By completing this journey, I aim to develop the ability to:

1. Understand the mathematical foundations of Deep Learning.
2. Implement neural network components from scratch.
3. Derive and explain forward propagation and backpropagation.
4. Analyze optimization algorithms and convergence behavior.
5. Build, train, and evaluate deep neural networks.
6. Understand convolutional architectures and feature extraction.
7. Diagnose overfitting, gradient instability, and generalization problems.
8. Optimize neural network training workflows.
9. Apply pretrained architectures to custom datasets.
10. Perform feature extraction and fine-tuning using Transfer Learning.
11. Derive BPTT and implement RNN, GRU, and LSTM cells for sequential modeling.
12. Benchmark gated recurrent architectures on long-range dependencies and compute trade-offs.

---

## 🚀 Final Direction

**From individual artificial neurons to pretrained vision backbones and gated sequence models.**

The objective is to build a strong foundation in Deep Learning through mathematical understanding, practical implementation, architecture exploration, and experimental validation.

<p align="center">
  <strong>Understand the Mathematics. Implement the Algorithms. Visualize the Learning. Evaluate the Models.</strong>
</p>

<p align="center">
  <i>Building strong foundations for practical AI and Deep Learning Engineering.</i>
</p>
