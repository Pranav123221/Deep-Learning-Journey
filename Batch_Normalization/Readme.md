Batch Normalization (BatchNorm)

Batch Normalization (BatchNorm) is a foundational deep learning technique introduced by Sergey Ioffe and Christian Szegedy (2015) to stabilize and accelerate the training of deep neural networks. By normalizing layer inputs across each mini-batch, it allows higher learning rates, reduces sensitivity to weight initialization, and acts as a mild regularizer.

Table of Contents

1. Motivation & Intuition
2. Mathematical Formulation
3. Training vs. Inference Behavior
4. Implementations
	• NumPy (From Scratch)
	• PyTorch
	• TensorFlow / Keras
5. Where to Place BatchNorm
6. BatchNorm vs. Other Normalization Layers
7. Best Practices & Pitfalls

Motivation & Intuition

During training, the weights of earlier layers update continuously. Consequently, the distribution of inputs entering deeper layers shifts after every gradient step—a phenomenon originally termed Internal Covariate Shift (and later understood to smooth the optimization landscape by making gradients more predictable).
BatchNorm solves this by:
• Centering and scaling intermediate activations to have zero mean and unit variance per mini-batch.
• Preserving representational power via two learnable parameters per feature channel (γ and β), allowing the network to undo the normalization if the identity mapping is optimal.

Mathematical Formulation

Given a mini-batch B = {x₁, x₂, ..., xₘ} of size m for a single feature dimension:
1. Mini-Batch Mean:
μ_B = (1 / m) * Σ xᵢ  (summed from i = 1 to m)
2. Mini-Batch Variance:
σ²_B = (1 / m) * Σ (xᵢ - μ_B)²  (summed from i = 1 to m)
3. Normalize:
x̂ᵢ = (xᵢ - μ_B) / sqrt(σ²_B + ε)
(where ε ≈ 1e-5 prevents division by zero)
4. Scale and Shift:
yᵢ = γ * x̂ᵢ + β
(where γ and β are learnable parameters updated via backpropagation)

Shape Conventions

• 1D / Fully Connected (BatchNorm1d): Input shape (N, C) or (N, C, L). Statistics are computed across the batch dimension N (and L if 3D), resulting in C means and variances.
• 2D / Convolutional (BatchNorm2d): Input shape (N, C, H, W). Statistics are computed across (N, H, W) for each channel C independently, preserving spatial structure.

Training vs. Inference Behavior

BatchNorm behaves differently depending on whether the model is training or evaluating:

Phase	Mean (μ) & Variance (σ²) Source	Purpose
Training
	Computed dynamically from the current mini-batch (μ_B, σ²_B).	Normalizes activations and injects slight batch-level noise (regularization).
Inference
	Uses fixed running averages (μ_running, σ²_running) accumulated during training.	Ensures deterministic outputs independent of test batch size (even for a single sample m = 1).

The running statistics are updated during training via an exponential moving average (with momentum α, typically 0.1 in PyTorch or 0.99 in Keras):
text
μ_running  ← (1 - α) * μ_running  + α * μ_B
σ²_running ← (1 - α) * σ²_running + α * σ²_B
Use code with caution.

Implementations


NumPy (From Scratch)

python
import numpy as np

class BatchNorm1D:
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        self.eps = eps
        self.momentum = momentum
        
        # Learnable parameters
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))
        
        # Running statistics for inference
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.ones((1, num_features))
        
        self.cache = None

    def forward(self, x, training=True):
        if training:
            batch_mean = np.mean(x, axis=0, keepdims=True)
            batch_var = np.var(x, axis=0, keepdims=True)
            
            x_hat = (x - batch_mean) / np.sqrt(batch_var + self.eps)
            out = self.gamma * x_hat + self.beta
            
            # Update running estimates
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
            
            self.cache = (x, x_hat, batch_mean, batch_var)
        else:
            x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)
            out = self.gamma * x_hat + self.beta
            
        return out

    def backward(self, dout):
        x, x_hat, mean, var = self.cache
        m = x.shape[0]
        std_inv = 1.0 / np.sqrt(var + self.eps)
        
        # Gradients wrt learnable parameters
        self.dgamma = np.sum(dout * x_hat, axis=0, keepdims=True)
        self.dbeta = np.sum(dout, axis=0, keepdims=True)
        
        # Gradient wrt input x
        dx_hat = dout * self.gamma
        dx = (1.0 / m) * std_inv * (
            m * dx_hat
            - np.sum(dx_hat, axis=0, keepdims=True)
            - x_hat * np.sum(dx_hat * x_hat, axis=0, keepdims=True)
        )
        return dx
Use code with caution.

PyTorch

python
import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            # bias=False because BatchNorm's beta parameter makes the conv bias redundant
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

# Usage
model = ConvBlock(3, 64)
x = torch.randn(16, 3, 32, 32)

model.train()  # Uses mini-batch statistics
out_train = model(x)

model.eval()   # Uses running statistics
with torch.no_grad():
    out_eval = model(x)
Use code with caution.

TensorFlow / Keras

python
import tensorflow as tf
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(64, kernel_size=3, padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.ReLU(),
    layers.GlobalAveragePooling2D(),
    layers.Dense(10, activation="softmax")
])

# Note: In Keras, training=True/False is handled automatically by model.fit() and model.predict()
Use code with caution.

Where to Place BatchNorm

• Standard Convention (Linear/Conv -> BatchNorm -> Activation): Proposed in the original paper. It ensures pre-activations have a well-behaved distribution before entering non-linearities like ReLU or Sigmoid (preventing dead neurons or saturation).
• Post-Activation (Linear/Conv -> Activation -> BatchNorm): Occasionally yields slightly better empirical results on certain architectures, though less common.
• Pre-Activation ResNets (BatchNorm -> ReLU -> Conv): Used in ResNet-v2 architectures to keep the residual skip-connection path completely unobstructed.

BatchNorm vs. Other Normalization Layers


Method	Normalized Axes (for (N, C, H, W))	Batch-Size Dependent?	Primary Domain
BatchNorm
	(N, H, W) per channel C	Yes	Computer Vision (CNNs)
LayerNorm
	(C, H, W) per sample N	No	Transformers, NLP, RNNs
InstanceNorm
	(H, W) per sample N and channel C	No	Style Transfer, GANs
GroupNorm
	(C // G, H, W) per sample N	No	Object Detection / Small-Batch Vision


Best Practices & Pitfalls

• Disable Preceding Bias: Set bias=False (PyTorch) or use_bias=False (Keras) in the Conv or Linear layer immediately before BatchNorm. Subtracting the batch mean cancels out any constant additive bias, and BatchNorm's own β parameter replaces it.
• Watch Out for Small Batch Sizes: If the batch size per GPU is small (< 8 or 16), batch statistics become noisy and degrade accuracy. Switch to GroupNorm or SyncBatchNorm (which synchronizes statistics across multiple GPUs).
• Always Toggle .eval(): Forgetting model.eval() in PyTorch during validation or inference causes BatchNorm to compute statistics on the test batch, leading to erratic predictions and poor accuracy.
• Avoid with SELU: Do not pair BatchNorm with SELU activations; SELU relies on unnormalized variance propagation to maintain self-normalizing properties.
