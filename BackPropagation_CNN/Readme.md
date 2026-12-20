# Backpropagation in Convolutional Neural Networks (CNNs)

Backpropagation in a CNN computes gradients of the loss function with respect to **learnable kernel (filter) weights**, **biases**, and **input feature maps** using the chain rule. Unlike standard dense layers, CNN backpropagation must account for **weight sharing**, **sparse connectivity**, and **spatial downsampling** across layers.

---

## 1. End-to-End Gradient Flow

During the backward pass, gradients flow from the loss function back through each architectural component in reverse order:

\[\text{Loss } (L) \rightarrow \text{Fully Connected} \rightarrow \text{Flatten} \rightarrow \text{Pooling} \rightarrow \text{Activation} \rightarrow \text{Convolution}\]

1. **Fully Connected (FC) Layer:** Standard matrix-multiplication gradients compute \(\frac{\partial L}{\partial W_{\text{fc}}}\), \(\frac{\partial L}{\partial b_{\text{fc}}}\), and the upstream gradient \(\frac{\partial L}{\partial F_{\text{flat}}}\).
2. **Flatten Layer:** Reshapes the 1D gradient vector \(\frac{\partial L}{\partial F_{\text{flat}}}\) back into the spatial 3D tensor shape (H, W, C) of the preceding pooling layer.
3. **Pooling Layer:** Routes gradients backward without learnable weights.
4. **Activation Layer (e.g., ReLU):** Masks gradients element-wise based on forward-pass activations.
5. **Convolutional Layer:** Computes filter gradients \(\frac{\partial L}{\partial K}\), bias gradients \(\frac{\partial L}{\partial b}\), and input gradients \(\frac{\partial L}{\partial X}\).

---

## 2. Layer-by-Layer Mathematical Formulation

### A. Convolutional Layer

Consider a forward pass with input X, filter/kernel K of size \((k_H, k_W)\), bias b, and pre-activation output Z = X * K + b (using cross-correlation, standard in deep learning frameworks). Given the upstream gradient \(\delta_Z = \frac{\partial L}{\partial Z}\):

* **Gradient w.r.t. Filter (\(\frac{\partial L}{\partial K}\)):**
  Because a single filter slides across all spatial positions, its gradient is the sum of local gradients across the entire feature map. This is equivalent to convolving the input X with the upstream gradient \(\delta_Z\):
  \[\frac{\partial L}{\partial K} = X * \delta_Z\]

* **Gradient w.r.t. Bias (\(\frac{\partial L}{\partial b}\)):**
  Since the scalar bias b is added to every element of the output feature map, its gradient is the sum of all elements in \(\delta_Z\):
  \[\frac{\partial L}{\partial b} = \sum_{i,j} (\delta_Z)_{i,j}\]

* **Gradient w.r.t. Input (\(\frac{\partial L}{\partial X}\)):**
  To propagate error to earlier layers, \(\delta_Z\) is padded (by k - 1 for stride 1) and convolved with the **180-degree rotated** kernel K:
  \[\frac{\partial L}{\partial X} = \text{pad}(\delta_Z) * \text{rot}_{180^\circ}(K)\]

---

### B. Pooling Layers (No Learnable Parameters)

| Pooling Type | Backward Pass Mechanism | Formula / Rule |
| :--- | :--- | :--- |
| **Max Pooling** | Routes 100% of the upstream gradient strictly to the index (`argmax`) that held the maximum value during the forward pass; all other positions receive `0`. | \(\frac{\partial L}{\partial X_{i,j}} = \begin{cases} \delta_{P} & \text{if } (i,j) = \text{argmax} \\ 0 & \text{otherwise} \end{cases}\) |
| **Average Pooling** | Distributes the upstream gradient equally across all elements in the pooling window of size k × k. | \(\frac{\partial L}{\partial X_{i,j}} = \frac{1}{k^2} \delta_{P}\) |

---

### C. Activation Function (ReLU)

For \(A = \max(0, Z)\), the local gradient is 1 where Z > 0 and 0 otherwise:

\[\frac{\partial L}{\partial Z} = \frac{\partial L}{\partial A} \odot \mathbb{I}(Z > 0)\]

*(where \(\odot\) denotes element-wise multiplication and \(\mathbb{I}\) is the indicator mask stored from the forward pass)*.

---

## 3. NumPy Implementation (2D Conv Backward Pass)

```python
import numpy as np

def conv2d_backward(dZ, X, K):
    """
    Backward pass for a single-channel 2D convolution (stride=1, padding=0).
    
    Args:
        dZ: Upstream gradient of shape (H_out, W_out)
        X:  Forward input of shape (H_in, W_in)
        K:  Filter weights of shape (kH, kW)
        
    Returns:
        dX: Gradient w.r.t. input X (H_in, W_in)
        dK: Gradient w.r.t. filter K (kH, kW)
        db: Gradient w.r.t. scalar bias b
    """
    H_in, W_in = X.shape
    kH, kW = K.shape
    H_out, W_out = dZ.shape

    dX = np.zeros_like(X, dtype=np.float64)
    dK = np.zeros_like(K, dtype=np.float64)
    db = np.sum(dZ)

    # Rotate kernel 180 degrees for input gradient
    K_rot = np.rot90(K, 2)
    
    # Pad dZ with (kH - 1, kW - 1) for full convolution
    pad_h, pad_w = kH - 1, kW - 1
    dZ_padded = np.pad(dZ, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')

    # Compute dK = X * dZ
    for i in range(kH):
        for j in range(kW):
            region = X[i : i + H_out, j : j + W_out]
            dK[i, j] = np.sum(region * dZ)

    # Compute dX = pad(dZ) * rot180(K)
    for i in range(H_in):
        for j in range(W_in):
            region = dZ_padded[i : i + kH, j : j + kW]
            dX[i, j] = np.sum(region * K_rot)

    return dX, dK, db
```

---

## 4. Parameter Update Rule

Once gradients are accumulated across a mini-batch of size $B$, an optimizer updates the filters and biases:

$$K \leftarrow K - \eta \frac{\partial L}{\partial K}, \qquad b \leftarrow b - \eta \frac{\partial L}{\partial b}$$

*(where $\eta$ is the learning rate)*.

---

## 5. Key Implementation Considerations

* **Memory Overhead:** Intermediate feature maps ($X$, $Z$) and max-pooling `argmax` indices must be cached during the forward pass to compute backward gradients.
* **Computational Optimization:** Production frameworks (such as PyTorch and TensorFlow/Keras) avoid nested loops by using **`im2col` / `col2im`** matrix transformations, **Winograd** algorithms, or **FFT-based** convolutions.
* **Gradient Verification:** Custom backward implementations are validated using **numerical gradient checking** (finite differences) with step size $\epsilon \approx 10^{-5}$ to verify analytical derivatives.
