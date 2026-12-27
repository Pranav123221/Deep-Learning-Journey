import numpy as np

np.random.seed(42)

# Dimensions: input_dim=2, hidden_dim=3, output_dim=1, seq_len=4
D, H, O, T = 2, 3, 1, 4
X = np.random.randn(T, D)          # Single sequence of 4 time steps
y_true = np.array([[1.0]])         # Target at final step (many-to-one)

# Shared parameters across all time steps
W_xh = np.random.randn(H, D) * 0.1
W_hh = np.random.randn(H, H) * 0.1
b_h  = np.zeros((H, 1))
W_hy = np.random.randn(O, H) * 0.1
b_y  = np.zeros((O, 1))

lr = 0.05

for epoch in range(200):
    # --- 1. FORWARD PASS (unroll through time & cache states) ---
    h = {-1: np.zeros((H, 1))}
    for t in range(T):
        x_t = X[t].reshape(D, 1)
        h[t] = np.tanh(W_xh @ x_t + W_hh @ h[t - 1] + b_h)

    y_pred = W_hy @ h[T - 1] + b_y
    loss = 0.5 * np.sum((y_pred - y_true) ** 2)

    # --- 2. BACKWARD PASS THROUGH TIME (BPTT) ---
    dW_xh = np.zeros_like(W_xh)
    dW_hh = np.zeros_like(W_hh)
    db_h  = np.zeros_like(b_h)

    # Output layer gradients (only at final step T-1)
    dy = y_pred - y_true                  # dL / dy_pred
    dW_hy = dy @ h[T - 1].T
    db_y  = dy

    # Gradient flowing into the final hidden state
    dh_next = W_hy.T @ dy

    # Step backward from t = T-1 down to 0
    for t in reversed(range(T)):
        x_t = X[t].reshape(D, 1)
        # Derivative through tanh: (1 - h_t^2)
        dtanh = (1.0 - h[t] ** 2) * dh_next

        # Accumulate gradients into shared weights
        db_h  += dtanh
        dW_xh += dtanh @ x_t.T
        dW_hh += dtanh @ h[t - 1].T

        # Pass gradient backward to h_{t-1}
        dh_next = W_hh.T @ dtanh

    # Clip gradients to prevent exploding gradients
    for grad in [dW_xh, dW_hh, db_h, dW_hy, db_y]:
        np.clip(grad, -5.0, 5.0, out=grad)

    # --- 3. PARAMETER UPDATE ---
    for param, grad in zip(
        [W_xh, W_hh, b_h, W_hy, b_y],
        [dW_xh, dW_hh, db_h, dW_hy, db_y]
    ):
        param -= lr * grad

print(f"Final Loss: {loss:.6f}, Prediction: {y_pred.item():.4f}")
