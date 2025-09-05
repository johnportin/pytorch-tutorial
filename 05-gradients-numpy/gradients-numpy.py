"""
1. Start out doing all of these computations manually. 
"""

import numpy as np

X = np.array([x for x in range(10)], dtype=np.float32)
y = np.array([2 * x for x in range(10)], dtype=np.float32)

w = 0.0

# model prediction
def forward(x):
    return w * x

# loss
def loss(y, y_pred):
    return ((y_pred - y) ** 2).mean()

# gradient
# MSE = 1/N * (w*x - y)**2
# dJ/dw = 1/N * 2x * (w*x - y)

def gradient(x, y, y_pred):
    return np.dot(2*x, y_pred - y).mean()

print(f"Prediction before training: f(5) = {forward(5):.3f}")

# Training
learning_rate = 0.001
n_iters = 50
for epoch in range(n_iters):
    # prediction: forward pass
    y_pred = forward(X)

    # loss
    l = loss(y, y_pred)

    # gradient
    dw = gradient(X, y, y_pred)

    # update weights
    w -= dw * learning_rate

    if epoch % 1 == 0:
        print(f"epoch {epoch + 1}: w = {w:.3f}, loss = {l:.8f}")
print(f"Prediction after training: f(5) = {forward(5):.3f}")
