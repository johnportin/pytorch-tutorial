"""
2. Use torch for the gradient computation (autograd)
"""

import numpy as np
import torch

X = torch.tensor([x for x in range(5)], dtype=torch.float32)
y = torch.tensor([2*x for x in range(5)], dtype=torch.float32)

w = torch.tensor(0.0, requires_grad=True, dtype=torch.float32)

# model prediction
def forward(x):
    return w * x

# loss
def loss(y, y_pred):
    return ((y_pred - y) ** 2).mean()

# gradient
# MSE = 1/N * (w*x - y)**2
# dJ/dw = 1/N * 2x * (w*x - y)

# def gradient(x, y, y_pred):
#     return np.dot(2*x, y_pred - y).mean()

print(f"Prediction before training: f(5) = {forward(5):.3f}")

# Training
learning_rate = 0.01
n_iters = 100
for epoch in range(n_iters):
    # prediction: forward pass
    y_pred = forward(X)

    # loss
    l = loss(y, y_pred)

    # gradient = backward pass
    l.backward() # dl/dw
    # dw = gradient(X, y, y_pred)

    # update weights
    with torch.no_grad():
        w -= w.grad * learning_rate

    w.grad.zero_()


    if epoch % 10 == 0:
        print(f"epoch {epoch + 1}: w = {w:.3f}, loss = {l:.8f}")
print(f"Prediction after training: f(5) = {forward(5):.3f}")
