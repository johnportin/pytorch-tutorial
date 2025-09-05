"""
3.
Prediction: Manual
Gradients: Autograd
Loss: PyTorch Loss
Parameter Updates: Pytorch Optimizer
"""


import torch
import torch.nn as nn

size = 5

X = torch.tensor([[x] for x in range(size)], dtype=torch.float32)
y = torch.tensor([[2*x] for x in range(size)], dtype=torch.float32)

X_test = torch.tensor([5], dtype=torch.float32)

n_samples, n_features = X.shape
print(n_samples, n_features)

input_size = n_features
output_size = n_features
# model = nn.Linear(input_size, output_size)


class LinearRegression(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearRegression, self).__init__()
        # define layers
        self.lin = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.lin(x)
    
model = LinearRegression(input_size, output_size)
print(f"Prediction before training: f(5) = {model(X_test).item():.3f}")

# Training
learning_rate = 0.01
n_iters = 100
loss = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
for epoch in range(n_iters):
    # prediction: forward pass
    y_pred = model(X)

    # loss
    l = loss(y, y_pred)

    # gradient = backward pass
    l.backward() # dl/dw

    # update weights
    optimizer.step()

    # empty gradients after optimizer step
    optimizer.zero_grad()


    if epoch % 10 == 0:
        [w, b] = model.parameters()
        print(f"epoch {epoch + 1}: w = {w[0][0].item():.3f}, loss = {l:.8f}")
print(f"Prediction after training: f(5) = {model(X_test).item():.3f}")
