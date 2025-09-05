import torch

# x.backward() computes gradients
# weights.grad_zero_() zeros out the gradients so they don't carry over to the next computation.

x = torch.randn(3, requires_grad=True)
print(x)

y = x + 2
print(y)

z = y * y * 2
print(z)

# z = z.mean()
# print(z)

# Required to make v since z is not a scalar tensor
v = torch.tensor([0.1, 1.0, 0.001], dtype=torch.float32)
z.backward(v)
print(x.grad)


# Options for removing the requires grad property
# x.required_grad_(False)
# x.detach()
# withy torch.no_grad()

# x.requires_grad_(False)
# y=x.detach()
# with torch.no_grad():
#     y = x + 2
# print(y)

# ????
weights = torch.ones(4, requires_grad=True)
iters = 4
for epoch in range(iters):
    model_output = (weights * 3).sum()
    model_output.backward()
    print(weights.grad)
    weights.grad.zero_()

optimizer = torch.optim.SGD(weights, lr=0.01)
optimizer.step()
optimizer.zero_grad()