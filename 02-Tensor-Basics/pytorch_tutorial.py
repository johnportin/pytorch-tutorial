import torch
import numpy as np

print(f"Creating tensors with different datatypes, dimensions, and values")
tensors = [torch.tensor([1.0, 2]), torch.zeros(3, 2, dtype=int), torch.ones(1, 4, dtype=float)]

for t in tensors:
    print(f"{t=}")

print("Basic operations on tensors")
x = torch.rand(2, 2)
y = torch.rand(2, 2)
print(x, y)
z = x + y
print(f"x + y = \n \t{x} + {y} = {z}")
print(f"Using torch.add: {torch.add(x, y)}")

print("Inplace operations in pytorch are denoted by a TRAILING UNDERSCORE: .add_")
print(f"x + y using .add_: {x.add_(y)=}")
print(f"{x=}")

z = x - y
z = torch.sub(x, y)

z = x * y
z = torch.mul(x, y)
y.mul_(x) # modifies y

z = x / y
z = torch.div(x, y )
x.div_(y)

# Slices
x = torch.rand(5, 3)
print(x)
print(x[:, 0]) # all rows, 0th column
print(x[1, :]) # all columns, 1st row
print(x[1,1])
print(x[1,1].item())

# Reshaping
print("Reshaping tensors")
x = torch.rand(4,4)
print(x)
y = x.view(16)
print(f"{y=}")
z = x.view(2, 8)
print(f"{z=}")
w = x.view(-1, 8)
print(f"{w.size()} {w}")

# Interacting with Numpy
print(f"When working on the gpu, a and b occupy the same space in memory. \n Modifying one changes the other!")
a = torch.ones(5)
print(a)
b = a.numpy()
print(b)
print(type(b))
print(type(a))
a.add_(1)
print(a)
print(b)

c = torch.from_numpy(b)
print(c)

# Checking for cuda availability
if torch.cuda.is_available():
    device = torch.device("cuda")
    x = torch.ones(2, 5, device = device)
    y = torch.ones(5)
    y = y.to(device)
    x = torch.ones(2, 5, device=device)
    y = torch.ones(2, 5, device=device)
    z = x + y
    z = z.cpu()
    print(z)

# Requires grad
# incidates that this tensors will be used in a gradient computation
# We will find out more later.
x = torch.ones(5, required_grad=True)
print(x)
