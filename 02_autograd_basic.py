import torch

# 创建一个变量 x，并告诉 PyTorch：我需要对它求导
x = torch.tensor(2.0, requires_grad=True)

# 定义一个简单函数：y = x^2 + 3x + 1
y = x ** 2 + 3 * x + 1

# 自动反向传播，也就是自动求导
y.backward()

print("x =", x)
print("y =", y)
print("dy/dx =", x.grad)