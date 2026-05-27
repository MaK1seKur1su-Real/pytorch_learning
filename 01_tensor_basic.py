import torch

# 1. 创建一个普通张量
a = torch.tensor([1, 2, 3])
print("a =", a)

# 2. 创建一个二维张量，也就是矩阵
b = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
print("b =")
print(b)

# 3. 查看张量形状
print("b.shape =", b.shape)

# 4. 创建随机张量
x = torch.randn(3, 3)
print("x =")
print(x)

# 5. 矩阵乘法
y = torch.randn(3, 3)
z = x @ y
print("z = x @ y =")
print(z)

# 6. 如果有 GPU，就把张量放到 GPU 上
if torch.cuda.is_available():
    device = torch.device("cuda")
    x_gpu = x.to(device)
    y_gpu = y.to(device)
    z_gpu = x_gpu @ y_gpu

    print("GPU device:", torch.cuda.get_device_name(0))
    print("z_gpu =")
    print(z_gpu)
else:
    print("当前没有检测到 GPU")