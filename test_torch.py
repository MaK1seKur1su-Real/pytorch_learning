import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))

    x = torch.randn(3, 3).cuda()
    y = torch.randn(3, 3).cuda()
    z = x @ y

    print("x:")
    print(x)
    print("z = x @ y:")
    print(z)
else:
    print("没有检测到 GPU，当前使用 CPU")