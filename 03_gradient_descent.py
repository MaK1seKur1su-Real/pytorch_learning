import torch

# 我们想让 x 逐渐接近 5
# 定义损失函数：loss = (x - 5)^2
# 当 x = 5 时，loss 最小，为 0

x = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.1

for step in range(20):
    # 计算损失
    loss = (x - 5) ** 2

    # 反向传播，计算梯度
    loss.backward()

    # 不让 PyTorch 记录下面的手动更新过程
    with torch.no_grad():
        x -= learning_rate * x.grad

    # 清空上一轮的梯度
    x.grad.zero_()

    print(f"step {step:02d}: x = {x.item():.4f}, loss = {loss.item():.4f}")
    