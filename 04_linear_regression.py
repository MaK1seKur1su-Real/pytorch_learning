import torch
import torch.nn as nn
import torch.optim as optim

# =========================
# 1. 准备训练数据
# =========================
# 我们人为制造一组数据：
# y = 2x + 3
# 让模型自己去学习 w=2, b=3

x_train = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
])

y_train = torch.tensor([
    [5.0],
    [7.0],
    [9.0],
    [11.0],
    [13.0],
])

# =========================
# 2. 定义线性模型
# =========================
# nn.Linear(1, 1) 表示：
# 输入是 1 个数 x
# 输出是 1 个数 y
# 模型形式就是：y = w*x + b

model = nn.Linear(1, 1)

# =========================
# 3. 定义损失函数
# =========================
# MSELoss 是均方误差
# 预测值和真实值差得越远，loss 越大

loss_fn = nn.MSELoss()

# =========================
# 4. 定义优化器
# =========================
# SGD 是最基础的梯度下降优化器
# lr 是学习率

optimizer = optim.SGD(model.parameters(), lr=0.01)

# =========================
# 5. 开始训练
# =========================

for epoch in range(1000):
    # 前向计算：用当前模型预测 y
    y_pred = model(x_train)

    # 计算预测值和真实值之间的误差
    loss = loss_fn(y_pred, y_train)

    # 清空上一轮梯度
    optimizer.zero_grad()

    # 反向传播：自动计算梯度
    loss.backward()

    # 更新模型参数 w 和 b
    optimizer.step()

    # 每 100 次打印一次结果
    if epoch % 100 == 0:
        w = model.weight.item()
        b = model.bias.item()
        print(f"epoch {epoch:04d}: loss = {loss.item():.6f}, w = {w:.4f}, b = {b:.4f}")

# =========================
# 6. 训练完成后查看最终结果
# =========================

final_w = model.weight.item()
final_b = model.bias.item()

print("\n训练完成")
print(f"学到的 w = {final_w:.4f}")
print(f"学到的 b = {final_b:.4f}")

# =========================
# 7. 测试模型
# =========================
# 输入 x = 6，真实结果应该是 y = 2*6 + 3 = 15

x_test = torch.tensor([[6.0]])
y_test = model(x_test)

print(f"\n当 x = 6 时，模型预测 y = {y_test.item():.4f}")