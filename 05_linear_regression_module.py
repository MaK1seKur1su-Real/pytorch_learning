import torch
import torch.nn as nn
import torch.optim as optim


# =========================
# 1. 准备训练数据
# =========================
# 真实关系：y = 2x + 3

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
# 2. 自己定义模型类
# =========================

class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 定义一个线性层：输入 1 个特征，输出 1 个结果
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        # 定义前向传播过程
        y = self.linear(x)
        return y


# 创建模型对象
model = LinearRegressionModel()


# =========================
# 3. 定义 loss 和 optimizer
# =========================

loss_fn = nn.MSELoss()

optimizer = optim.SGD(model.parameters(), lr=0.01)


# =========================
# 4. 训练模型
# =========================

for epoch in range(1000):
    # 前向传播
    y_pred = model(x_train)

    # 计算损失
    loss = loss_fn(y_pred, y_train)

    # 清空梯度
    optimizer.zero_grad()

    # 反向传播
    loss.backward()

    # 更新参数
    optimizer.step()

    # 每 100 轮打印一次
    if epoch % 100 == 0:
        w = model.linear.weight.item()
        b = model.linear.bias.item()
        print(f"epoch {epoch:04d}: loss = {loss.item():.6f}, w = {w:.4f}, b = {b:.4f}")


# =========================
# 5. 查看最终结果
# =========================

final_w = model.linear.weight.item()
final_b = model.linear.bias.item()

print("\n训练完成")
print(f"学到的 w = {final_w:.4f}")
print(f"学到的 b = {final_b:.4f}")


# =========================
# 6. 测试模型
# =========================

x_test = torch.tensor([[6.0]])
y_test = model(x_test)

print(f"\n当 x = 6 时，模型预测 y = {y_test.item():.4f}")