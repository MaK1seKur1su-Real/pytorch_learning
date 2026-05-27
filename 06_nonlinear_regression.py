import torch
import torch.nn as nn
import torch.optim as optim


# =========================
# 1. 准备训练数据
# =========================
# 真实关系：
# y = x^2 + 2x + 1
# 也就是 y = (x + 1)^2

x_train = torch.tensor([
    [-3.0],
    [-2.0],
    [-1.0],
    [0.0],
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
])

y_train = x_train ** 2 + 2 * x_train + 1


# =========================
# 2. 定义非线性神经网络模型
# =========================

class NonlinearModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 第一层：输入 1 个数，输出 16 个特征
        self.layer1 = nn.Linear(1, 16)

        # 激活函数：引入非线性能力
        self.relu = nn.ReLU()

        # 第二层：输入 16 个特征，输出 1 个结果
        self.layer2 = nn.Linear(16, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        y = self.layer2(x)
        return y


model = NonlinearModel()


# =========================
# 3. 定义 loss 和 optimizer
# =========================

loss_fn = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.01)


# =========================
# 4. 开始训练
# =========================

for epoch in range(3000):
    # 前向传播：模型预测
    y_pred = model(x_train)

    # 计算 loss
    loss = loss_fn(y_pred, y_train)

    # 清空上一轮梯度
    optimizer.zero_grad()

    # 反向传播：自动求导
    loss.backward()

    # 更新模型参数
    optimizer.step()

    # 每 300 轮打印一次
    if epoch % 300 == 0:
        print(f"epoch {epoch:04d}: loss = {loss.item():.6f}")


# =========================
# 5. 训练完成后测试模型
# =========================

print("\n训练完成")

x_test = torch.tensor([
    [-2.0],
    [0.0],
    [2.0],
    [6.0],
])

y_true = x_test ** 2 + 2 * x_test + 1
y_pred = model(x_test)

print("\n测试结果：")
for i in range(len(x_test)):
    print(
        f"x = {x_test[i].item():.1f}, "
        f"真实 y = {y_true[i].item():.4f}, "
        f"预测 y = {y_pred[i].item():.4f}"
    )