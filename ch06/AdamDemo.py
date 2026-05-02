import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ===================== 1. 数据准备（复用之前清洗后的房价数据） =====================
# 模拟清洗+标准化后的房价数据（新手可直接用，和前文逻辑一致）
# 面积标准化后数据（均值0，标准差1）
area_std = np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0])
area_std = (area_std - area_std.mean()) / area_std.std()  # 标准化
# 房价标准化后数据
price_std = np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0])
price_std = (price_std - price_std.mean()) / price_std.std()

# 转换为PyTorch张量（float32是PyTorch默认浮点类型）
X = torch.tensor(area_std.reshape(-1, 1), dtype=torch.float32)  # 特征：(7,1)
y = torch.tensor(price_std.reshape(-1, 1), dtype=torch.float32)  # 标签：(7,1)

# 构建数据集和数据加载器（小批量训练必备）
dataset = TensorDataset(X, y)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)  # 批次大小2，打乱数据


# ===================== 2. 定义神经网络模型 =====================
class SimpleRegressor(nn.Module):
    """简单的回归神经网络"""

    def __init__(self):
        super(SimpleRegressor, self).__init__()
        self.fc1 = nn.Linear(1, 8)  # 输入层(1维)→隐藏层(8维)
        self.fc2 = nn.Linear(8, 1)  # 隐藏层→输出层(1维，回归任务无激活)
        self.relu = nn.ReLU()  # 激活函数

    def forward(self, x):
        """前向传播（必须实现的核心方法）"""
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out


# 初始化模型
model = SimpleRegressor()

# ===================== 3. 配置优化器和损失函数 =====================
criterion = nn.MSELoss()  # 回归任务用MSE损失
optimizer = optim.Adam(model.parameters(), lr=0.01)  # Adam优化器，学习率0.01

# ===================== 4. 训练模型 =====================
epochs = 50  # 训练轮数
loss_history = []  # 记录损失变化

for epoch in range(epochs):
    model.train()  # 切换到训练模式（PyTorch规范）
    epoch_loss = 0.0

    # 按小批量训练
    for batch_X, batch_y in dataloader:
        # 1. 清零梯度（PyTorch核心：梯度会累加，必须手动清零）
        optimizer.zero_grad()
        # 2. 前向传播
        outputs = model(batch_X)
        # 3. 计算损失
        loss = criterion(outputs, batch_y)
        # 4. 反向传播（计算梯度）
        loss.backward()
        # 5. 更新参数（Adam核心步骤）
        optimizer.step()

        epoch_loss += loss.item()  # 累加批次损失

    # 计算本轮平均损失
    avg_loss = epoch_loss / len(dataloader)
    loss_history.append(avg_loss)

    # 每10轮打印一次结果
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch + 1}/{epochs}], Average Loss: {avg_loss:.4f}")

# 打印最终损失
print(f"\nAdam优化器训练完成，最终平均损失：{loss_history[-1]:.4f}")