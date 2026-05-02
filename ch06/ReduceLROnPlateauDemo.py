import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ===================== 1. 数据准备（拆分训练集/验证集） =====================
# 复用之前的标准化数据
area_std = np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0])
area_std = (area_std - area_std.mean()) / area_std.std()
price_std = np.array([85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0])
price_std = (price_std - price_std.mean()) / price_std.std()

# 转换为张量
X = torch.tensor(area_std.reshape(-1, 1), dtype=torch.float32)
y = torch.tensor(price_std.reshape(-1, 1), dtype=torch.float32)

# 拆分训练集（80%）和验证集（20%）
train_size = int(0.8 * len(X))
val_size = len(X) - train_size
X_train, X_val = X[:train_size], X[train_size:]
y_train, y_val = y[:train_size], y[train_size:]

# 构建数据加载器
train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)  # 验证集不打乱


# ===================== 2. 重新定义模型（和之前一致） =====================
class SimpleRegressor(nn.Module):
    def __init__(self):
        super(SimpleRegressor, self).__init__()
        self.fc1 = nn.Linear(1, 8)
        self.fc2 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out


model = SimpleRegressor()

# ===================== 3. 配置优化器和学习率调度器 =====================
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 定义学习率调度器（核心）
# monitor：监控验证损失；patience：3轮不下降则调整；factor：学习率×0.5
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='min',  # 损失越小越好
    factor=0.5,  # 学习率衰减因子
    patience=3,  # 容忍3轮损失不下降
)

# ===================== 4. 训练+验证+动态调学习率 =====================
epochs = 50
best_val_loss = float('inf')  # 记录最优验证损失

for epoch in range(epochs):
    # 训练阶段
    model.train()
    train_loss = 0.0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    avg_train_loss = train_loss / len(train_loader)

    # 验证阶段（无梯度计算，节省资源）
    model.eval()
    val_loss = 0.0
    with torch.no_grad():  # 禁用梯度计算，加速验证
        for batch_X, batch_y in val_loader:
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            val_loss += loss.item()
    avg_val_loss = val_loss / len(val_loader)

    # 学习率调度器更新（必须在验证后调用）
    scheduler.step(avg_val_loss)

    # 打印日志
    print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # 保存最优模型（新手可选）
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), 'best_model.pth')

print(f"\n训练完成，最优验证损失：{best_val_loss:.4f}")
# 训练完成，最优验证损失：0.0233
print("学习率调整完成，可查看日志确认是否触发衰减")