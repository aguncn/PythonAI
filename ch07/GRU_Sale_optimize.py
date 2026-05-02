import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader

# 设置字体路径
plt.rcParams['font.sans-serif'] = ['SimHei']  # 例如使用SimHei字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 固定随机种子，保证结果可复现
torch.manual_seed(42)
np.random.seed(42)

# 1. 生成1000天基础数据
days = 1000
dates = pd.date_range(start='2022-01-01', periods=days)

# 基础销量：随时间缓慢增长，叠加随机波动
base_sales = np.cumsum(np.random.randn(days) * 2) + 200  # 初始销量200瓶/天
# 气温特征：模拟季节变化（正弦曲线），夏季高、冬季低
temperature = 15 + 10 * np.sin(np.linspace(0, 4*np.pi, days)) + np.random.randn(days) * 1
# 促销特征：每周六促销（1=促销，0=无），促销日销量+30%
promotion = np.array([1 if d.weekday() == 5 else 0 for d in dates])
# 节假日特征：每月1号、15号为小节日（1=节假日，0=无），销量+20%
holiday = np.array([1 if d.day in [1,15] else 0 for d in dates])

# 最终销量：基础销量 + 气温影响 + 促销/节假日加成
sales = base_sales + temperature * 3 + promotion * 60 + holiday * 40
# 限制销量为正数（真实场景销量不可能为负）
sales = np.clip(sales, 100, None)

# 构造DataFrame，模拟真实销量数据格式
sales_data = pd.DataFrame({
    'temperature': temperature.round(1),
    'promotion': promotion,
    'holiday': holiday,
    'sales': sales.round(0)  # 销量取整
}, index=dates)

# 2. 展示数据样例（新手直观理解）
print("=== 模拟商品销量数据样例（前7行）===")
print(sales_data.head(7))
print("\n=== 数据基本信息 ===")
print(f"数据总天数：{len(sales_data)}")
print(f"日销量范围：{sales_data['sales'].min()} ~ {sales_data['sales'].max()} 瓶")
print(f"促销日占比：{sales_data['promotion'].sum()/len(sales_data)*100:.1f}%")

# 3. 可视化销量走势（直观看时序规律）
plt.figure(figsize=(12, 4))
plt.plot(sales_data['sales'], color='#2ecc71', linewidth=1.2, label='日销量')
# 标注促销日（红色点）
promo_days = sales_data[sales_data['promotion']==1].index
plt.scatter(promo_days, sales_data.loc[promo_days, 'sales'],
            color='#e74c3c', s=10, label='促销日')
plt.title('瓶装水日销量走势（2022-2024）', fontsize=12)
plt.xlabel('日期')
plt.ylabel('销量（瓶）')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
plt.savefig('瓶装水日销量走势.png')
print("图片已保存为 瓶装水日销量走势.png，请在当前目录下查看。")

# 4. 数据标准化（MinMaxScaler缩放到0~1，新手易理解）
scaler = MinMaxScaler(feature_range=(0, 1))
# 对所有特征（气温、促销、节假日、销量）标准化
scaled_data = scaler.fit_transform(sales_data)
scaled_df = pd.DataFrame(scaled_data, columns=sales_data.columns, index=sales_data.index)

# 5. 构造时序样本：用过去14天数据，预测第15天销量
seq_len = 14  # 时间窗口：2周（14天）
X = []  # 输入：14天的4个特征
y = []  # 输出：第15天的销量

for i in range(seq_len, len(scaled_df)):
    # 取前14天的所有特征作为输入
    X.append(scaled_df.iloc[i-seq_len:i, :].values)
    # 取第15天的销量作为输出（目标列索引：3）
    y.append(scaled_df.iloc[i, 3])

# 转换为numpy数组
X = np.array(X)
y = np.array(y)

# 6. 划分训练集/测试集（8:2，时序数据绝不打乱！）
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 7. 转换为PyTorch张量（模型专属格式）
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
# 增加维度：(样本数,) → (样本数,1)，适配模型输出
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# 8. 创建DataLoader（批量训练，新手用小批次）
batch_size = 16  # 小批次：训练快，不易过拟合
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

# 时序数据必须shuffle=False！新手重点
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 验证样本形状（新手必做：避免维度错误）
print("\n=== 样本形状验证 ===")
print(f"训练集输入形状：{X_train.shape} → （样本数, 时间窗口, 特征数）")
print(f"训练集输出形状：{y_train.shape} → （样本数, 1）")
print(f"训练集批次数量：{len(train_loader)}")

import torch.nn as nn
import torch.optim as optim


# 优化技巧1：增加GRU层数
class TwoLayerGRU(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=32, output_dim=1):
        super().__init__()
        # 两层GRU：num_layers=2
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        gru_out, _ = self.gru(x)
        output = self.fc(gru_out[:, -1, :])
        return output

# 优化技巧3：批量归一化（适配GRU轻量化特点）
class GRUWithBN(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=32, output_dim=1):
        super().__init__()
        self.bn = nn.BatchNorm1d(input_dim)  # 批量归一化
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        # 对每个时间步做归一化
        x = x.permute(0, 2, 1)  # 调整维度：(批次, 特征, 时间步)
        x = self.bn(x)
        x = x.permute(0, 2, 1)  # 还原维度
        gru_out, _ = self.gru(x)
        output = self.fc(gru_out[:, -1, :])
        return output

# 2. 初始化模型、损失函数、优化器
model = TwoLayerGRU(input_dim=4, hidden_dim=32, output_dim=1)
# model = GRUWithBN(input_dim=4, hidden_dim=32, output_dim=1)
criterion = nn.MSELoss()  # 回归任务标配：均方误差
# 优化技巧2：学习率调整
optimizer = optim.Adam(model.parameters(), lr=0.0005)  # 更小的学习率，更稳定


# 3. 定义训练函数（新手能逐行看懂）
def train_gru(model, train_loader, criterion, optimizer, epochs=20):
    model.train()  # 训练模式
    loss_history = []  # 记录损失，看训练效果

    for epoch in range(epochs):
        total_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()  # 清空梯度（新手必做）
            pred = model(batch_X)  # 模型预测
            loss = criterion(pred, batch_y)  # 计算损失
            loss.backward()  # 反向传播算梯度
            optimizer.step()  # 更新参数
            total_loss += loss.item()

        # 计算本轮平均损失
        avg_loss = total_loss / len(train_loader)
        loss_history.append(avg_loss)
        # 每5轮打印一次（新手看得到进度）
        if (epoch + 1) % 5 == 0:
            print(f"第{epoch + 1}轮训练，平均损失：{avg_loss:.6f}")

    return model, loss_history


# 4. 开始训练（20轮：速度快，新手易验证）
print("=== 开始训练GRU模型 ===")
trained_gru, loss_history = train_gru(model, train_loader, criterion, optimizer, epochs=20)

# 5. 可视化训练损失（看模型是否在学习）
plt.figure(figsize=(10, 4))
plt.plot(loss_history, color='#9b59b6', linewidth=1.2)
plt.title('GRU模型训练损失变化', fontsize=12)
plt.xlabel('训练轮数')
plt.ylabel('均方误差损失')
plt.grid(alpha=0.3)
plt.show()
plt.savefig('GRU模型训练损失变化.png')
print("图片已保存为 GRU模型训练损失变化.png，请在当前目录下查看。")


# 1. 评估函数（适配销量预测场景）
def evaluate_gru(model, test_loader, scaler):
    model.eval()  # 评估模式：不更新参数
    y_true = []
    y_pred = []

    with torch.no_grad():  # 禁用梯度，节省资源
        for batch_X, batch_y in test_loader:
            pred = model(batch_X)
            y_true.extend(batch_y.numpy())
            y_pred.extend(pred.numpy())

    # 转换为numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 反标准化：转回真实销量（新手核心步骤）
    def inverse_sales(y, scaler):
        # 构造4列dummy数组，仅替换销量列
        dummy = np.zeros((len(y), 4))
        dummy[:, 3] = y.flatten()  # 销量列索引为3
        inv_dummy = scaler.inverse_transform(dummy)
        return inv_dummy[:, 3]  # 提取真实销量

    # 反标准化真实值和预测值
    y_true_inv = inverse_sales(y_true, scaler)
    y_pred_inv = inverse_sales(y_pred, scaler)

    # 计算业务可理解的指标
    mae = np.mean(np.abs(y_true_inv - y_pred_inv))  # 平均误差（瓶）
    rmse = np.sqrt(np.mean((y_true_inv - y_pred_inv) ** 2))  # 均方根误差（瓶）
    # 准确率：误差≤10瓶的占比（业务常用）
    acc = np.sum(np.abs(y_true_inv - y_pred_inv) <= 10) / len(y_true_inv) * 100

    print("\n=== GRU模型评估结果（测试集）===")
    print(f"平均绝对误差（MAE）：{mae:.1f} 瓶 → 预测值平均差{mae:.1f}瓶")
    print(f"均方根误差（RMSE）：{rmse:.1f} 瓶 → 大误差平均差{rmse:.1f}瓶")
    print(f"准确率（误差≤10瓶）：{acc:.1f}% → 大部分预测误差在10瓶内")

    return y_true_inv, y_pred_inv


# 2. 评估测试集
y_true, y_pred = evaluate_gru(trained_gru, test_loader, scaler)

# 3. 可视化预测效果（前100天，新手易观察）
plt.figure(figsize=(12, 5))
plt.plot(y_true[:100], color='#2ecc71', label='真实销量', linewidth=1.5)
plt.plot(y_pred[:100], color='#e67e22', label='GRU预测销量', linestyle='--', linewidth=1.5)
plt.title('GRU销量预测效果（测试集前100天）', fontsize=12)
plt.xlabel('测试集天数')
plt.ylabel('销量（瓶）')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
plt.savefig('GRU销量预测效果.png')
print("图片已保存为 GRU销量预测效果.png，请在当前目录下查看。")