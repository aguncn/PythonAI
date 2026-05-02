import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader
from matplotlib.font_manager import FontProperties
# 设置字体路径
plt.rcParams['font.sans-serif'] = ['SimHei']  # 例如使用SimHei字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 设置随机种子，保证结果能复现
torch.manual_seed(42)
np.random.seed(42)

# 1. 生成模拟的股价数据（1000天，4个特征：开盘、最高、最低、收盘）
days = 1000
# 模拟收盘价：先涨后跌，符合真实股价波动
close_price = np.cumsum(np.random.randn(days)) + 100  # 基础波动+初始价100
# 开盘价=前一天收盘价±小波动
open_price = close_price[:-1] + np.random.randn(days-1) * 0.5
open_price = np.insert(open_price, 0, close_price[0])  # 第一天开盘价=收盘价
# 最高价=收盘价+随机涨幅
high_price = close_price + np.random.rand(days) * 2
# 最低价=收盘价-随机跌幅
low_price = close_price - np.random.rand(days) * 2

# 构造DataFrame，模拟真实股票数据格式
stock_data = pd.DataFrame({
    'open': open_price,
    'high': high_price,
    'low': low_price,
    'close': close_price
}, index=pd.date_range(start='2020-01-01', periods=days))

# 2. 展示数据样例（新手直观理解）
print("=== 模拟股票数据样例（前5行）===")
print(stock_data.head())
print("\n=== 数据基本信息 ===")
print(f"数据总天数：{len(stock_data)}")
print(f"收盘价范围：{stock_data['close'].min():.2f} ~ {stock_data['close'].max():.2f}")

# 3. 可视化收盘价走势（直观看时序规律）
plt.figure(figsize=(12, 4))
plt.plot(stock_data['close'], color='#0066cc', linewidth=1.2)
plt.title('模拟股票收盘价走势（2020-2022）', fontsize=12)
plt.xlabel('日期')
plt.ylabel('收盘价（元）')
plt.grid(alpha=0.3)
plt.show()
plt.savefig('模拟股票收盘价走势.png')
print("图片已保存为 模拟股票收盘价走势.png，请在当前目录下查看。")

# 4. 数据标准化（MinMaxScaler缩放到0~1，比Z-score更易理解）
scaler = MinMaxScaler(feature_range=(0, 1))
# 对所有特征标准化
scaled_data = scaler.fit_transform(stock_data)
# 把标准化后的数据转回DataFrame，方便后续处理
scaled_df = pd.DataFrame(scaled_data, columns=stock_data.columns, index=stock_data.index)

# 5. 构造时序样本：用过去10天数据，预测第11天收盘价
seq_len = 10  # 时间窗口：10天
X = []  # 输入：10天的4个特征
y = []  # 输出：第11天的收盘价

for i in range(seq_len, len(scaled_df)):
    # 取前10天的所有特征作为输入
    X.append(scaled_df.iloc[i-seq_len:i, :].values)
    # 取第11天的收盘价作为输出
    y.append(scaled_df.iloc[i, scaled_df.columns.get_loc('close')])

# 转换为numpy数组
X = np.array(X)
y = np.array(y)

# 6. 划分训练集/测试集（8:2，时序数据不能打乱！）
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# 7. 转换为PyTorch张量（模型只能处理张量）
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)  # 增加维度适配模型
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# 8. 创建DataLoader（批量训练用）
batch_size = 16  # 小批次，新手训练更快
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)  # 时序数据不打乱
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 打印样本形状，验证是否正确（新手必看）
print("\n=== 样本形状验证 ===")
print(f"训练集输入形状：{X_train.shape} → （样本数, 时间窗口, 特征数）")
print(f"训练集输出形状：{y_train.shape} → （样本数, 1）")
print(f"训练集批次数量：{len(train_loader)}")

import torch.nn as nn
import torch.optim as optim


# 1. 定义LSTM模型（极简版）
class SimpleLSTM(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=32, output_dim=1):
        super(SimpleLSTM, self).__init__()
        # LSTM层：输入维度=4（4个特征），隐藏层维度=32（新手不用改）
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            batch_first=True  # 输入格式：（批次, 时间窗口, 特征数），符合我们的样本
        )
        # 全连接层：把LSTM输出转换成1个预测值（收盘价）
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # 前向传播：输入→LSTM→全连接→输出
        lstm_out, _ = self.lstm(x)  # LSTM输出：（批次, 10, 32）
        # 只取最后一个时间步的输出（因为要预测1个值）
        last_step_out = lstm_out[:, -1, :]  # （批次, 32）
        output = self.fc(last_step_out)  # （批次, 1）
        return output


# 2. 初始化模型、损失函数、优化器
model = SimpleLSTM(input_dim=4, hidden_dim=32, output_dim=1)
criterion = nn.MSELoss()  # 均方误差：回归任务（预测数值）的标配
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam优化器：新手不用调参


# 3. 定义训练函数（新手能看懂的极简版）
def train_model(model, train_loader, criterion, optimizer, epochs=20):
    model.train()  # 模型设为训练模式
    loss_history = []  # 记录每轮损失，看训练效果

    for epoch in range(epochs):
        total_loss = 0.0
        # 遍历每个批次
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()  # 清空梯度（必做：避免梯度累积）
            pred = model(batch_X)  # 模型预测
            loss = criterion(pred, batch_y)  # 计算损失
            loss.backward()  # 反向传播：算梯度
            optimizer.step()  # 更新参数：调权重
            total_loss += loss.item()  # 累计损失

        # 计算本轮平均损失
        avg_loss = total_loss / len(train_loader)
        loss_history.append(avg_loss)
        # 打印训练进度（新手看得到效果）
        if (epoch + 1) % 5 == 0:
            print(f"第{epoch + 1}轮训练，平均损失：{avg_loss:.6f}")

    return model, loss_history


# 4. 开始训练（新手训练20轮，速度快）
print("=== 开始训练模型 ===")
trained_model, loss_history = train_model(model, train_loader, criterion, optimizer, epochs=20)

# 5. 可视化训练损失（看模型是否在学习）
plt.figure(figsize=(10, 4))
plt.plot(loss_history, color='#ff6600', linewidth=1.2)
plt.title('模型训练损失变化', fontsize=12)
plt.xlabel('训练轮数')
plt.ylabel('均方误差损失')
plt.grid(alpha=0.3)
plt.show()
plt.savefig('模型训练损失变化.png')
print("图片已保存为 模型训练损失变化.png，请在当前目录下查看。")


# 1. 模型评估函数
def evaluate_model(model, test_loader, scaler):
    model.eval()  # 模型设为评估模式（不更新参数）
    y_true = []  # 真实值
    y_pred = []  # 预测值

    with torch.no_grad():  # 评估时不用算梯度，节省资源
        for batch_X, batch_y in test_loader:
            pred = model(batch_X)
            # 把张量转成numpy数组，存入列表
            y_true.extend(batch_y.numpy())
            y_pred.extend(pred.numpy())

    # 转换为numpy数组
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 反标准化：把0~1的数值转回真实股价（重点：标准化后要还原）
    # 步骤：构造全特征数组→替换收盘价→反标准化→提取收盘价
    def inverse_scaler(y, scaler):
        # 构造和原特征数一致的数组（4列）
        dummy = np.zeros((len(y), 4))
        dummy[:, scaler.feature_names_in_.tolist().index('close')] = y.flatten()
        # 反标准化
        inv_dummy = scaler.inverse_transform(dummy)
        # 提取收盘价列
        return inv_dummy[:, scaler.feature_names_in_.tolist().index('close')]

    # 反标准化真实值和预测值
    y_true_inv = inverse_scaler(y_true, scaler)
    y_pred_inv = inverse_scaler(y_pred, scaler)

    # 计算评估指标
    mae = np.mean(np.abs(y_true_inv - y_pred_inv))  # 平均绝对误差：平均差多少钱
    rmse = np.sqrt(np.mean((y_true_inv - y_pred_inv) ** 2))  # 均方根误差：对大误差更敏感

    print("\n=== 模型评估结果 ===")
    print(f"平均绝对误差（MAE）：{mae:.2f} 元 → 预测值平均差{mae:.2f}元")
    print(f"均方根误差（RMSE）：{rmse:.2f} 元 → 大误差的平均差{rmse:.2f}元")

    return y_true_inv, y_pred_inv


# 2. 评估测试集
y_true, y_pred = evaluate_model(trained_model, test_loader, scaler)

# 3. 可视化预测效果
plt.figure(figsize=(12, 5))
# 只画前100个点，避免曲线太密
plt.plot(y_true[:100], color='#0066cc', label='真实收盘价', linewidth=1.5)
plt.plot(y_pred[:100], color='#ff6600', label='预测收盘价', linestyle='--', linewidth=1.5)
plt.title('LSTM股价预测效果（测试集前100天）', fontsize=12)
plt.xlabel('测试集天数')
plt.ylabel('收盘价（元）')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
plt.savefig('LSTM股价预测效果.png')
print("图片已保存为 LSTM股价预测效果.png，请在当前目录下查看。")