import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
import pywt  # 需提前安装：pip install PyWavelets

# 设置字体路径
plt.rcParams['font.sans-serif'] = ['SimHei']  # 例如使用SimHei字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 固定随机种子，保证结果可复现
np.random.seed(42)

# 1. 生成模拟健康电机振动数据（1000个样本，每个样本512维，200ms采样）
sample_num = 1000  # 1000个健康样本
sample_len = 512  # 每个样本512个采样点
fs = 2560  # 采样频率：2560Hz（512点/200ms）

# 健康电机振动特征：50Hz（工频）+ 100Hz（倍频）为主频率，叠加小幅随机波动
t = np.linspace(0, 0.2, sample_len, endpoint=False, dtype=np.float32)  # 统一float32
vibration_healthy = []
for _ in range(sample_num):
    # 基础振动：50Hz正弦波 + 100Hz正弦波（float32）
    base = 0.5 * np.sin(2 * np.pi * 50 * t).astype(np.float32) + 0.3 * np.sin(2 * np.pi * 100 * t).astype(np.float32)
    # 小幅随机波动（健康噪声）
    noise = np.random.randn(sample_len).astype(np.float32) * 0.05
    # 合成健康振动数据（确保float32）
    healthy = base + noise
    vibration_healthy.append(healthy)

# 转换为数组，强制float32，形状：(样本数, 采样点)
vibration_healthy = np.array(vibration_healthy, dtype=np.float32)


# 2. 小波变换：将一维振动时序转二维时频图（修正填充问题，统一float32）
def wavelet_transform(data, wavelet='db4', level=5, target_shape=(16, 32)):
    """
    小波变换转时频图（适配float32，避免填充负数）
    data: 一维振动数据（512维，float32）
    target_shape: 输出时频图形状（高, 宽）
    """
    # 小波多尺度分解
    coeffs = pywt.wavedec(data, wavelet, level=level)
    # 拼接所有分量为一维数组
    cA = coeffs[0].astype(np.float32)  # 近似分量（低频）
    cD = [d.astype(np.float32) for d in coeffs[1:]]  # 细节分量（高频）
    all_coeffs = np.concatenate([cA] + cD)

    # 统一长度：超过截断，不足补零（float32）
    target_len = target_shape[0] * target_shape[1]
    if len(all_coeffs) > target_len:
        all_coeffs = all_coeffs[:target_len]
    else:
        pad_len = target_len - len(all_coeffs)
        all_coeffs = np.pad(all_coeffs, (0, pad_len), 'constant').astype(np.float32)

    # 重塑为目标形状，返回float32
    return all_coeffs.reshape(target_shape).astype(np.float32)


# 对所有健康样本做小波变换（float32）
spec_healthy = np.array([wavelet_transform(sample) for sample in vibration_healthy], dtype=np.float32)
# 调整形状：(样本数, 通道数, 高度, 宽度) → 适配PyTorch卷积输入（float32）
spec_healthy = spec_healthy[:, np.newaxis, :, :]  # (1000, 1, 16, 32)

# 3. 加高斯噪声模拟工业干扰（构造带噪输入，float32）
noise_level = 0.1  # 噪声强度
spec_noisy = spec_healthy + np.random.randn(*spec_healthy.shape).astype(np.float32) * noise_level

# 4. 划分训练集/测试集（8:2，时序数据不打乱，保持float32）
train_size = int(0.8 * sample_num)
train_clean = spec_healthy[:train_size]
train_noisy = spec_noisy[:train_size]
test_clean = spec_healthy[train_size:]
test_noisy = spec_noisy[train_size:]

# 5. 生成故障样本（模拟轴承磨损，float32）
vibration_fault = []
for _ in range(50):  # 50个故障样本
    base = 0.5 * np.sin(2 * np.pi * 50 * t).astype(np.float32) + 0.3 * np.sin(2 * np.pi * 100 * t).astype(np.float32)
    # 增加200Hz异常频率（轴承磨损特征）
    fault = base + 0.4 * np.sin(2 * np.pi * 200 * t).astype(np.float32) + np.random.randn(sample_len).astype(
        np.float32) * 0.05
    vibration_fault.append(fault)
vibration_fault = np.array(vibration_fault, dtype=np.float32)

# 故障样本转时频图+加噪声（float32）
spec_fault = np.array([wavelet_transform(sample) for sample in vibration_fault], dtype=np.float32)
spec_fault = spec_fault[:, np.newaxis, :, :]  # (50, 1, 16, 32)
spec_fault_noisy = spec_fault + np.random.randn(*spec_fault.shape).astype(np.float32) * noise_level

# 展示数据样例（直观理解）
# 取第一个样本的原始振动、时频图、带噪时频图
plt.figure(figsize=(15, 4))
# 子图1：原始振动时序
plt.subplot(1, 3, 1)
plt.plot(t, vibration_healthy[0], color='#2c3e50', linewidth=1)
plt.title('健康电机振动时序（200ms）', fontsize=10)
plt.xlabel('时间（s）')
plt.ylabel('振动幅值')
plt.grid(alpha=0.3)

# 子图2：干净时频图
plt.subplot(1, 3, 2)
plt.imshow(spec_healthy[0, 0], cmap='jet', aspect='auto')
plt.title('干净时频图（小波变换）', fontsize=10)
plt.colorbar(shrink=0.8)

# 子图3：带噪时频图
plt.subplot(1, 3, 3)
plt.imshow(spec_noisy[0, 0], cmap='jet', aspect='auto')
plt.title('带噪时频图（工业干扰）', fontsize=10)
plt.colorbar(shrink=0.8)

plt.tight_layout()
plt.show()
plt.savefig('CAE电机振动时序.png')
print("图片已保存为 CAE电机振动时序.png，请在当前目录下查看。")

# 打印数据形状和类型（验证）
print("=== 数据准备完成 ===")
print(f"健康样本形状：{spec_healthy.shape}，类型：{spec_healthy.dtype}")
print(f"故障样本形状：{spec_fault.shape}，类型：{spec_fault.dtype}")
print(f"训练集形状：{train_clean.shape}，测试集形状：{test_clean.shape}")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

# 固定PyTorch随机种子
torch.manual_seed(42)
# 确保模型在CPU/GPU上均使用float32
torch.set_default_dtype(torch.float32)


# 1. 定义去噪卷积自编码器（带稀疏约束，适配float32）
class SparseDenoisingCAE(nn.Module):
    def __init__(self, input_channels=1, hidden_dim=64, sparse_coeff=0.01):
        super(SparseDenoisingCAE, self).__init__()
        self.sparse_coeff = sparse_coeff

        # 编码器：Conv → ReLU → MaxPooling（逐层压缩）
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1, dtype=torch.float32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, dtype=torch.float32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, hidden_dim, kernel_size=3, padding=1, dtype=torch.float32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # 解码器：Upsample → ConvTranspose → ReLU（逐层重构）
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.ConvTranspose2d(hidden_dim, 32, kernel_size=3, padding=1, dtype=torch.float32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.ConvTranspose2d(32, 16, kernel_size=3, padding=1, dtype=torch.float32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.ConvTranspose2d(16, input_channels, kernel_size=3, padding=1, dtype=torch.float32),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 强制输入为float32（双重保障）
        x = x.to(dtype=torch.float32)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded, encoded

    def sparse_loss(self, encoded):
        """计算稀疏正则损失（KL散度，适配float32）"""
        rho_hat = torch.mean(encoded, dim=0)
        rho = torch.full_like(rho_hat, 0.05, dtype=torch.float32)
        # 避免除零，加微小值
        rho_hat = torch.clamp(rho_hat, 1e-8, 1 - 1e-8)
        kl = torch.sum(rho * torch.log(rho / rho_hat) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat)))
        return self.sparse_coeff * kl


# 2. 数据加载（转换为PyTorch float32张量）
batch_size = 32
# 转换为张量，强制float32
train_clean_tensor = torch.from_numpy(train_clean).to(dtype=torch.float32)
train_noisy_tensor = torch.from_numpy(train_noisy).to(dtype=torch.float32)
test_clean_tensor = torch.from_numpy(test_clean).to(dtype=torch.float32)
test_noisy_tensor = torch.from_numpy(test_noisy).to(dtype=torch.float32)
# 故障样本张量（float32）
fault_clean_tensor = torch.from_numpy(spec_fault).to(dtype=torch.float32)
fault_noisy_tensor = torch.from_numpy(spec_fault_noisy).to(dtype=torch.float32)

# 构建数据集
train_dataset = TensorDataset(train_noisy_tensor, train_clean_tensor)
test_dataset = TensorDataset(test_noisy_tensor, test_clean_tensor)

# 构建DataLoader（时序数据不打乱）
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 3. 初始化模型、损失函数、优化器（float32）
model = SparseDenoisingCAE(input_channels=1, hidden_dim=64, sparse_coeff=0.01)
# 强制模型参数为float32
model = model.to(dtype=torch.float32)
# 损失函数（float32）
mse_loss = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)


# 4. 简化版训练函数（无早停，避免文件报错）
def train_cae_simple(model, train_loader, test_loader, mse_loss, optimizer, epochs=30):
    model.train()
    train_loss_history = []
    test_loss_history = []

    for epoch in range(epochs):
        # 训练阶段
        train_total_loss = 0.0
        for batch_noisy, batch_clean in train_loader:
            # 强制批次数据为float32
            batch_noisy = batch_noisy.to(dtype=torch.float32)
            batch_clean = batch_clean.to(dtype=torch.float32)

            optimizer.zero_grad()
            batch_pred, batch_encoded = model(batch_noisy)
            # 计算损失
            loss_mse = mse_loss(batch_pred, batch_clean)
            loss_sparse = model.sparse_loss(batch_encoded)
            total_loss = loss_mse + loss_sparse
            # 反向传播
            total_loss.backward()
            optimizer.step()
            train_total_loss += total_loss.item()

        # 验证阶段
        model.eval()
        test_total_loss = 0.0
        with torch.no_grad():
            for batch_noisy, batch_clean in test_loader:
                batch_noisy = batch_noisy.to(dtype=torch.float32)
                batch_clean = batch_clean.to(dtype=torch.float32)

                batch_pred, batch_encoded = model(batch_noisy)
                loss_mse = mse_loss(batch_pred, batch_clean)
                loss_sparse = model.sparse_loss(batch_encoded)
                test_total_loss += (loss_mse + loss_sparse).item()

        # 计算平均损失
        avg_train_loss = train_total_loss / len(train_loader)
        avg_test_loss = test_total_loss / len(test_loader)
        train_loss_history.append(avg_train_loss)
        test_loss_history.append(avg_test_loss)

        # 学习率调度
        scheduler.step(avg_test_loss)

        # 每5轮打印进度
        if (epoch + 1) % 5 == 0:
            print(f"第{epoch + 1}轮 | 训练损失：{avg_train_loss:.6f} | 验证损失：{avg_test_loss:.6f}")

    return model, train_loss_history, test_loss_history


# 5. 开始训练
print("\n=== 开始训练去噪卷积自编码器 ===")
trained_model, train_loss, test_loss = train_cae_simple(
    model, train_loader, test_loader, mse_loss, optimizer, epochs=30
)

# 6. 可视化训练损失
plt.figure(figsize=(10, 4))
plt.plot(train_loss, color='#e74c3c', label='训练损失', linewidth=1.2)
plt.plot(test_loss, color='#3498db', label='验证损失', linewidth=1.2)
plt.title('模型训练损失变化', fontsize=12)
plt.xlabel('训练轮数')
plt.ylabel('总损失（MSE + 稀疏正则）')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
plt.savefig('CAE模型训练损失变化.png')
print("图片已保存为 CAE模型训练损失变化.png，请在当前目录下查看。")


# 1. 定义异常分数计算函数（适配float32）
def calculate_anomaly_score(model, data_noisy, data_clean):
    """计算重构误差（异常分数），强制float32"""
    model.eval()
    anomaly_scores = []
    with torch.no_grad():
        for noisy, clean in zip(data_noisy, data_clean):
            # 增加批次维度 + 强制float32
            noisy = noisy.unsqueeze(0).to(dtype=torch.float32)
            clean = clean.unsqueeze(0).to(dtype=torch.float32)
            pred, _ = model(noisy)  # 核心行：数据类型匹配，不再报错
            # 计算MSE误差（float32）
            score = mse_loss(pred, clean).item()
            anomaly_scores.append(score)
    return np.array(anomaly_scores, dtype=np.float32)

# 2. 计算异常分数（健康/故障样本）
test_scores = calculate_anomaly_score(trained_model, test_noisy_tensor, test_clean_tensor)
fault_scores = calculate_anomaly_score(trained_model, fault_noisy_tensor, fault_clean_tensor)

# 确定异常阈值（健康样本95分位数）
threshold = np.percentile(test_scores, 95)
print("\n=== 模型评估结果 ===")
print(f"异常预警阈值：{threshold:.6f}")
print(f"健康样本平均异常分数：{np.mean(test_scores):.6f}")
print(f"故障样本平均异常分数：{np.mean(fault_scores):.6f}")

# 3. 可视化异常分数分布
plt.figure(figsize=(12, 5))
# 健康样本分数
plt.hist(test_scores, bins=20, color='#2ecc71', alpha=0.7, label='健康样本')
# 故障样本分数
plt.hist(fault_scores, bins=10, color='#e74c3c', alpha=0.7, label='故障样本')
# 阈值线
plt.axvline(threshold, color='#34495e', linestyle='--', label=f'阈值（95%）：{threshold:.6f}')
plt.title('健康/故障样本异常分数分布', fontsize=12)
plt.xlabel('重构误差（异常分数）')
plt.ylabel('样本数')
plt.legend()
plt.grid(alpha=0.3)
plt.show()
plt.savefig('CAE样本异常分数分布.png')
print("图片已保存为 CAE样本异常分数分布.png，请在当前目录下查看。")

# 4. 可视化重构效果（对比健康/故障样本）
# 选第一个健康样本和第一个故障样本
healthy_idx = 0
fault_idx = 0

# 健康样本重构（强制float32）
healthy_noisy = test_noisy_tensor[healthy_idx].unsqueeze(0).to(dtype=torch.float32)
healthy_clean = test_clean_tensor[healthy_idx].unsqueeze(0).to(dtype=torch.float32)
healthy_pred, _ = trained_model(healthy_noisy)

# 故障样本重构（强制float32）
fault_noisy = fault_noisy_tensor[fault_idx].unsqueeze(0).to(dtype=torch.float32)
fault_clean = fault_clean_tensor[fault_idx].unsqueeze(0).to(dtype=torch.float32)
fault_pred, _ = trained_model(fault_noisy)

# 转换为numpy（float32→float32，避免类型转换）
# 转换为numpy（增加detach()，解决梯度报错）
healthy_noisy_np = healthy_noisy.squeeze().cpu().numpy()
healthy_clean_np = healthy_clean.squeeze().cpu().numpy()
healthy_pred_np = healthy_pred.squeeze().detach().cpu().numpy()  # 核心修正
fault_noisy_np = fault_noisy.squeeze().cpu().numpy()
fault_clean_np = fault_clean.squeeze().cpu().numpy()
fault_pred_np = fault_pred.squeeze().detach().cpu().numpy()  # 同步修正

# 绘制对比图
plt.figure(figsize=(16, 8))

# 健康样本重构对比
plt.subplot(2, 3, 1)
plt.imshow(healthy_noisy_np, cmap='jet', aspect='auto')
plt.title('健康样本-带噪时频图', fontsize=10)
plt.colorbar(shrink=0.7)

plt.subplot(2, 3, 2)
plt.imshow(healthy_pred_np, cmap='jet', aspect='auto')
plt.title('健康样本-重构时频图', fontsize=10)
plt.colorbar(shrink=0.7)

plt.subplot(2, 3, 3)
plt.imshow(np.abs(healthy_clean_np - healthy_pred_np), cmap='gray', aspect='auto')
plt.title('健康样本-重构误差图', fontsize=10)
plt.colorbar(shrink=0.7)

# 故障样本重构对比
plt.subplot(2, 3, 4)
plt.imshow(fault_noisy_np, cmap='jet', aspect='auto')
plt.title('故障样本-带噪时频图', fontsize=10)
plt.colorbar(shrink=0.7)

plt.subplot(2, 3, 5)
plt.imshow(fault_pred_np, cmap='jet', aspect='auto')
plt.title('故障样本-重构时频图', fontsize=10)
plt.colorbar(shrink=0.7)

plt.subplot(2, 3, 6)
plt.imshow(np.abs(fault_clean_np - fault_pred_np), cmap='gray', aspect='auto')
plt.title('故障样本-重构误差图', fontsize=10)
plt.colorbar(shrink=0.7)

plt.tight_layout()
plt.show()
plt.savefig('CAE故障样本-重构误差图.png')
print("图片已保存为 CAE故障样本-重构误差图.png，请在当前目录下查看。")

# 5. 可视化误差热力图
all_scores = np.concatenate([test_scores, fault_scores])
score_bins = np.linspace(0, np.max(all_scores), 50, dtype=np.float32)
healthy_counts, _ = np.histogram(test_scores, bins=score_bins)
fault_counts, _ = np.histogram(fault_scores, bins=score_bins)
heatmap_data = np.vstack([healthy_counts, fault_counts])

plt.figure(figsize=(14, 4))
plt.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
plt.title('健康/故障样本异常分数热力图', fontsize=12)
plt.xlabel('异常分数区间')
plt.ylabel('样本类型')
plt.yticks([0, 1], ['健康样本', '故障样本'])
plt.colorbar(label='样本数')
# 标注阈值线
threshold_idx = np.argmin(np.abs(score_bins - threshold))
plt.axvline(threshold_idx, color='blue', linestyle='--', label=f'预警阈值：{threshold:.6f}')
plt.legend()
plt.show()
plt.savefig('CAE样本异常分数热力图.png')
print("图片已保存为 CAE样本异常分数热力图.png，请在当前目录下查看。")