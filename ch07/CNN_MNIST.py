# 导入需要的库
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
import numpy as np
from matplotlib.font_manager import FontProperties
# 设置字体路径
plt.rcParams['font.sans-serif'] = ['SimHei']  # 例如使用SimHei字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 1. 设置超参数（新手先别改，跑通再说）
batch_size = 64  # 小批量大小，平衡速度和内存
learning_rate = 0.001  # 学习率
epochs = 10  # 训练轮数
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先用GPU

# 2. 数据预处理：定义transform
transform = transforms.Compose([
    transforms.ToTensor(),  # 把PIL图像转成Tensor，像素值0-255→0-1（自动归一化）
    transforms.Normalize((0.1307,), (0.3081,))  # 标准化：MNIST的均值和标准差（经验值）
])

# 3. 加载MNIST数据集
train_dataset = datasets.MNIST(
    root='./data',  # 数据保存路径
    train=True,     # 训练集
    download=True,  # 自动下载（第一次运行会下载，后续不用）
    transform=transform  # 应用预处理
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,    # 测试集
    download=True,
    transform=transform
)

# 4. 创建DataLoader（批量加载数据，自动打乱）
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True  # 训练集打乱，避免顺序影响
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False  # 测试集不用打乱
)

# 5. 可视化几个样本（看看数据长什么样）
def show_samples(dataset, num_samples=5):
    fig, axes = plt.subplots(1, num_samples, figsize=(10, 2))
    for i in range(num_samples):
        img, label = dataset[i]
        axes[i].imshow(img.squeeze().numpy(), cmap='gray')  # squeeze去掉通道维度（1）
        axes[i].set_title(f"Label: {label}")
        axes[i].axis('off')
    plt.show()
    plt.savefig('train_dataset.png')
    print("图片已保存为 train_dataset.png，请在当前目录下查看。")

# 运行可视化函数
show_samples(train_dataset)

# 1. 定义CNN模型
class MNIST_CNN(nn.Module):
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        # 卷积层1：1→16，3×3，padding=1
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),  # BN层
            nn.ReLU(),  # 激活函数
            nn.MaxPool2d(kernel_size=2, stride=2)  # 池化：28×28→14×14
        )
        # 卷积层2：16→32，3×3，padding=1
        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 14×14→7×7
        )
        # 全连接层
        self.fc = nn.Sequential(
            nn.Flatten(),  # 展平：7×7×32=1568
            nn.Linear(1568, 512),
            nn.Dropout(0.5),  # Dropout防过拟合
            nn.ReLU(),
            nn.Linear(512, 10)  # 输出10类
        )

    # 前向传播
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.fc(x)
        return x

# 2. 初始化模型、损失函数、优化器
model = MNIST_CNN().to(device)  # 把模型放到GPU/CPU
criterion = nn.CrossEntropyLoss()  # 交叉熵损失（自动处理独热编码）
optimizer = optim.Adam(model.parameters(), lr=learning_rate)  # Adam优化器

# 打印模型结构（看看对不对）
print(model)

# 1. 定义训练函数（含早停）
def train_model(model, train_loader, test_loader, criterion, optimizer, epochs, patience=3):
    # 记录训练过程
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    best_test_loss = float('inf')
    early_stop_count = 0

    for epoch in range(epochs):
        # 训练阶段
        model.train()  # 切换到训练模式（Dropout生效）
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)  # 数据放到GPU/CPU

            # 前向传播
            output = model(data)
            loss = criterion(output, target)

            # 反向传播+优化
            optimizer.zero_grad()  # 清空梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数

            # 统计损失和准确率
            train_loss += loss.item() * data.size(0)
            _, predicted = torch.max(output.data, 1)  # 取概率最大的类别
            train_total += target.size(0)
            train_correct += (predicted == target).sum().item()

            # 打印进度
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')

        # 计算训练集平均损失和准确率
        train_loss_avg = train_loss / len(train_loader.dataset)
        train_acc = train_correct / train_total
        train_losses.append(train_loss_avg)
        train_accs.append(train_acc)

        # 测试阶段
        model.eval()  # 切换到测试模式（Dropout失效）
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():  # 禁用梯度计算，加速测试
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += criterion(output, target).item() * data.size(0)
                _, predicted = torch.max(output.data, 1)
                test_total += target.size(0)
                test_correct += (predicted == target).sum().item()
                # 收集预测和标签，计算F1分数
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

        # 计算测试集平均损失、准确率、F1分数
        test_loss_avg = test_loss / len(test_loader.dataset)
        test_acc = test_correct / test_total
        test_f1 = f1_score(all_targets, all_preds, average='macro')  # 宏平均F1
        test_losses.append(test_loss_avg)
        test_accs.append(test_acc)

        # 打印本轮结果
        print(f'Epoch {epoch+1} Summary:')
        print(f'Train Loss: {train_loss_avg:.4f}, Train Acc: {train_acc:.4f}')
        print(f'Test Loss: {test_loss_avg:.4f}, Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}')

        # 早停逻辑
        if test_loss_avg < best_test_loss:
            best_test_loss = test_loss_avg
            early_stop_count = 0
            # 保存最好的模型
            torch.save(model.state_dict(), 'best_mnist_cnn.pth')
        else:
            early_stop_count += 1
            if early_stop_count >= patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    # 加载最好的模型
    model.load_state_dict(torch.load('best_mnist_cnn.pth'))
    return model, train_losses, train_accs, test_losses, test_accs, all_preds, all_targets

# 2. 开始训练
model, train_losses, train_accs, test_losses, test_accs, all_preds, all_targets = train_model(
    model, train_loader, test_loader, criterion, optimizer, epochs
)

# 3. 可视化损失和准确率曲线
def plot_metrics(train_losses, train_accs, test_losses, test_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 损失曲线
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(test_losses, label='Test Loss')
    ax1.set_title('Loss Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # 准确率曲线
    ax2.plot(train_accs, label='Train Acc')
    ax2.plot(test_accs, label='Test Acc')
    ax2.set_title('Accuracy Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()
    plt.savefig('cnn_mnist_loss_acc.png')
    print("图片已保存为 cnn_mnist_loss_acc.png，请在当前目录下查看。")

# 运行可视化
plot_metrics(train_losses, train_accs, test_losses, test_accs)


# 4. 错误分析：可视化误判样本
def show_misclassified(model, test_loader, num_samples=5):
    model.eval()
    misclassified = []
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)

            # 核心改进：直接用torch筛选误判样本，全程不转numpy迭代
            # 1. 获取误判的布尔掩码（True=误判）
            wrong_mask = (predicted != target)
            # 2. 筛选出所有误判的样本、真实标签、预测标签
            wrong_data = data[wrong_mask]
            wrong_targets = target[wrong_mask]
            wrong_preds = predicted[wrong_mask]

            # 3. 遍历误判样本（直接遍历tensor，无需索引）
            for img, true_lab, pred_lab in zip(wrong_data, wrong_targets, wrong_preds):
                if len(misclassified) >= num_samples:
                    break
                # 转换为numpy格式用于可视化
                misclassified.append({
                    'img': img.cpu().squeeze().numpy(),
                    'true_label': true_lab.cpu().item(),
                    'pred_label': pred_lab.cpu().item()
                })
            # 收集够样本就停止遍历batch
            if len(misclassified) >= num_samples:
                break

    # 可视化逻辑（兼容无误判/少量误判场景）
    if not misclassified:
        print("✅ 未发现任何误判样本！")
        return

    # 处理可视化子图的兼容问题
    num_show = min(num_samples, len(misclassified))
    fig, axes = plt.subplots(1, num_show, figsize=(10, 2))
    # 当只有1个样本时，axes是单个对象而非数组，统一转为列表
    if num_show == 1:
        axes = [axes]

    # 绘制误判样本
    for i, sample in enumerate(misclassified[:num_show]):
        axes[i].imshow(sample['img'], cmap='gray')
        axes[i].set_title(f"真实：{sample['true_label']}\n预测：{sample['pred_label']}", fontsize=8)
        axes[i].axis('off')
    plt.tight_layout()
    plt.show()
    plt.savefig('misclassified.png')
    print("图片已保存为 misclassified.png，请在当前目录下查看。")

# 运行错误分析
show_misclassified(model, test_loader)