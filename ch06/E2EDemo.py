# 导入库
import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义端到端神经网络类（修正激活函数用法）
class EndToEndCNN(nn.Module):
    def __init__(self):
        super(EndToEndCNN, self).__init__()
        # 卷积层：PyTorch的Conv2d无activation参数，激活函数后续单独调用
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)  # 输入1通道（灰度图），输出32特征图
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 下采样，保留关键特征
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)  # 输入32特征图，输出64特征图
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3)
        # 全连接层：将卷积特征映射为分类结果
        self.fc1 = nn.Linear(64 * 3 * 3, 64)  # 输入维度需匹配卷积输出展平后尺寸
        self.fc2 = nn.Linear(64, 10)  # 输出10个类别（对应0-9手写数字）

    def forward(self, x):
        # 前向传播：卷积→激活→池化（激活函数F.relu单独调用）
        x = self.pool1(F.relu(self.conv1(x)))  # 先卷积，再用ReLU激活，最后池化
        x = self.pool2(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))  # 最后一层卷积后直接激活，无需池化
        x = x.view(-1, 64 * 3 * 3)  # 展平卷积特征图（batch_size, 64*3*3）
        x = F.relu(self.fc1(x))  # 全连接层激活
        x = F.softmax(self.fc2(x), dim=1)  # 输出类别概率分布
        return x

# 实例化模型（验证是否报错）
model = EndToEndCNN()
print("模型实例化成功！")