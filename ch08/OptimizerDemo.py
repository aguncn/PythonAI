import torch
import torch.nn as nn
import torch.optim as optim

import torch
import torch.nn as nn

# 自定义模型：继承nn.Module（必须）
class SimpleLLM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128):
        super().__init__()  # 继承父类初始化（必须）
        # 1. 初始化网络层（__init__方法核心：定义可训练参数）
        self.embedding = nn.Embedding(vocab_size, embed_dim)  # 词嵌入层（大模型核心）
        self.linear = nn.Linear(embed_dim, vocab_size)  # 线性层（预测头）

    def forward(self, x):
        # 2. 定义前向传播（forward方法核心：输入→运算→输出）
        embed = self.embedding(x)  # 输入Token→嵌入向量
        output = self.linear(embed)  # 嵌入向量→预测Token概率
        return output

# 复用SimpleLLM模型
model = SimpleLLM(vocab_size=1000)
# 定义优化器（大模型核心参数）
optimizer = optim.AdamW(
    model.parameters(),  # 待更新的参数
    lr=1e-4,             # 学习率：大模型常用1e-4~1e-5，像赛车的“油门大小”
    weight_decay=0.01    # 权重衰减：防止参数过大，像赛车的“刹车”
)

# 模拟一次训练步骤
output = model(torch.randint(0, 1000, (2, 5)))
labels = torch.randint(0, 1000, (2, 5))
loss = nn.CrossEntropyLoss()(output.reshape(-1, 1000), labels.reshape(-1))

# 优化器核心步骤：清空梯度→反向传播→更新参数
optimizer.zero_grad()  # 清空上一轮的梯度（必须，否则梯度累加）
loss.backward()        # 反向传播：计算参数的梯度（损失对参数的导数）
optimizer.step()       # 更新参数：按梯度调整参数，减少损失

print("优化后损失值：", loss.item())