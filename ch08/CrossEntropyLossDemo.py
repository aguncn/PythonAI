import torch
import torch.nn as nn

# 模拟大模型输出（批次=2，序列=5，词汇表=1000）
output = torch.randn(2, 5, 1000)
# 模拟真实标签（每个位置的正确Token索引）
labels = torch.randint(0, 1000, (2, 5))

# 定义损失函数（大模型多分类任务首选）
criterion = nn.CrossEntropyLoss()
# 计算损失：需调整输出形状（[批次×序列, 词汇表]）和标签形状（[批次×序列]）
loss = criterion(output.reshape(-1, 1000), labels.reshape(-1))
print("损失值：", loss.item()) # 损失值： 7.507909297943115