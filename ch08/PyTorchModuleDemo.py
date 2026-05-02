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

# 实例化模型并测试
vocab_size = 1000  # 模拟词汇表大小
model = SimpleLLM(vocab_size)
# 模拟输入：批次大小=2，序列长度=5的Token索引
input_ids = torch.randint(0, vocab_size, (2, 5))
output = model(input_ids)
print("模型输出shape：", output.shape)  # 输出torch.Size([2, 5, 1000])

# 1. 获取可训练参数
print("模型可训练参数：")
for name, param in model.named_parameters():
    print(f"参数名：{name}，形状：{param.shape}，是否可训练：{param.requires_grad}")

# 2. 保存参数（预训练核心）
torch.save(model.state_dict(), "simple_llm_params.pth")
print("\n参数已保存为simple_llm_params.pth")

# 3. 加载参数（微调核心）
new_model = SimpleLLM(vocab_size=1000)
new_model.load_state_dict(torch.load("simple_llm_params.pth"))
print("参数已加载到新模型")

# 4. 切换训练/评估模式
model.train()  # 训练模式：启用Dropout、BatchNorm等层的训练逻辑
model.eval()   # 评估模式：固定Dropout、BatchNorm，避免影响推理结果