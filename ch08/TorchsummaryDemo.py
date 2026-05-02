from torchsummary import summary
import torch
import torch.nn as nn

# 复用前面的SimpleLLM模型
class SimpleLLM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.linear = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = x.long()
        embed = self.embedding(x)
        output = self.linear(embed)
        return output

# 实例化模型并查看结构（需指定输入形状）
model = SimpleLLM(vocab_size=1000).to("cuda" if torch.cuda.is_available() else "cpu")
summary(model, input_size=(5,))  # input_size=(序列长度,)