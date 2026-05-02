from torchviz import make_dot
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

# 复用SimpleLLM模型
model = SimpleLLM(vocab_size=1000)
input_ids = torch.randint(0, 1000, (2, 5))
output = model(input_ids)

# 生成计算图（保存为PDF）
dot = make_dot(output, params=dict(model.named_parameters()))
dot.render("llm_compute_graph", format="pdf")  # 保存为llm_compute_graph.pdf
print("计算图已保存为PDF文件")