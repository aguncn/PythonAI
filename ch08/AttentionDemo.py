import torch
import torch.nn.functional as F


# 定义基础自注意力层
class BasicSelfAttention(torch.nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model  # 词向量维度，比如128
        # 定义Q/K/V的线性变换层（把输入向量映射到Q/K/V空间）
        self.q_linear = torch.nn.Linear(d_model, d_model)
        self.k_linear = torch.nn.Linear(d_model, d_model)
        self.v_linear = torch.nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: 输入序列，形状为 [批次大小, 序列长度, 词向量维度]
        # 步骤1：生成Q/K/V
        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)

        # 步骤2：计算注意力得分（Q*K^T / 根号d_model）
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))

        # 步骤3：softmax得到注意力权重
        attn_weights = F.softmax(scores, dim=-1)

        # 步骤4：权重乘以V，得到最终输出
        output = torch.matmul(attn_weights, V)

        return output, attn_weights


# 测试代码：模拟一个简单的文本序列（3个词，每个词用128维向量表示）
if __name__ == "__main__":
    # 随机生成输入：批次大小=1，序列长度=3，词向量维度=128
    x = torch.randn(1, 3, 128)
    # 初始化自注意力层
    attn_layer = BasicSelfAttention(d_model=128)
    # 前向传播
    output, weights = attn_layer(x)

    # 输出结果形状，验证是否符合预期
    print("输出向量形状：", output.shape)  # 应该是 [1, 3, 128]
    print("注意力权重形状：", weights.shape)  # 应该是 [1, 3, 3]（每个词对3个词的权重）
    print("第一个词对所有词的注意力权重：", weights[0][0].detach().numpy())
    # 我电脑上输出： 第一个词对所有词的注意力权重： [0.32760176 0.4143637  0.2580345 ]