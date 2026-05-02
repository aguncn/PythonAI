import torch
import torch.nn.functional as F


# 模拟一个简单的语言模型（仅用于演示自回归逻辑）
class SimpleLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.vocab_size = vocab_size  # 词汇表大小（比如1000个常用字）
        self.d_model = d_model  # 词向量维度
        self.embedding = torch.nn.Embedding(vocab_size, d_model)  # 词嵌入层
        self.fc = torch.nn.Linear(d_model, vocab_size)  # 输出层（映射到词汇表）

    def forward(self, x):
        # x: 输入序列的token索引，形状 [批次大小, 序列长度]
        embed = self.embedding(x)  # 转为词向量：[1, seq_len, d_model]
        logits = self.fc(embed)  # 输出每个token的概率对数：[1, seq_len, vocab_size]
        return logits


# 自回归生成函数
def autoregressive_generate(model, start_token, max_len, device):
    model.eval()  # 切换到评估模式
    generated = [start_token]  # 初始化生成序列（从起始token开始）

    with torch.no_grad():  # 禁用梯度计算（加速）
        for _ in range(max_len - 1):
            # 步骤1：把已生成的序列转为tensor，形状 [1, seq_len]
            input_seq = torch.tensor([generated], dtype=torch.long).to(device)
            # 步骤2：模型预测下一个token的概率
            logits = model(input_seq)
            # 取最后一个token的预测结果（因为只需要基于已有序列预测下一个）
            next_token_logits = logits[0, -1, :]
            # 步骤3：softmax转为概率，选概率最大的token（贪心解码）
            next_token = torch.argmax(F.softmax(next_token_logits, dim=-1)).item()
            # 步骤4：把新token加入生成序列
            generated.append(next_token)
            # 终止条件：如果生成结束符（这里假设0是结束符）
            if next_token == 0:
                break
    return generated


# 测试自回归生成
if __name__ == "__main__":
    # 设备选择：有GPU用GPU，没有用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 超参数：词汇表大小1000，词向量维度128，生成最大长度10
    vocab_size = 1000
    d_model = 128
    max_len = 10
    start_token = 1  # 假设1是“开”字的索引

    # 初始化模型并移到设备上
    model = SimpleLanguageModel(vocab_size, d_model).to(device)
    # 生成序列
    generated_seq = autoregressive_generate(model, start_token, max_len, device)

    # 输出结果
    print("生成的token序列：", generated_seq)
    # 模拟映射为文字（实际需用词汇表，这里仅演示）
    print("模拟生成的文字（token→字）：", [f"字{i}" for i in generated_seq])