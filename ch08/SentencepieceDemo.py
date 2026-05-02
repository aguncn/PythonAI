import sentencepiece as spm

# 1. 训练分词器（模拟大模型词汇表构建）
# 准备训练文本（模拟语料库）
with open("train.txt", "w", encoding="utf-8") as f:
    f.write("随着自然语言处理(NLP)技术的不断发展，构建一个高效、易于使用的现代 NLP 开发环境变得越来越重要。为了实现这一目标，我们可以利用 transformers 库，这是一个由 Hugging Face 开发的非常流行的 NLP 库，它包含了许多预训练的模型和实用工具，可以帮助我们轻松地构建 NLP 应用程序。本文将介绍如何围绕 transformers 构建一个现代 NLP 开发环境。\n")
    f.write("现在我们可以开始使用 Jupyter Notebook 构建现代 NLP 开发环境。首先，打开命令行或终端，然后运行以下命令以启动 Jupyter Notebook：\n")

# 训练分词器（vocab_size=400：词汇表大小）
spm.SentencePieceTrainer.train(
    input="train.txt",
    model_prefix="llm_sp",  # 输出模型前缀
    vocab_size=400,
    model_type="bpe"  # 大模型常用BPE算法
)

# 2. 加载分词器并分词
sp = spm.SentencePieceProcessor()
sp.load("llm_sp.model")

# 分词（编码）
text = "语言"
tokens = sp.encode(text, out_type=str)
ids = sp.encode(text, out_type=int)
print("分词结果：", tokens) #分词结果： ['▁', '语言']
print("Token索引：", ids) # Token索引： [271, 241]

# 解码（还原文本）
decoded_text = sp.decode(ids)
print("解码结果：", decoded_text) # 解码结果： 语言