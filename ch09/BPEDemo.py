from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
from tokenizers.normalizers import NFKC, Sequence
from tokenizers.decoders import ByteLevel

# 1. 初始化ByteLevelBPE分词器
tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))

# 设置归一化器（确保字符编码一致）
tokenizer.normalizer = Sequence([NFKC()])  # 统一字符格式，避免中文乱码

# 配置ByteLevel预分词器（关闭prefix_space，减少Ġ字符）
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=False  # 核心：关闭单词前加前缀空间，减少Ġ字符
)

# 设置ByteLevel解码器（正确解码UTF-8字节，解决中文乱码）
tokenizer.decoder = ByteLevel()

# 2. 配置训练器
trainer = trainers.BpeTrainer(
    vocab_size=10000,
    special_tokens=["<|unk|>", "<|pad|>", "<|endoftext|>"],
    show_progress=True,
    # 禁用ByteLevel的大小写折叠，避免额外编码
    lowercase=False
)

# 3. 训练分词器（中英混合语料）
chinese_corpus = [
    "花花喜欢在院子里晒太阳", "冬天的阳光很温暖", "花花最喜欢吃小鱼干"
]
english_corpus = [
    "Huahua is a cute orange cat", "Her favorite food is dried fish"
]
corpus = chinese_corpus + english_corpus
tokenizer.train_from_iterator(corpus, trainer)

# 4. 自定义解码函数（清理Ġ字符+确保中文正常）
def decode_fix(tokenizer, token_ids):
    # 第一步：用ByteLevel解码器还原文本（解决中文乱码）
    text = tokenizer.decode(token_ids)
    # 第二步：替换Ġ字符（英文词边界标记）为空格，再清理多余空格
    text = text.replace("Ġ", " ").strip()
    # 第三步：清理连续空格（可选）
    text = " ".join(text.split())
    return text

# 5. 测试修正效果
# 编码中文
chinese_text = "花花喜欢在院子里晒太阳"
chinese_ids = tokenizer.encode(chinese_text).ids
chinese_fixed = decode_fix(tokenizer, chinese_ids)
print("中文修正后：", chinese_fixed)  # 输出：花花喜欢在院子里晒太阳（无乱码）

# 编码英文
english_text = "Huahua is a cute orange cat"
english_ids = tokenizer.encode(english_text).ids
english_fixed = decode_fix(tokenizer, english_ids)
print("英文修正后：", english_fixed)  # 输出：Huahua is a cute orange cat（无Ġ字符）