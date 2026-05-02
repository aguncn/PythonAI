import torch
from torch.utils.data import Dataset, DataLoader
import sentencepiece as spm

# 1. 自定义数据集类（必须继承Dataset）
class LLDataset(Dataset):
    def __init__(self, texts, sp):
        self.texts = texts
        self.sp = sp  # 分词器

    def __len__(self):
        # 返回数据集总长度（必须）
        return len(self.texts)

    def __getitem__(self, idx):
        # 按索引读取单条数据（必须）
        text = self.texts[idx]
        # 分词并转为张量
        ids = torch.tensor(self.sp.encode(text), dtype=torch.long)
        return ids

# 2. 实例化数据集和DataLoader
texts = ["春眠不觉晓", "处处闻啼鸟", "夜来风雨声", "花落知多少"]
sp = spm.SentencePieceProcessor()
sp.load("llm_sp.model")

dataset = LLDataset(texts, sp)
# DataLoader：批量加载，打乱数据，多线程读取
dataloader = DataLoader(
    dataset,
    batch_size=2,  # 每次加载2条数据
    shuffle=True,  # 打乱数据（避免模型学顺序）
    num_workers=0  # 多线程数（Windows建议设0，避免报错）
)

# 遍历DataLoader
for batch in dataloader:
    print("批量数据：", batch)
    print("批量数据shape：", batch.shape)