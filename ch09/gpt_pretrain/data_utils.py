import os
import sys
import json
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
# 只导入这1行，删除重复的路径代码
from base_utils import init_project_env
PROJECT_ROOT = init_project_env()


# 导入自定义分词器（代码内已处理路径，无需依赖系统）
from tokenizer_wrapper import get_tokenizer


# ===================== 数据加载核心逻辑 =====================
class GPTDataset(Dataset):
    """GPT预训练数据集（适配jsonl语料）"""

    def __init__(self, data_path: str, tokenizer, max_seq_len: int):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.data = self._load_jsonl(data_path)

    def _load_jsonl(self, path: str) -> list:
        """加载jsonl文件"""
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    text = item.get("text", "")
                    if text:
                        data.append(text)
                except json.JSONDecodeError:
                    continue
        print(f"加载语料完成，共{len(data)}条有效文本")
        return data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> torch.Tensor:
        text = self.data[idx]
        token_ids = self.tokenizer.encode(text, truncation=True, add_eot=True)
        # 填充到max_seq_len
        token_ids = token_ids + [0] * (self.max_seq_len - len(token_ids))
        return torch.tensor(token_ids, dtype=torch.long)


# 加载数据加载器（自动找配置+语料路径）
def get_data_loader():
    # 加载数据配置
    data_config_path = os.path.join(PROJECT_ROOT, "configs", "data_config.yaml")
    with open(data_config_path, "r", encoding="utf-8") as f:
        data_config = yaml.safe_load(f)["data"]
    # 加载训练配置（获取batch_size）
    train_config_path = os.path.join(PROJECT_ROOT, "configs", "train_config.yaml")
    with open(train_config_path, "r", encoding="utf-8") as f:
        train_config = yaml.safe_load(f)["train"]

    device = train_config.get("device", "cpu")
    pin_memory = True if device.startswith("cuda") and torch.cuda.is_available() else False
    # 语料绝对路径
    data_abs_path = os.path.join(PROJECT_ROOT, data_config["raw_data_path"])
    # 初始化分词器
    tokenizer = get_tokenizer()
    # 初始化数据集
    dataset = GPTDataset(
        data_path=data_abs_path,
        tokenizer=tokenizer,
        max_seq_len=data_config["max_seq_len"]
    )
    # 初始化DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=train_config["batch_size"],
        shuffle=data_config["shuffle"],
        num_workers=data_config["num_workers"],
        pin_memory=pin_memory
    )
    return dataloader


# 测试（单独运行也能正常执行）
if __name__ == "__main__":
    dataloader = get_data_loader()
    for batch in dataloader:
        print(f"批次形状：{batch.shape}")
        break