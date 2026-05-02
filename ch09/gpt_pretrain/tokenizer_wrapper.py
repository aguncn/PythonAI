# tokenizer_wrapper.py
import os
import tiktoken
import yaml
from typing import List, Optional

# 只导入这1行，删除重复的路径代码
from base_utils import init_project_env
PROJECT_ROOT = init_project_env()



# ===================== 分词器核心逻辑（无修改） =====================
class CL100KTokenizer:
    def __init__(self, tokenizer_name: str = "cl100k_base"):
        self.tokenizer = tiktoken.get_encoding(tokenizer_name)
        self.vocab_size = self.tokenizer.n_vocab
        self.eot_token = self.tokenizer.eot_token
        self.max_seq_len = None

    def set_max_seq_len(self, max_seq_len: int):
        self.max_seq_len = max_seq_len

    def encode(self, text: str, truncation: bool = True, add_eot: bool = True) -> List[int]:
        token_ids = self.tokenizer.encode(text)
        if truncation and self.max_seq_len is not None:
            max_len = self.max_seq_len - (1 if add_eot else 0)
            token_ids = token_ids[:max_len]
        if add_eot:
            token_ids.append(self.eot_token)
        return token_ids

    def decode(self, token_ids: List[int]) -> str:
        text = self.tokenizer.decode(token_ids)
        text = text.replace("Ġ", " ").strip()
        text = " ".join(text.split())
        return text

def get_tokenizer():
    config_path = os.path.join(PROJECT_ROOT, "configs", "data_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["data"]
    tokenizer = CL100KTokenizer(config["tokenizer_name"])
    tokenizer.set_max_seq_len(config["max_seq_len"])
    return tokenizer

if __name__ == "__main__":
    tokenizer = get_tokenizer()
    test_cn = "花花喜欢在院子里晒太阳"
    test_en = "Huahua is a cute orange cat"
    print(f"中文编码：{tokenizer.encode(test_cn)}")
    print(f"中文解码：{tokenizer.decode(tokenizer.encode(test_cn))}")