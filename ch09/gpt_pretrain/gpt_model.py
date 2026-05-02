import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from typing import Optional

# 只导入这1行，删除重复的路径代码
from base_utils import init_project_env
PROJECT_ROOT = init_project_env()


# ===================== 模型核心逻辑 =====================
class MultiHeadAttention(nn.Module):
    """多头自注意力层（Decoder专用）"""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        x = x.view(batch_size, -1, self.n_head, self.d_k)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = x.size(0)
        q = self.split_heads(self.w_q(x), batch_size)
        k = self.split_heads(self.w_k(x), batch_size)
        v = self.split_heads(self.w_v(x), batch_size)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        output = self.w_o(attn_output)
        return output


class FeedForward(nn.Module):
    """前馈网络"""

    def __init__(self, d_model: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model, bias=bias)
        self.fc2 = nn.Linear(4 * d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.gelu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class DecoderBlock(nn.Module):
    """Transformer Decoder块"""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.1, bias: bool = True):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_head, dropout, bias)
        self.ffn = FeedForward(d_model, dropout, bias)
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x), mask))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class GPT(nn.Module):
    """GPT模型（适配预训练）"""

    def __init__(
            self,
            vocab_size: int,
            d_model: int = 256,
            n_head: int = 8,
            n_layers: int = 4,
            max_seq_len: int = 256,
            dropout: float = 0.1,
            bias: bool = True
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(d_model, n_head, dropout, bias) for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head = nn.Linear(d_model, vocab_size, bias=bias)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def generate_square_subsequent_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = input_ids.size()
        pos_ids = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
        pos_ids = pos_ids.unsqueeze(0).repeat(batch_size, 1)

        token_emb = self.token_emb(input_ids)
        pos_emb = self.pos_emb(pos_ids)
        x = token_emb + pos_emb

        mask = self.generate_square_subsequent_mask(seq_len, input_ids.device)
        for block in self.decoder_blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits


# 加载配置并初始化模型（自动找configs/model_config.yaml）
def get_model():
    config_path = os.path.join(PROJECT_ROOT, "configs", "model_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["model"]
    model = GPT(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_head=config["n_head"],
        n_layers=config["n_layers"],
        max_seq_len=config["max_seq_len"],
        dropout=config["dropout"],
        bias=config["bias"]
    )
    return model


# 测试（单独运行也能正常执行）
if __name__ == "__main__":
    model = get_model()
    test_ids = torch.randint(0, 100277, (2, 256))
    logits = model(test_ids)
    print(f"模型输出形状：{logits.shape}")  # [2, 256, 100277]