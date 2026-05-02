import os
import sys
import torch
import yaml
import tiktoken
import torch.nn.functional as F
from tokenizer_wrapper import get_tokenizer
# 只导入这1行，删除重复的路径代码
from base_utils import init_project_env
PROJECT_ROOT = init_project_env()


# ===================== 1. 修复版load_model_config（极简无递归） =====================
def load_model_config():
    config_path = os.path.join(PROJECT_ROOT, "configs", "model_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["model"]
    return config

# ===================== 3. 加载模型 + 生成函数（无修改） =====================
from gpt_model import GPT


def load_trained_model(checkpoint_path, device="cpu"):
    """加载训练好的模型（极简版）"""
    model_config = load_model_config()
    print(model_config, 'model_config')
    # 初始化模型
    model = GPT(
        vocab_size=model_config["vocab_size"],
        d_model=model_config["d_model"],
        n_head=model_config["n_head"],
        n_layers=model_config["n_layers"],
        max_seq_len=model_config["max_seq_len"],
        dropout=model_config["dropout"],
        bias=model_config["bias"]
    ).to(device)

    # 加载checkpoint
    checkpoint_path = os.path.abspath(checkpoint_path)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint不存在：{checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    model.eval()

    print(f"✅ 成功加载模型：{checkpoint_path}")
    return model, model_config


def generate_text(model, tokenizer, prompt, max_new_tokens=50, temperature=0.7, top_k=50, device="cpu"):
    """文本生成（核心逻辑，无冗余）"""
    # 重用已有分词器的encode方法
    input_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long).to(device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # 截断输入避免越界
            if input_ids.size(1) > model.max_seq_len:
                input_ids = input_ids[:, -model.max_seq_len:]

            # 前向传播获取最后一个token的logits
            logits = model(input_ids)[:, -1, :]

            # 温度缩放 + Top-K采样
            if temperature > 0:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)

            # 拼接token & 结束符判断
            input_ids = torch.cat([input_ids, next_token], dim=1)
            if next_token.item() == 100277:
                break

    # 重用已有分词器的decode方法
    return tokenizer.decode(input_ids[0].cpu().tolist())



# ===================== 4. 主函数 =====================
if __name__ == "__main__":
    # 配置（修改为你的checkpoint路径）
    CHECKPOINT_PATH = "output/checkpoints/checkpoint_step_20.pth"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载模型和分词器（此时无递归错误）
    print(f"📢 加载模型（设备：{DEVICE}）...")
    model, _ = load_trained_model(CHECKPOINT_PATH, DEVICE)
    tokenizer = get_tokenizer()

    # 测试
    print("\n===== 模型测试 =====")
    while True:
        prompt = input("\n输入测试提示（q退出）：")
        if prompt.lower() == "q":
            break
        # 生成文本（调用修复后的encode）
        result = generate_text(model, tokenizer, prompt, device=DEVICE)
        print(f"生成结果：{result}")