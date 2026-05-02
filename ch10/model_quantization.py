import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. 配置路径
LOCAL_MODEL_PATH = "./distilgpt2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")

# 2. 加载原始模型（float32精度）
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token  # 补充pad_token
raw_model = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="cpu"
)

# 3. 动态量化配置（仅量化线性层，保留其他层精度）
quantized_model = torch.quantization.quantize_dynamic(
    raw_model,  # 待量化的原始模型
    {torch.nn.Linear},  # 仅对线性层量化（大模型核心计算层）
    dtype=torch.qint8,  # 目标精度：8位整数
    inplace=False  # 不覆盖原始模型
)

# 4. 测试量化后模型体积（int8：每个参数1字节，压缩比4倍）
quantized_model_size = sum(
    p.numel() * (1 if p.dtype == torch.qint8 else 4)  # int8占1字节，其他层仍为4字节
    for p in quantized_model.parameters()
) / (1024 * 1024)
print(f"\n量化后模型体积（int8动态量化）：{quantized_model_size:.2f} MB")
