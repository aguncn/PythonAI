# 1. 导入工具库
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 2. 配置本地路径
LOCAL_ALIGNED_MODEL_PATH = "./dpo_aligned_model"
LOCAL_BASE_MODEL_PATH = "./distilgpt2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3. 加载本地模型（修复加载逻辑，避免设备不匹配）
dpo_model = AutoModelForCausalLM.from_pretrained(
    LOCAL_ALIGNED_MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="auto"
)

base_model = AutoModelForCausalLM.from_pretrained(
    LOCAL_BASE_MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(LOCAL_ALIGNED_MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token  # 确保pad_token存在，避免生成报错

# 4. 测试指令
test_instructions = [
    "生成一句关于春天的短句",
    "描述一下夏天的味道",
    "写一句安慰朋友的话"
]


# 5. 生成函数（修复生成参数，避免警告）
def generate_response(model, instruction):
    prompt = f"指令：{instruction}\n回答："
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # 生成配置（增加pad_token_id和eos_token_id，避免无限生成）
    outputs = model.generate(
        input_ids=input_ids,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.1  # 减少重复生成，提升回答质量
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.replace(prompt, "").strip()


# 6. 对比测试（全程本地运行，无网络）
print("=== 本地模型对比测试（无网络依赖） ===")
for instruction in test_instructions:
    base_resp = generate_response(base_model, instruction)
    dpo_resp = generate_response(dpo_model, instruction)
    print(f"\n【测试指令】：{instruction}")
    print(f"原始本地模型（未对齐）：{base_resp}")
    print(f"DPO对齐后模型（本地）：{dpo_resp}")