# 1. 导入核心工具库
import torch
import json
import os
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import DPOTrainer, DPOConfig
from accelerate import Accelerator

# 2. 关键配置：本地模型路径（请确保与你解压的文件夹路径一致）
LOCAL_MODEL_PATH = "./distilgpt2"
print(f"本地模型路径：{LOCAL_MODEL_PATH}")
# 检查核心文件完整性（避免路径错误导致的加载失败）
required_files = ["config.json", "pytorch_model.bin", "tokenizer.json"]
missing_files = [f for f in required_files if not os.path.exists(os.path.join(LOCAL_MODEL_PATH, f))]
if missing_files:
    raise FileNotFoundError(f"本地模型缺少核心文件：{missing_files}，请重新下载完整模型")
print("模型文件完整，开始加载...")

# 3. 初始化加速器（自动适配GPU/CPU，避免设备兼容报错）
accelerator = Accelerator()
device = accelerator.device
print(f"使用设备：{device}（GPU可用会自动启用）")

# 4. 从本地加载分词器和模型（修复加载逻辑，避免显存报错）
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_PATH,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
).to(device)

ref_model = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_PATH,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
).to(device)

print("本地模型和分词器加载成功！")

# 5. 处理偏好数据（生成原始数据集：包含 prompt/chosen/rejected 三列）
def load_preference_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    formatted_data = []
    for item in data:
        prompt = f"指令：{item['instruction']}\n回答："
        formatted_data.append({
            "prompt": prompt,  # 原始列1
            "chosen": item["good_response"],  # 原始列2
            "rejected": item["bad_response"]  # 原始列3
        })
    return Dataset.from_list(formatted_data)  # 此时数据集列：["prompt", "chosen", "rejected"]

# 加载原始数据
dataset = load_preference_data("dpo_preference_data.json")
print(f"原始数据集列名：{dataset.column_names}")  # 输出验证：['prompt', 'chosen', 'rejected']

# 6. 数据预处理（生成编码后的张量列，保留原始列）
def preprocess_function(examples):
    chosen_full_texts = [f"{p}{c}" for p, c in zip(examples["prompt"], examples["chosen"])]
    rejected_full_texts = [f"{p}{r}" for p, r in zip(examples["prompt"], examples["rejected"])]

    chosen_encodings = tokenizer(
        chosen_full_texts,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    rejected_encodings = tokenizer(
        rejected_full_texts,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    # 返回：原始列 + 编码后的张量列（共 3+4=7 列）
    return {
        "prompt": examples["prompt"],
        "chosen": examples["chosen"],
        "rejected": examples["rejected"],
        "chosen_input_ids": chosen_encodings["input_ids"],
        "chosen_attention_mask": chosen_encodings["attention_mask"],
        "rejected_input_ids": rejected_encodings["input_ids"],
        "rejected_attention_mask": rejected_encodings["attention_mask"],
    }

# 应用预处理：仅移除原始文本列，保留张量列
tokenized_dataset = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=["prompt", "chosen", "rejected"]  # 只移除3个原始列，与报错信息中的列名对应
)

print(f"处理后数据集列名：{tokenized_dataset.column_names}")  # 验证：仅保留4个张量列

# 7. 配置DPO训练参数（trl==0.2.4 仅支持 DPOConfig，不支持 DPOTrainingArguments）

training_args = DPOConfig(
    output_dir="dpo_aligned_model",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    learning_rate=5e-5,
    num_train_epochs=3,
    logging_steps=1,
    save_strategy="epoch",
    save_total_limit=1,
    gradient_accumulation_steps=1,
    fp16=False,
    bf16=False,
    remove_unused_columns=False,
    report_to="none",
    beta=0.1,  # trl==0.2.4 中 beta 需写在 DPOConfig 内
    max_prompt_length=64,
    max_length=128,
)

# 8. 创建DPO训练器（trl==0.2.4 无 tokenizer 参数，仅保留核心必要参数）
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    args=training_args,  # trl==0.2.4 用 config 参数，而非 args
    train_dataset=tokenized_dataset,
    peft_config=None,
)

# 9. 开始DPO训练（普通电脑10-15分钟完成）
print("开始DPO训练...")
train_results = dpo_trainer.train()
print(f"DPO训练完成！训练损失：{train_results.training_loss:.4f}")

# 10. 保存对齐后的模型（本地保存，无需上传）
dpo_trainer.save_model("dpo_aligned_model")
tokenizer.save_pretrained("dpo_aligned_model")
print("对齐后的模型已保存至本地：dpo_aligned_model 文件夹")