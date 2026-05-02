from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
from transformers import BitsAndBytesConfig
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig
from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

# 1. 加载微小情感分析语料
dataset = load_dataset("csv", data_files="movie_sentiment_demo.csv")["train"]

# 2. 数据格式检查（确保和原语料一致）
print("数据列名：", dataset.column_names)  # 预期输出：['text', 'label']
print("数据条数：", len(dataset))  # 预期输出：100
print("正负样本分布：")
print(dataset.to_pandas()["label"].value_counts())  # 预期输出：1=50，0=50

# 简化数据格式：只保留text（短评）和label（0=负面，1=正面）
dataset = dataset.map(lambda x: {"text": x["text"], "label": x["label"]})


# 2. 加载Qwen3-0.6B的分词器（适配中文，CPU友好）
tokenizer = AutoTokenizer.from_pretrained("Qwen3-0.6B", trust_remote_code=True)
# 设置padding和截断参数，统一输入长度（CPU处理更高效）
tokenizer.pad_token = tokenizer.eos_token  # Qwen模型默认无pad_token，用eos_token替代
tokenizer.padding_side = "right"  # 右填充，避免影响模型训练时的注意力计算
tokenizer.truncation_side = "right"  # 超长文本右侧截断


# 3. 数据预处理：将文本转为模型能理解的张量格式（CPU专属优化：降低数据维度）
def preprocess_function(examples):
    # 构造输入文本格式："电影短评：{text} 情感标签："，让模型明确任务
    inputs = [f"电影短评：{t} 情感标签：" for t in examples["text"]]
    # 构造标签：将0/1转为"负面"/"正面"（更直观，模型更容易学习）
    labels = ["负面" if l == 0 else "正面" for l in examples["label"]]

    # 分词处理：统一长度为128（Qwen3-0.6B适配，CPU内存占用更低）
    model_inputs = tokenizer(
        inputs,
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
        add_special_tokens=True
    )

    # 处理标签：将标签分词后，与输入对齐，padding部分设为-100（PyTorch会忽略）
    label_tokens = tokenizer(
        labels,
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
        add_special_tokens=False
    )["input_ids"]

    # 关键：将输入中padding的位置（pad_token_id）对应的标签设为-100，避免模型学习padding
    label_tokens[label_tokens == tokenizer.pad_token_id] = -100
    model_inputs["labels"] = label_tokens

    return model_inputs


# 应用预处理函数：批量处理数据（batch_size=32，CPU处理更高效）
tokenized_dataset = dataset.map(
    preprocess_function,
    batched=True,
    batch_size=32,
    remove_columns=dataset.column_names  # 删除不需要的原始列
)

# 拆分训练集和验证集（8:2，共500条，训练集400条，验证集100条）
tokenized_dataset = tokenized_dataset.train_test_split(test_size=0.2, seed=42)
print(f"训练集大小：{len(tokenized_dataset['train'])}，验证集大小：{len(tokenized_dataset['test'])}")


# 1. QLoRA核心配置（在LoRA基础上优化，适配4-bit量化）
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,  # 启用4-bit量化（核心）,最新写法是上一行
    bnb_4bit_quant_type="nf4",  # 量化类型：nf4（适合自然语言处理）
    bnb_4bit_compute_dtype=torch.float32,  # CPU计算用float32
    bnb_4bit_use_double_quant=True,  # 双重量化：进一步降低内存占用
)

lora_config = LoraConfig(
    r=4,  # 秩=4，和LoRA一致
    lora_alpha=16,  # 缩放因子=16
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen模型注意力层
    task_type="CAUSAL_LM",
    bias="none",
    inference_mode=False,
)

# 2. 加载4-bit量化的Qwen3-0.6B模型（CPU专属：低内存占用）
model = AutoModelForCausalLM.from_pretrained(
    "Qwen3-0.6B",
    trust_remote_code=True,
    dtype=torch.float32,
    device_map="cpu",
    low_cpu_mem_usage=True,
    quantization_config=quantization_config
)

# 3. 准备模型：适配4-bit量化训练
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=False,  # CPU禁用梯度检查点
)

# 4. 应用QLoRA配置
peft_model = get_peft_model(model, lora_config)
peft_model.print_trainable_parameters()
# 预期输出：trainable params: 1,146,880 || all params: 597,196,800 || trainable%: 0.1920

# 完全复用案例1的TrainingArguments、Trainer配置，仅修改输出路径
training_args = TrainingArguments(
    output_dir="./qwen-qlora-sentiment",  # 输出路径修改
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    learning_rate=1e-4,
    num_train_epochs=4,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    fp16=False,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
    gradient_accumulation_steps=8,
)

# 2. 数据收集器：处理批次数据（因果语言模型专用）
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # 非掩码语言模型，设为False
)

# 替换 metric = evaluate.load("accuracy") 这一行
def compute_accuracy(eval_pred):
    """
    自定义准确率计算函数，功能和evaluate的accuracy完全一致
    eval_pred：模型输出的元组 (predictions, labels)
    """
    predictions, labels = eval_pred
    # 取预测概率最大的类别（适用于分类任务）
    predicted_labels = predictions.argmax(axis=1)
    # 计算准确率 = 正确预测数 / 总样本数
    accuracy = (predicted_labels == labels).astype(float).mean()
    return {"accuracy": accuracy}

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # 取logits的最大值作为预测结果（分类任务逻辑）
    predictions = torch.argmax(logits, dim=-1)
    # 过滤掉标签为-100的padding部分
    mask = labels != -100
    predictions = predictions[mask]
    labels = labels[mask]
    # 计算准确率
    return compute_accuracy(predictions=predictions.cpu().numpy(), references=labels.cpu().numpy())

# 初始化Trainer并训练
trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 启动QLoRA训练（约1.5小时，比LoRA快）
print("开始QLoRA训练（4-bit量化），预计1.5-2小时...")
trainer.train()

# 保存QLoRA权重（约400KB）
peft_model.save_pretrained("./qwen-qlora-sentiment-final")

# 仅修改LoRA权重路径，其余代码完全复用
peft_config = PeftConfig.from_pretrained("./qwen-qlora-sentiment-final")
base_model = AutoModelForCausalLM.from_pretrained(
    peft_config.base_model_name_or_path,
    trust_remote_code=True,
    dtype=torch.float32,
    device_map="cpu",
    low_cpu_mem_usage=True,
    quantization_config=quantization_config  # 推理时需启用4-bit量化
)
finetuned_model = PeftModel.from_pretrained(base_model, "./qwen-qlora-sentiment-final")


# 3. 推理函数（CPU专用：简化生成参数，提升速度）
def predict_sentiment(text):
    # 构造输入文本（和微调语料格式一致）
    input_text = f"电影短评：{text} 情感标签："
    # 分词处理
    inputs = tokenizer(
        input_text,
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    # CPU推理：禁用梯度计算，提升速度
    with torch.no_grad():
        outputs = finetuned_model.generate(
            **inputs,
            max_new_tokens=2,  # 只生成2个token（"正面"/"负面"）
            do_sample=False,  # 不采样，取最可能的结果
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    # 解码输出，提取情感标签
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    sentiment = result.split("情感标签：")[-1].strip()
    return sentiment

# 复用predict_sentiment函数，测试样例和LoRA一致，预期效果相近
test_texts = [
    "这部电影太好看了，剧情紧凑，演员演技在线，强烈推荐！",
    "烂片一部，逻辑混乱，特效五毛，浪费两个小时！",
    "中规中矩，没有惊喜也没有槽点，打发时间可以看。",
    "画面很美，但剧情有点拖沓，不过演员颜值撑起了一切。",
    "完全看不懂在讲什么，剪辑混乱，不建议去影院看。"
]

print("=== 微调后模型情感分析结果 ===")
for text in test_texts:
    sentiment = predict_sentiment(text)
    print(f"短评：{text}")
    print(f"情感标签：{sentiment}\n")