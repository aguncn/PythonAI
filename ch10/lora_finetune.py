import torch
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# 加载微小情感分析语料
dataset = load_dataset("csv", data_files="movie_sentiment_demo.csv")["train"]

# 数据格式检查（确保和原语料一致）
print("数据列名：", dataset.column_names)  # 预期输出：['text', 'label']
print("数据条数：", len(dataset))  # 预期输出：20
print("正负样本分布：")
print(dataset.to_pandas()["label"].value_counts())  # 预期输出：1=10，0=10

# 简化数据格式：只保留text（短评）和label（0=负面，1=正面）
dataset = dataset.map(lambda x: {"text": x["text"], "label": x["label"]})


# 加载Qwen3-0.6B的分词器（适配中文，CPU友好）
tokenizer = AutoTokenizer.from_pretrained("Qwen3-0.6B", trust_remote_code=True)
# 设置padding和截断参数，统一输入长度（CPU处理更高效）
tokenizer.pad_token = tokenizer.eos_token  # Qwen模型默认无pad_token，用eos_token替代
tokenizer.padding_side = "right"  # 右填充，避免影响模型训练时的注意力计算
tokenizer.truncation_side = "right"  # 超长文本右侧截断


# 数据预处理：将文本转为模型能理解的张量格式（CPU专属优化：降低数据维度）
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

# 拆分训练集和验证集（8:2，共20条，训练集16条，验证集4条）
tokenized_dataset = tokenized_dataset.train_test_split(test_size=0.2, seed=42)
print(f"训练集大小：{len(tokenized_dataset['train'])}，验证集大小：{len(tokenized_dataset['test'])}")


from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 1. LoRA核心配置（CPU专属：降低秩和参数数量，提升训练速度）
lora_config = LoraConfig(
    r=4,  # 秩，比GPU版本更小（GPU用8，CPU用4），减少参数计算量
    lora_alpha=16,  # 缩放因子，通常是r的4倍（4×4=16）
    lora_dropout=0.1,  # Dropout率，防止过拟合（小数据量必开）
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen模型的注意力层模块名（不同模型不同，需准确）
    task_type="CAUSAL_LM",  # 任务类型：因果语言模型（生成式任务）
    bias="none",  # 不训练偏置项，减少CPU运算量
    inference_mode=False,  # 训练模式（False=训练，True=推理）
)

# 2. 加载Qwen3-0.6B模型（CPU专属配置：禁用GPU，优化内存）
model = AutoModelForCausalLM.from_pretrained(
    "Qwen3-0.6B",
    trust_remote_code=True,
    torch_dtype=torch.float32,  # CPU用float32（float16需GPU支持）
    device_map="cpu",  # 强制使用CPU
    low_cpu_mem_usage=True,  # 启用低CPU内存占用模式
)

# 3. 准备模型：适配LoRA训练（CPU专属：禁用梯度检查点，提升速度）
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=False,  # CPU禁用梯度检查点（否则训练极慢）
)

# 4. 应用LoRA配置：将LoRA模块注入模型，仅训练LoRA参数
peft_model = get_peft_model(model, lora_config)

# 查看可训练参数：仅0.08%！CPU无压力
peft_model.print_trainable_parameters()
# 预期输出：trainable params: 1,146,880 || all params: 597,196,800 || trainable%: 0.1920


from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling

# 1. 训练参数（CPU专属：慢工出细活，避免内存溢出）
training_args = TrainingArguments(
    output_dir="./qwen-lora-sentiment",  # 模型保存路径
    per_device_train_batch_size=1,  # CPU批次大小=1（避免内存溢出）
    per_device_eval_batch_size=1,  # 验证集批次大小=1
    learning_rate=1e-4,  # 学习率（CPU训练用1e-4，比GPU略低）
    num_train_epochs=4,  # 训练轮数=4（小数据量需多轮训练）
    logging_steps=10,  # 每10步打印一次日志，方便监控
    eval_strategy="steps",  # 每N步评估一次（CPU训练慢，不用每轮评估）
    eval_steps=50,  # 每50步评估一次
    save_strategy="steps",  # 每N步保存一次模型
    save_steps=50,  # 每50步保存一次
    fp16=False,  # CPU不支持混合精度，设为False
    load_best_model_at_end=True,  # 训练结束后加载最优模型
    metric_for_best_model="accuracy",  # 以准确率为最优指标
    report_to="none",  # 禁用wandb日志（新手无需）
    gradient_accumulation_steps=8,  # 梯度累积=8（模拟批次大小=8，提升效果）
)

# 2. 数据收集器：处理批次数据（因果语言模型专用）
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # 非掩码语言模型，设为False
)

# 3. 定义评估指标（准确率：适合分类任务）
import evaluate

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

# 4. 初始化Trainer，启动训练
trainer = Trainer(
    model=peft_model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 启动CPU训练（约10分钟，耐心等待）
print("开始CPU训练，预计10分钟...")
trainer.train()

# 保存LoRA权重（仅5M之内，非常小巧）
peft_model.save_pretrained("./qwen-lora-sentiment-final")
print("LoRA微调完成，权重保存至：./qwen-lora-sentiment-final")

from peft import PeftModel, PeftConfig

# 1. 加载LoRA配置和基础模型
peft_config = PeftConfig.from_pretrained("./qwen-lora-sentiment-final")
base_model = AutoModelForCausalLM.from_pretrained(
    peft_config.base_model_name_or_path,
    trust_remote_code=True,
    torch_dtype=torch.float32,
    device_map="cpu",
    low_cpu_mem_usage=True,
)

# 2. 加载LoRA权重，合并到基础模型
finetuned_model = PeftModel.from_pretrained(base_model, "./qwen-lora-sentiment-final")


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
            temperature=0.0,  # 温度=0，确定性输出
            top_p=1.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    # 解码输出，提取情感标签
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    sentiment = result.split("情感标签：")[-1].strip()
    return sentiment


# 4. 测试5个样例（覆盖正面、负面、中性偏正面/负面）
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