import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments

# 一、加载数据
# 1. 加载标注数据
labels_df = pd.read_csv("local_template_labels.csv")
texts = labels_df["模板文本"].tolist()
labels = labels_df["标签编码"].tolist()

# 2. 划分训练集/验证集（8:2，小规模数据适配）
train_texts, val_texts, train_labels, val_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

# 二、初始化模型与数据集
tokenizer = BertTokenizer.from_pretrained("hfl/chinese-bert-wwm-ext")
model = BertForSequenceClassification.from_pretrained(
    "hfl/chinese-bert-wwm-ext",
    num_labels=12,  # 10正常+2异常=12类
    output_hidden_states=True,
    device_map="auto"
)


# 数据集类
class FinancialTemplateDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

    def __len__(self):
        return len(self.labels)


train_dataset = FinancialTemplateDataset(train_texts, train_labels, tokenizer)
val_dataset = FinancialTemplateDataset(val_texts, val_labels, tokenizer)

# 三、微调训练（MVP简化参数，快速收敛）
training_args = TrainingArguments(
    output_dir="./finance_bert_mvp",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,  # 小规模数据减少epoch避免过拟合
    learning_rate=5e-5,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_steps=10
)


# 评估指标
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, predictions)}


# 训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)
trainer.train()

# 四、提取模板向量（本地保存，无需Redis）
template_df = pd.read_csv("local_extracted_templates.csv")


def extract_template_vectors(template_df, model, tokenizer):
    model.eval()
    vectors = []
    with torch.no_grad():
        for idx, row in template_df.iterrows():
            template = row["模板内容"]
            template_id = row["模板ID"]
            # 编码
            inputs = tokenizer(
                template,
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt"
            ).to(model.device)
            # 提取[CLS]向量
            outputs = model(**inputs)
            cls_vector = outputs.hidden_states[-1][:, 0, :].squeeze().cpu().numpy()
            vectors.append({
                "模板ID": template_id,
                "向量": cls_vector
            })

    # 保存向量矩阵和映射表
    vector_matrix = np.array([v["向量"] for v in vectors])
    np.save("local_template_vectors.npy", vector_matrix)
    template_index_map = pd.DataFrame({
        "模板ID": [v["模板ID"] for v in vectors],
        "向量索引": list(range(len(vectors)))
    })
    template_index_map.to_csv("local_template_vector_index.csv", index=False)

    return vector_matrix


vector_matrix = extract_template_vectors(template_df, model, tokenizer)
print("向量提取完成：")
print(f"向量矩阵形状：{vector_matrix.shape}")
print("向量矩阵保存至：local_template_vectors.npy")
print("模板-向量索引映射保存至：local_template_vector_index.csv")