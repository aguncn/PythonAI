# 导入库
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, confusion_matrix
)
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 生成不平衡分类数据（模拟疾病诊断：95%阴性，5%阳性）
X, y = make_classification(
    n_samples=1000,  # 1000个样本
    n_classes=2,  # 2个类别
    weights=[0.95, 0.05],  # 阴性占95%，阳性占5%
    random_state=42
)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 训练逻辑回归模型（随便用一个分类模型，重点在评估）
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 计算三个核心指标
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)  # 精确率（默认正类是1）
recall = recall_score(y_test, y_pred)  # 召回率（默认正类是1）

# 打印指标结果
print("分类模型评估指标：")
print(f"准确率：{accuracy:.4f}")  # 准确率：0.9350
print(f"精确率：{precision:.4f}")  # 精确率：0.2500
print(f"召回率：{recall:.4f}")  # 召回率：0.0909

# 计算混淆矩阵
cm = confusion_matrix(y_test, y_pred)
# 混淆矩阵的标签（行=真实类别，列=预测类别）
labels = ['阴性N（0）', '阳性P（1）']

# 画混淆矩阵热力图（直观易懂，新手必画）
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,  # 显示数值
    fmt='d',  # 数值格式为整数
    cmap='Blues',  # 颜色主题
    xticklabels=labels,
    yticklabels=labels
)
plt.xlabel('预测类别', fontsize=12)
plt.ylabel('真实类别', fontsize=12)
plt.title('混淆矩阵热力图（模拟疾病诊断）', fontsize=14)
plt.tight_layout()
plt.show()

# 用通俗的话解释指标，帮新手理解
print("\n===== 指标通俗解释 =====")
print(f"准确率：所有预测中，对的比例 = (真阳性+真阴性)/总样本 → 看整体表现")
print(f"精确率：说你有病的人里，真有病的比例 = 真阳性/(真阳性+假阳性) → 怕误诊就看它")
print(f"召回率：真有病的人里，被查出来的比例 = 真阳性/(真阳性+假阴性) → 怕漏诊就看它")