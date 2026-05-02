import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 设置风格
plt.style.use('seaborn-v0_8')
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

print("步骤1：模拟银行客户数据")
# 假设我们有 5 个特征，1 个标签（1=流失，0=留存）
# 数据量设大一点，让森林跑起来
np.random.seed(42)
n_samples = 1000
data = pd.DataFrame({
    'age': np.random.randint(18, 70, n_samples),
    'balance': np.random.randint(1000, 100000, n_samples),
    'products': np.random.choice([1, 2, 3, 4], n_samples), # 持有产品数
    'has_credit_card': np.random.choice([0, 1], n_samples),
    'active_member': np.random.choice([0, 1], n_samples),
})
# 制造一个稍微复杂的逻辑作为标签，模拟真实世界的非线性
# 比如：年纪大且不活跃，或者余额极低的人容易流失
data['exited'] = (
    (data['age'] > 50) & (data['active_member'] == 0) |
    (data['balance'] < 5000)
).astype(int)

# 引入一点噪音（现实数据总是不完美的）
noise_indices = np.random.choice(n_samples, 50)
data.loc[noise_indices, 'exited'] = 1 - data.loc[noise_indices, 'exited']

X = data.drop('exited', axis=1)
y = data['exited']

print("步骤2：划分训练集和测试集")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

print("步骤3：随机森林")
# n_estimators=100: 招募100个决策树成员
# max_depth=6: 限制树的深度，防止单棵树太“钻牛角尖”（过拟合）
# n_jobs=-1: 动用你电脑所有的CPU核心并行计算
rf_model = RandomForestClassifier(n_estimators=100, max_depth=6, n_jobs=-1, random_state=42)

print("正在训练模型...")
rf_model.fit(X_train, y_train)

print("步骤4：预测与评估")
y_pred = rf_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"预测准确率: {acc:.4f}")


# 可视化混淆矩阵
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('随机森林预测结果混淆矩阵')
plt.show()

print("\n步骤5：哪个特征最重要？")
# feature_importances_ 是随机森林附送的超级福利
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False))