# 导入库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 模拟信用评估数据：4个特征+1个标签
data = pd.DataFrame({
    'annual_income': np.random.randint(10, 50, 1000),  # 年收入（10-50万）
    'work_years': np.random.randint(1, 15, 1000),  # 工作年限（1-15年）
    'overdue_times': np.random.randint(0, 5, 1000),  # 逾期次数（0-4次）
    'has_mortgage': np.random.randint(0, 2, 1000),  # 有无房贷（0=无，1=有）
})
data['approve'] = np.where(
    (data['annual_income'] > 25) & (data['work_years'] > 3) & (data['overdue_times'] < 2),
    1, 0  # 满足三个条件→放贷（1），否则不放贷（0）
)

# 拆分特征和标签
X = data[['annual_income', 'work_years', 'overdue_times', 'has_mortgage']]
y = data['approve']

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化决策树模型，限制深度为3（避免过拟合，新手必做）
dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)

# 训练模型
dt_model.fit(X_train, y_train)

# 预测
y_pred = dt_model.predict(X_test)

# 计算准确率
accuracy = accuracy_score(y_test, y_pred)
print(f"决策树信用评估准确率：{accuracy:.2f}")  # 一般在0.8左右

# 可视化决策树（重点！让你看到算法是怎么“问问题”的）
plt.figure(figsize=(12, 8))  # 图的大小
plot_tree(
    dt_model,
    feature_names=X.columns,  # 特征名称
    class_names=['不放贷', '放贷'],  # 类别名称
    filled=True,  # 填充颜色
    rounded=True,  # 圆角
    fontsize=10  # 字体大小
)
plt.title('信用评估决策树（深度限制为3）', fontsize=14)
plt.show()