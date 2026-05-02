# 鸢尾花分类
# 功能：根据花萼长度、花萼宽度、花瓣长度、花瓣宽度，预测鸢尾花的品种（3类）
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris  # 加载自带数据集
from sklearn.model_selection import train_test_split  # 拆分训练集/测试集
from sklearn.preprocessing import StandardScaler  # 数据归一化
from sklearn.linear_model import LogisticRegression  # 逻辑回归模型
from sklearn.metrics import accuracy_score, classification_report  # 评估指标

# 1. 加载数据
iris = load_iris()
X = iris.data  # 特征：花萼长度、花萼宽度、花瓣长度、花瓣宽度
y = iris.target  # 标签：鸢尾花品种（0、1、2分别代表三类）
# 转换成DataFrame，方便查看数据
iris_df = pd.DataFrame(X, columns=iris.feature_names)
iris_df["species"] = y
print("数据集前5行：")
print(iris_df.head())
'''
   sepal length (cm)  sepal width (cm)  ...  petal width (cm)  species
0                5.1               3.5  ...               0.2        0
1                4.9               3.0  ...               0.2        0
2                4.7               3.2  ...               0.2        0
3                4.6               3.1  ...               0.2        0
4                5.0               3.6  ...               0.2        0

[5 rows x 5 columns]
'''

# 2. 数据预处理（归一化）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 对特征进行归一化

# 3. 拆分训练集和测试集（8:2比例）
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n训练集数量：{len(X_train)}，测试集数量：{len(X_test)}")
# 输出 训练集数量：120，测试集数量：30

# 4. 训练逻辑回归模型
model = LogisticRegression()
model.fit(X_train, y_train)  # 用训练集训练模型
print("\n模型训练完成")

# 5. 预测与评估
y_pred = model.predict(X_test)  # 用测试集预测
accuracy = accuracy_score(y_test, y_pred)  # 计算准确率
print(f"\n模型准确率：{accuracy:.2f}") # 输出： 模型准确率：0.93
# 输出详细评估报告
print("\n详细评估报告：")
print(classification_report(y_test, y_pred))
'''
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        10
           1       0.90      0.90      0.90        10
           2       0.90      0.90      0.90        10

    accuracy                           0.93        30
   macro avg       0.93      0.93      0.93        30
weighted avg       0.93      0.93      0.93        30
'''

# 6. 用新数据预测
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])  # 新花的特征数据
new_flower_scaled = scaler.transform(new_flower)  # 归一化（复用训练好的scaler）
prediction = model.predict(new_flower_scaled)
print(f"\n新花品种预测结果：{iris.target_names[prediction][0]}")
# 输出： 新花品种预测结果：setosa