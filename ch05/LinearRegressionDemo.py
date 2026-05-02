# 导入核心工具库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 加载加州房价数据集（替代已移除的波士顿数据集）
data = fetch_california_housing()
X, y = data.data, data.target  # X:8个特征（收入、房龄等），y:房屋中位数价格（单位：百千美元）
feature_names = data.feature_names  # 获取特征名称，便于结果解读


# 划分训练集(80%)和测试集(20%)，固定random_state确保结果可复现
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# 初始化线性回归模型，默认使用普通最小二乘法求解最优参数
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)  # 模型从训练数据中学习特征与房价的线性关系

# 用测试集进行预测，验证模型泛化能力
y_pred = lr_model.predict(X_test)

# 计算3个核心评估指标，全面衡量模型效果
r2 = r2_score(y_test, y_pred)  # 决定系数（解释力）
mae = mean_absolute_error(y_test, y_pred)  # 平均绝对误差（直观偏差）
rmse = np.sqrt(mean_squared_error(y_test, y_pred))  # 均方根误差（放大极端偏差）

# 输出核心结果，保留3位小数提升可读性
print("\n" + "="*60)
print("线性回归模型核心结果（加州房价数据集）")
print("="*60)
print(f"特征名称：{feature_names}")
# 输出： 特征名称：['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
print(f"对应系数：{np.round(lr_model.coef_, 3)}")
# 输出： 对应系数：[ 0.449  0.01  -0.123  0.783 -0.    -0.004 -0.42  -0.434]
print(f"基准房价（截距）：{np.round(lr_model.intercept_, 3)} 百千美元")
# 输出： 基准房价（截距）：-37.023 百千美元
print(f"决定系数 R²：{np.round(r2, 3)} → 模型可解释{int(r2*100)}%的房价波动")
# 输出： 决定系数 R²：0.576 → 模型可解释57%的房价波动
print(f"平均绝对误差 MAE：{np.round(mae, 3)} 百千美元 → 平均预测偏差{np.round(mae*10, 1)}万美元")
# 输出： 平均绝对误差 MAE：0.533 百千美元 → 平均预测偏差5.3万美元
print(f"均方根误差 RMSE：{np.round(rmse, 3)} 百千美元 → 极端偏差的敏感指标")
# 输出： 均方根误差 RMSE：0.746 百千美元 → 极端偏差的敏感指标

# 可视化预测效果，直观验证拟合质量
plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文乱码
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='#2E86AB')  # 散点图展示真实值与预测值
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)  # 理想拟合线（预测=真实）
plt.xlabel('真实房价（百千美元）', fontsize=11)
plt.ylabel('预测房价（百千美元）', fontsize=11)
plt.title('线性回归：真实房价 vs 预测房价', fontsize=13, pad=15)
plt.grid(alpha=0.3)
plt.show()