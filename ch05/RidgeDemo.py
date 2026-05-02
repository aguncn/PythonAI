# 导入核心工具库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge  # 岭回归模型
from sklearn.preprocessing import StandardScaler  # 数据标准化（岭回归必需）
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 加载加州房价数据集
data = fetch_california_housing()
X, y = data.data, data.target
feature_names = data.feature_names  # 特征名称，用于结果解读


# 数据标准化（岭回归关键步骤：消除特征量级差异对正则化的影响）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)  # 对特征做均值0、方差1的标准化

# 划分训练集(80%)和测试集(20%)，固定随机种子确保可复现
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, shuffle=True
)

# 初始化并训练岭回归模型（alpha=1.0为默认正则化强度，可调整）
ridge_model = Ridge(alpha=1.0, random_state=42)
ridge_model.fit(X_train, y_train)  # 模型学习特征与房价的线性关系（含正则化约束）

# 测试集预测
y_pred = ridge_model.predict(X_test)

# 计算3个核心评估指标
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# 输出核心结果
print("\n" + "="*60)
print("岭回归模型核心结果（加州房价数据集）")
print("="*60)
print(f"特征名称：{feature_names}")
# 特征名称：['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']
print(f"对应系数：{np.round(ridge_model.coef_, 3)}")
# 对应系数：[ 0.852  0.122 -0.305  0.371 -0.002 -0.037 -0.896 -0.868]
print(f"基准房价（截距）：{np.round(ridge_model.intercept_, 3)} 百千美元")
# 基准房价（截距）：2.068 百千美元
print(f"正则化强度 alpha：{ridge_model.alpha}")
# 正则化强度 alpha：1.0
print(f"决定系数 R²：{np.round(r2, 3)} → 模型可解释{int(r2*100)}%的房价波动")
# 决定系数 R²：0.576 → 模型可解释57%的房价波动
print(f"平均绝对误差 MAE：{np.round(mae, 3)} 百千美元 → 平均预测偏差{np.round(mae*10, 1)}万美元")
# 平均绝对误差 MAE：0.533 百千美元 → 平均预测偏差5.3万美元
print(f"均方根误差 RMSE：{np.round(rmse, 3)} 百千美元 → 极端偏差敏感指标")
# 均方根误差 RMSE：0.746 百千美元 → 极端偏差敏感指标

# 可视化预测效果
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='#E97451')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', linewidth=2)
plt.xlabel('真实房价（百千美元）', fontsize=11)
plt.ylabel('预测房价（百千美元）', fontsize=11)
plt.title('岭回归：真实房价 vs 预测房价', fontsize=13, pad=15)
plt.grid(alpha=0.3)
plt.show()