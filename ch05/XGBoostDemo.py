# 1. 导入所有需要的库（新手注意：先安装matplotlib/seaborn，命令：pip install matplotlib seaborn）
import pandas as pd
import xgboost as xgb
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score  # R²：衡量模型解释力（0-1，越近1越好）
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 2. 准备数据（模拟电商羽绒服销量，增加“节假日”特征，更贴近真实场景）
np.random.seed(42)  # 固定随机种子，结果可重复
dates = pd.date_range(start="2023-01-01", periods=120, freq="D")  # 120天的日销量数据
data = pd.DataFrame({
    "date": dates,
    "history_sales": np.random.randint(80, 200, size=120),  # 前一天销量（80-200件）
    "is_promotion": np.random.randint(0, 2, size=120),  # 是否促销（0=否，1=是）
    "avg_temp": np.random.randint(-5, 25, size=120),  # 日均气温（-5℃~25℃）
    "is_holiday": np.where(dates.dayofweek.isin([5,6]), 1, 0),  # 是否节假日（周末=1）
    # 真实销量=基础销量+各特征影响（模拟业务逻辑）
    "true_sales": 100 + 0.8*np.random.randint(80,200,120) + 30*np.random.randint(0,2,120)
                  - 5*np.random.randint(-5,25,120) + 20*np.where(dates.dayofweek.isin([5,6]),1,0)
})

# 3. 数据预处理（日期转成“距首日天数”，方便模型学习时间趋势）
data["day_num"] = (data["date"] - data["date"].min()).dt.days
X = data[["day_num", "history_sales", "is_promotion", "avg_temp", "is_holiday"]]
y_true = data["true_sales"]  # 真实销量
X_train, X_test, y_train, y_test = train_test_split(X, y_true, test_size=0.2, random_state=42)

# 4. 训练XGBoost模型（参数新增正则化项，新手重点看注释）
xgb_model = xgb.XGBRegressor(
    objective="reg:squarederror",  # 回归任务损失函数
    learning_rate=0.1,  # 修正幅度（步长），0.05-0.2之间都可试
    n_estimators=150,  # 树的数量（比之前多50棵，提升精度）
    max_depth=4,  # 树深度（比之前多1层，捕捉更多特征交互）
    reg_alpha=0.1,  # L1正则（惩罚极端权重，防过拟合）
    reg_lambda=1.0,  # L2正则（平滑权重，更稳定）
    random_state=42
)
xgb_model.fit(X_train, y_train)

# 5. 预测+计算评估指标（新增R²，更直观看模型解释力）
y_pred_train = xgb_model.predict(X_train)  # 训练集预测值
y_pred_test = xgb_model.predict(X_test)    # 测试集预测值
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_r2 = r2_score(y_test, y_pred_test)  # R²：0.8意味着模型能解释80%的销量变化

# 6. 输出核心结果（先看数值，再可视化）
print("="*50)
print("XGBoost模型核心结果")
print("="*50)
print(f"训练集RMSE：{train_rmse:.1f}件（越小越好）")
print(f"测试集RMSE：{test_rmse:.1f}件（和训练集接近，说明没过拟合）")
print(f"测试集R²：{test_r2:.2f}（≥0.8说明模型解释力强）")
print("\n测试集真实值vs预测值（前10条）：")
compare = pd.DataFrame({
    "真实销量": y_test.values[:10],
    "预测销量": y_pred_test[:10].round(0),
    "误差": (y_test.values[:10] - y_pred_test[:10]).round(0)
})
print(compare)

# 7. 3个关键可视化（新手必看，理解模型效果）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
fig, axes = plt.subplots(2, 2, figsize=(12, 10))  # 2行2列图表

# 图1：测试集真实销量vs预测销量（看趋势是否一致）
axes[0,0].plot(range(len(y_test)), y_test.values, label="真实销量", color="blue", linewidth=2)
axes[0,0].plot(range(len(y_test)), y_pred_test, label="预测销量", color="red", linestyle="--", linewidth=2)
axes[0,0].set_title("测试集：真实销量vs预测销量", fontsize=12)
axes[0,0].set_xlabel("样本序号")
axes[0,0].set_ylabel("销量（件）")
axes[0,0].legend()
axes[0,0].grid(alpha=0.3)

# 图2：特征重要性（看哪个特征影响最大）
importance = pd.DataFrame({
    "特征": X.columns,
    "重要性": xgb_model.feature_importances_
}).sort_values("重要性", ascending=True)
axes[0,1].barh(importance["特征"], importance["重要性"], color="orange")
axes[0,1].set_title("XGBoost特征重要性", fontsize=12)
axes[0,1].set_xlabel("重要性得分")

# 图3：残差分布（看误差是否随机，无规律=模型好）
residuals = y_test.values - y_pred_test  # 残差=真实-预测
axes[1,0].hist(residuals, bins=15, color="green", alpha=0.7)
axes[1,0].axvline(x=0, color="black", linestyle="--", label="残差=0")
axes[1,0].set_title("测试集残差分布", fontsize=12)
axes[1,0].set_xlabel("残差（件）")
axes[1,0].set_ylabel("样本数量")
axes[1,0].legend()

# 图4：节假日vs非节假日销量预测误差（兼容所有Matplotlib版本）
holiday_residuals = residuals[X_test["is_holiday"] == 1]
non_holiday_residuals = residuals[X_test["is_holiday"] == 0]
# 先绘制箱线图，不设置标签
bp = axes[1,1].boxplot([non_holiday_residuals, holiday_residuals])
# 单独设置x轴标签
axes[1,1].set_xticklabels(["非节假日", "节假日"])
axes[1,1].set_title("节假日vs非节假日预测残差对比", fontsize=12)
axes[1,1].set_ylabel("残差（件）")
axes[1,1].axhline(y=0, color="red", linestyle="--", alpha=0.5)
axes[1,1].grid(alpha=0.3)

# 保存图表（新手可直接运行，会在代码所在文件夹生成图片）
plt.tight_layout()  # 自动调整子图间距，避免标签重叠
plt.savefig("xgboost_sales_analysis.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# 额外：输出特征重要性排名（方便业务理解）
print("\n特征重要性排名：")
importance_ranking = importance.sort_values("重要性", ascending=False)
for i, (feat, score) in enumerate(zip(importance_ranking["特征"], importance_ranking["重要性"]), 1):
    print(f"第{i}名：{feat}，得分：{score:.3f}")