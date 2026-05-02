# 第一步：导入需要的库（新手记不住没关系，先复制用，用多了自然记住）
import pandas as pd
from sklearn.ensemble import RandomForestClassifier  # 随机森林分类器
from sklearn.model_selection import train_test_split  # 拆分训练/测试集
from sklearn.metrics import accuracy_score, recall_score  # 评估模型

# 第二步：准备数据（这里用模拟数据，真实场景替换成你的Excel/Csv路径）
# 生成1000条客户数据：4个特征+1个目标变量（流失与否）
data = pd.DataFrame({
    "monthly_cost": [50, 80, 30, 120, 45] * 200,  # 月均消费（30-120元）
    "complaint_times": [0, 1, 2, 0, 3] * 200,     # 近3月投诉次数（0-3次）
    "package_years": [1, 5, 2, 8, 0.5] * 200,    # 套餐使用时长（0.5-8年）
    "has_broadband": [1, 1, 0, 1, 0] * 200,      # 是否办宽带（1=是，0=否）
    "churn": [0, 0, 1, 0, 1] * 200               # 是否流失（1=是，0=否）
})

# 拆分特征（X）和目标变量（y），再分训练集（80%）和测试集（20%）
X = data[["monthly_cost", "complaint_times", "package_years", "has_broadband"]]
y = data["churn"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 第三步：训练+预测+评估（核心代码就3行，参数解释看注释）
# n_estimators=100：用100棵决策树（新手先默认100，不够再加）
# max_depth=5：每棵树最深5层（防止树太复杂导致过拟合，新手别超过10）
rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf_model.fit(X_train, y_train)  # 训练模型
y_pred = rf_model.predict(X_test)  # 用测试集预测

# 看模型效果（准确率：对的比例；召回率：流失客户中预测对的比例）
print(f"准确率：{accuracy_score(y_test, y_pred):.2f}")  # 一般能到85%以上
print(f"流失客户召回率：{recall_score(y_test, y_pred):.2f}")  # 重点看这个，尽量到80%

# 新手必看：哪个特征最重要？（随机森林能告诉你，不用猜）
feature_importance = pd.DataFrame({
    "特征": X.columns,
    "重要性": rf_model.feature_importances_
}).sort_values("重要性", ascending=False)
print("\n特征重要性：")
print(feature_importance)
# 通常会看到“投诉次数”最重要，这和业务逻辑完全对得上——投诉多的客户确实容易流失