# 机器学习（逻辑回归）：判断高价值用户
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 读取数据并预处理（简化版）
user_data = pd.read_csv("user_data.csv")
X = user_data[["3month_spend", "monthly_login", "member_level", "referral_count"]]
y = user_data["is_high_value"]  # 已标注的标签

# 拆分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练逻辑回归模型
model = LogisticRegression()
model.fit(X_train, y_train)

# 预测并评估
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"模型准确率：{accuracy:.2f}") # 输出： 模型准确率：1.00

# 对新用户预测
new_user = [[4500, 8, 2, 5]]  # 消费、登录、会员等级、推荐人数
print(f"新用户是否为高价值用户：{model.predict(new_user)[0]}") # 输出： 新用户是否为高价值用户：1