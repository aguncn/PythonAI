# 导入需要的库，新手不用纠结库的原理，先会用就行
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 模拟广告点击数据：3个特征+1个标签
# 特征：浏览时长(秒)、历史点击次数、兴趣匹配度(0-1)
# 标签：1=点击，0=未点击
data = pd.DataFrame({
    'view_time': np.random.randint(1, 30, 1000),  # 随机生成1-30秒的浏览时长
    'click_history': np.random.randint(0, 10, 1000),  # 0-10次历史点击
    'interest_match': np.random.rand(1000),  # 0-1之间的兴趣匹配度
    'clicked': np.random.randint(0, 2, 1000)  # 0或1表示是否点击
})

print(data.head())

# 拆分特征（X）和标签（y）：算法用特征猜标签
X = data[['view_time', 'click_history', 'interest_match']]
y = data['clicked']

# 划分训练集和测试集：80%数据让模型学规律，20%数据测试学得好不好
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化逻辑回归模型，max_iter设大一点避免训练不收敛
lr_model = LogisticRegression(max_iter=1000)

# 训练模型：让模型从训练数据里学“哪些特征会导致点击”
lr_model.fit(X_train, y_train)

# 预测：先算点击概率，再按0.5阈值分类
y_prob = lr_model.predict_proba(X_test)[:, 1]  # 取“点击”（标签1）的概率
y_pred = (y_prob > 0.5).astype(int)  # 概率>0.5归为1（点击），否则0（未点击）

# 计算准确率：看模型猜中了多少
accuracy = accuracy_score(y_test, y_pred)
print(f"模型准确率：{accuracy:.2f}")  # 输出类似0.52（新手不用纠结准确率高低，先跑通）