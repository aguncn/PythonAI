# 导入库
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 加载新闻数据集，选4个常见类别（简化问题，新手易上手）
categories = ['alt.atheism', 'soc.religion.christian', 'comp.graphics', 'sci.med']
newsgroups = fetch_20newsgroups(
    subset='all',  # 加载所有数据
    categories=categories,  # 只选4个类别
    remove=('headers', 'footers', 'quotes'),  # 去除无关内容，简化文本
    random_state=42
)

X_text = newsgroups.data  # 新闻文本（原始数据，是字符串）
y = newsgroups.target  # 新闻类别标签（0-3，对应4个类别）

# 把文本转换成算法能懂的特征（TF-IDF：关键词频率）
vectorizer = TfidfVectorizer(
    stop_words='english',  # 去除英文停用词（the、and等无意义词）
    max_features=2000  # 只取2000个高频关键词，避免特征太多
)
X = vectorizer.fit_transform(X_text).toarray()  # 文本→特征矩阵（行数=新闻数，列数=2000）

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化SVM模型，用线性核（新手首选，简单易理解）
svm_model = SVC(kernel='linear', random_state=42)

# 训练模型
svm_model.fit(X_train, y_train)

# 预测
y_pred = svm_model.predict(X_test)

# 计算准确率
accuracy = accuracy_score(y_test, y_pred)
print(f"SVM新闻分类准确率：{accuracy:.2f}")  # 一般能到0.85左右
# SVM新闻分类准确率：0.83

# 展示每个类别最具代表性的10个关键词（新手必看，直观理解特征）
feature_names = vectorizer.get_feature_names_out()  # 关键词名称
print("\n每个类别的核心关键词：")
for i, category in enumerate(newsgroups.target_names):
    # 每个类别对应的系数最大的10个关键词（系数越大，区分度越高）
    top10_idx = np.argsort(svm_model.coef_[i])[-10:]
    top10_words = feature_names[top10_idx]
    print(f"{category}：{', '.join(top10_words)}")

'''
每个类别的核心关键词：
alt.atheism：religious, bible, words, laws, islamic, rest, religion, atheism, god, people
comp.graphics：million, answer, government, religious, atheism, post, koresh, atheists, god, religion
sci.med：qur, bobby, believing, koresh, wouldn, islam, social, atheism, humans, cheers
soc.religion.christian：42, ftp, code, images, computer, hacker, version, number, 3d, graphics
'''