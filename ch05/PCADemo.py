# 1. 导入包（用sklearn自带的手写数字数据集）
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 2. 加载数据（手写数字：8×8像素，共64维，新手先玩这个，28×28的同理）
digits = load_digits()
X = digits.data  # 特征：64维像素值
y = digits.target  # 标签：0-9的数字
print(f"原始数据维度：{X.shape}")  # (1797, 64) 1797个样本，64维

# 3. 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. PCA降维：降到20维
pca = PCA(n_components=20, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"降维后数据维度：{X_pca.shape}")  # (1797, 20)

# 看PCA保留的方差比例（新手重点看这个！）
print(f"前20个主成分保留的方差比例：{np.sum(pca.explained_variance_ratio_):.2f}")
# 解释：如果输出0.85，说明20维保留了85%的核心信息

# 5. 分类验证：对比原始数据和降维后数据的分类准确率
# 5.1 原始数据分类
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
acc_original = accuracy_score(y_test, y_pred)
print(f"原始数据分类准确率：{acc_original:.2f}")

# 5.2 降维后数据分类
X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)
lr.fit(X_train_pca, y_train)
y_pred_pca = lr.predict(X_test_pca)
acc_pca = accuracy_score(y_test, y_pred_pca)
print(f"降维后数据分类准确率：{acc_pca:.2f}")

from sklearn.metrics import silhouette_score, adjusted_rand_score

# 2. ARI（接手写数字PCA数据，有真实标签）
# 先对降维后的数据做K-Means聚类（K=10，对应数字0-9）
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=10, random_state=42)
y_pred_kmeans = kmeans.fit_predict(X_pca)
ari = adjusted_rand_score(y, y_pred_kmeans)
print(f"PCA降维后聚类的ARI：{ari:.2f}")  # 越高说明和真实数字标签越一致