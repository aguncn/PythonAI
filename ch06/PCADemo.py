from sklearn.decomposition import PCA
import numpy as np
# 生成10维随机数据（模拟高维样本，100个样本）
data = np.random.randn(100, 10)
# 初始化PCA，降到7维
pca = PCA(n_components=7)
# 降维并保留模型
data_reduced = pca.fit_transform(data)
# 查看保留的信息比例
print("保留的信息占比：", sum(pca.explained_variance_ratio_))
# 保留的信息占比： 0.808958800839183