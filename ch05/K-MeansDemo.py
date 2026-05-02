# 1. 导入包
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 2. 构造模拟电商用户数据（新手先跑模拟数据，再换真实数据）
# 特征：近3个月消费金额、复购次数、最后一次消费间隔（天）
data = {
    "消费金额": [5000, 800, 100, 4500, 900, 150, 4800, 750, 120, 5200, 850, 90],
    "复购次数": [10, 3, 1, 9, 2, 1, 11, 3, 0, 12, 2, 0],
    "最后消费间隔": [5, 20, 90, 7, 25, 85, 4, 18, 95, 6, 22, 88]
}
df = pd.DataFrame(data)
print("原始数据：\n", df.head())

# 3. 标准化（关键！不然消费金额的数值大，会盖过其他特征）
# 类比：音乐里的音高（Hz）和时长（s）单位不一样，得先归一化才能比
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)
print("标准化后数据：\n", df_scaled[:5])

# 4. 用肘部法则找最优K
sse = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(df_scaled)
    sse.append(kmeans.inertia_)  # inertia_就是SSE

# 画肘部图
plt.figure(figsize=(10, 6))
plt.plot(k_range, sse, marker='o', color='darkblue')
plt.xlabel('K值（聚类数量）')
plt.ylabel('SSE（距离平方和）')
plt.title('K-Means肘部法则图')
plt.axvline(x=3, color='red', linestyle='--', label='最优K=3')
plt.legend()
plt.show()

# 5. 用最优K=3做聚类
kmeans = KMeans(n_clusters=3, random_state=42)
df['聚类标签'] = kmeans.fit_predict(df_scaled)
print("聚类结果：\n", df.groupby('聚类标签').mean())  # 看每个聚类的特征均值

# 接之前K-Means电商用户数据（无标签，用轮廓系数）
from sklearn.metrics import silhouette_score, adjusted_rand_score

# 1. 轮廓系数
sil_score = silhouette_score(df_scaled, df['聚类标签'])
print(f"K-Means聚类轮廓系数：{sil_score:.2f}")  # 大于0.5就是不错的结果

# 6. 可视化聚类结果（取前两个特征：消费金额、复购次数）
plt.figure(figsize=(10, 6))
colors = ['red', 'green', 'blue']
labels = ['高价值用户', '潜力用户', '流失用户']
for i in range(3):
    plt.scatter(
        df[df['聚类标签']==i]['消费金额'],
        df[df['聚类标签']==i]['复购次数'],
        c=colors[i], label=labels[i], s=80
    )
# 画聚类中心点（反标准化回来）
centers = scaler.inverse_transform(kmeans.cluster_centers_)
plt.scatter(centers[:,0], centers[:,1], c='black', marker='*', s=200, label='聚类中心')
plt.xlabel('消费金额（元）')
plt.ylabel('复购次数')
plt.title('电商用户K-Means聚类结果')
plt.legend()
plt.show()