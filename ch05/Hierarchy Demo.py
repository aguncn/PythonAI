# 1. 导入包
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 2. 构造商品数据（特征：价格、面料成本、销量）
data = {
    "价格": [2999, 1999, 2599, 899, 699, 799, 199, 299, 249],
    "面料成本": [800, 600, 750, 200, 150, 180, 50, 80, 60],
    "销量": [50, 80, 65, 500, 600, 550, 2000, 1800, 1900]
}
df = pd.DataFrame(data)
print("商品原始数据：\n", df.head())

# 3. 标准化
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)

# 4. 层次聚类：计算链接矩阵（linkage）
# method='ward'：最小化簇内方差，和K-Means的目标一致，新手优先用这个
linked = linkage(df_scaled, method='ward')

# 5. 画树状图
plt.figure(figsize=(12, 8))
dendrogram(
    linked,
    labels=[f'商品{i+1}' for i in range(len(df))],  # 给每个样本标名字
    orientation='top',
    distance_sort='descending',
    show_leaf_counts=True
)
# 画切割线，定3类
plt.axhline(y=3, color='red', linestyle='--', label='切割线（3类）')
plt.xlabel('商品编号')
plt.ylabel('距离（相似度）')
plt.title('商品层次聚类树状图')
plt.legend()
plt.show()

# 6. 给商品贴聚类标签（用fcluster切割树状图）
from scipy.cluster.hierarchy import fcluster
df['聚类标签'] = fcluster(linked, t=3, criterion='distance')
# 重命名标签：1=高端，2=中端，3=低端（看均值）
df['商品等级'] = df['聚类标签'].map({1:'高端', 2:'中端', 3:'低端'})
print("商品聚类结果：\n", df[['价格', '面料成本', '销量', '商品等级']])
'''
      价格  面料成本    销量 商品等级
0  2999   800    50   高端
1  1999   600    80   高端
2  2599   750    65   高端
3   899   200   500   低端
4   699   150   600   低端
5   799   180   550   低端
6   199    50  2000   中端
7   299    80  1800   中端
8   249    60  1900   中端
'''