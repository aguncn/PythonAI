import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 1. 正态分布（模拟身高、体重等连续数据）
norm_data = np.random.normal(loc=175, scale=10, size=10000)  # 均值175，标准差10
# 2. 二项分布（模拟抛硬币、分类标签等离散数据）
binom_data = np.random.binomial(n=1, p=0.2, size=10000)  # 1次试验，成功概率0.5
# 绘图对比
plt.figure(figsize=(12, 4))
# 正态分布直方图
plt.subplot(1, 2, 1)
plt.hist(norm_data, bins=50, alpha=0.7, color='blue')
plt.title('正态分布（模拟身高数据）')
plt.xlabel('身高（cm）')
plt.ylabel('人数')
# 二项分布直方图
plt.subplot(1, 2, 2)
plt.hist(binom_data, bins=2, alpha=0.7, color='orange')
plt.title('二项分布（模拟抛硬币结果）')
plt.xlabel('结果（0=反面，1=正面）')
plt.ylabel('次数')
plt.show()