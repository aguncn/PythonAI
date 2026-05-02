# For循环
x = []
y = []
for i in range(1000):
    x.append(i)
    y.append(2*i + 3)

# 列表推导式生成自变量x，直接遍历0到999的整数，高效简洁
x = [i for i in range(1000)]
# 基于x生成因变量y，同时完成计算，相当于“一边生成一边运算”
y = [2*i + 3 for i in x]

# 假设iris_features是存储鸢尾花特征的列表，每个元素是[花萼长度, 花萼宽度, 花瓣长度, 花瓣宽度]
iris_features = [[5.1, 3.5, 1.4, 0.2],
                 [6.7, 3.1, 5.6, 2.4],
                 [5.9, 3.0, 5.1, 1.8],
                 [5.8, 2.7, 4.1, 1.0]]
# 列表推导式筛选花瓣长度（索引2）大于5.0的样本，同时保留所有特征
long_petal_features = [feat for feat in iris_features if feat[2] > 5.0]
print(long_petal_features)  # 输出：[[6.7, 3.1, 5.6, 2.4], [5.9, 3.0, 5.1, 1.8]]