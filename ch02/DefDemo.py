# 定义数据标准化函数：(数据-均值)/标准差
def normalize_data(data):
    mean = sum(data) / len(data)  # 计算均值
    std = (sum((x - mean)**2 for x in data) / len(data))**0.5  # 计算标准差
    normalized = [(x - mean)/std for x in data]  # 标准化
    return normalized

# 测试函数：处理样本特征数据
features = [10, 20, 30, 40, 50]
norm_features = normalize_data(features)
print("标准化后的数据：", norm_features)

# 测试：处理特征数据
features = [2, 5, 8, 10, 3]
# 先算特征列表的最小值和最大值（全局的，不然归一化没意义）
features_min = min(features)
features_max = max(features)

# lambda只处理单个元素，用列表推导式遍历每个数
normalize = lambda x: (x - features_min) / (features_max - features_min)
norm_features = [normalize(x) for x in features]

print("归一化后的数据：", norm_features)
# 输出：[0.0, 0.375, 0.75, 1.0, 0.125]