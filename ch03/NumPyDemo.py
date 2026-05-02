import numpy as np
# 把二维列表转换成ndarray，适合存储多个样本的特征
data = np.array([[1,2,3], [4,5,6]])

# 创建3行4列的全零数组，指定dtype为float32节省内存
weights = np.zeros((3,4), dtype=np.float32)

# 创建1行5列的全一数组，对应5个特征的偏置项
bias = np.ones(5, dtype=np.float32)

# 查看数组维度（样本数、特征数）
print(data.shape)  # 输出(2,3)，表示2个样本3个特征
# 查看数据类型
print(data.dtype)  # 输出int64，可手动指定为float32


import numpy as np

# 先创建一个5行8列的模拟数据（5个样本，8个特征）
data = np.array([[1,2,3,4,5,6,7,8],
                 [9,10,11,12,13,14,15,16],
                 [17,18,19,20,21,22,23,24],
                 [25,26,27,28,29,30,31,32],
                 [33,34,35,36,37,38,39,40]])

# 1. 取前3个样本的前5个特征（常用：提取核心样本+核心特征）
core_data = data[0:3, :5]
print(core_data)
'''
[[ 1  2  3  4  5]
 [ 9 10 11 12 13]
 [17 18 19 20 21]]
'''

# 2. 取第2个样本（索引1）的所有特征（单独分析某个样本）
single_sample = data[1, :]
print(single_sample) # 输出[ 9 10 11 12 13 14 15 16]

# 3. 取所有样本的第3个特征（索引2）（分析单个特征的分布）
single_feature = data[:, 2]
print(single_feature) # 输出 [ 3 11 19 27 35]

# 模拟一张256x256的彩色图（随机生成0-255的像素值）
img = np.random.randint(0, 256, (256,256,3), dtype=np.uint8)

# 裁剪中间100x100区域（从78行到177行，78列到177列）
cropped_img = img[78:178, 78:178, :]