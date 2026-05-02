import numpy as np

# 模拟10个样本的“年龄”特征（0-100的随机数）
age = np.random.randint(0, 100, 10, dtype=np.uint8)
print("原始年龄：", age) # 输出： [75 89 49 61 87 36 55 64 92 29]

# 1. 缩放：把年龄缩到0-1范围（除以100）
age_scaled = age / 100
print("缩放后年龄：", age_scaled) # 输出：[0.75 0.89 0.49 0.61 0.87 0.36 0.55 0.64 0.92 0.29]

# 2. 偏移：给每个年龄加5（模拟“年龄修正”）
age_offset = age + 5
print("修正后年龄：", age_offset) # 输出：[80 94 54 66 92 41 60 69 97 34]

# 3. 乘法：年龄乘以2（模拟“双倍权重”）
age_double = age * 2
print("双倍权重年龄：", age_double) # 输出： [150 178  98 122 174  72 110 128 184  58]

import numpy as np

# 模拟5个样本、3个特征的特征矩阵（X：5行3列）
X = np.array([[1,2,3],
              [4,5,6],
              [7,8,9],
              [10,11,12],
              [13,14,15]], dtype=np.float32)

# 模拟3个特征的权重（w：3行1列，每个特征对应一个权重）
w = np.array([[0.5], [0.3], [0.2]], dtype=np.float32)

# 矩阵乘法：特征矩阵×权重矩阵（结果是5行1列的预测值）
y_pred = np.dot(X, w)
print("预测值：", y_pred)
'''
预测值： [[ 1.7      ]
 [ 4.7      ]
 [ 7.7000003]
 [10.700001 ]
 [13.700001 ]]
'''

import numpy as np

# 模拟100个用户的“月消费额”（100-5000的随机数）
consume = np.random.randint(100, 5000, 100, dtype=np.int16)

# 1. 均值：平均月消费（看整体消费水平）
consume_mean = np.mean(consume)
print("平均月消费：", round(consume_mean, 2)) # 平均月消费： 2293.21

# 2. 标准差：消费差异（值越大，用户消费差距越大）
consume_std = np.std(consume)
print("消费标准差：", round(consume_std, 2)) # 消费标准差： 1468.45

# 3. 最大值/最小值：找出最高/最低消费（看极端值）
consume_max = np.max(consume)
consume_min = np.min(consume)
print("最高消费：", consume_max, "最低消费：", consume_min) # 最高消费： 4950 最低消费： 236

# 4. 按列算均值（对特征矩阵，算每个特征的均值）
X = np.random.rand(50, 4)  # 50个样本，4个特征
feature_mean = np.mean(X, axis=0)  # axis=0：按列算
print("每个特征的均值：", feature_mean) # 每个特征的均值： [0.4386685  0.50737984 0.46981057 0.54614202]

import numpy as np

# 100个样本，3个特征的矩阵（X：100×3）
X = np.random.rand(10, 3)

# 3个特征的偏置（bias：1×3）
bias = np.array([0.1, 0.2, 0.3], dtype=np.float32)

# 广播运算：给每个样本的每个特征加偏置
X_with_bias = X + bias
print("运算后形状：", X_with_bias.shape)  # 输出(100,3)，说明广播成功

import numpy as np

# 模拟“房屋面积”特征（50-200平方米，30个样本）
area = np.random.randint(50, 200, 30, dtype=np.uint8)
print("原始面积：", area[:5])  # 看前5个值  [ 57 151  86 197 143]

# 归一化计算
area_min = np.min(area)
area_max = np.max(area)
area_normalized = (area - area_min) / (area_max - area_min)

print("归一化后面积：", area_normalized[:5])  # 输出都在0-1之间 [0.         0.66197183 0.20422535 0.98591549 0.6056338 ]

import numpy as np

# 模拟“用户收入”特征（5000-50000，50个样本，故意加一个异常值100000）
income = np.concatenate([np.random.randint(5000, 50000, 49),
                         np.array([100000], dtype=np.float32)])
print("原始收入：", income[:5], "...", income[-1]) # 输出： [18704. 34347.  6407. 12651. 37275.] ... 100000.0

# 标准化计算
income_mean = np.mean(income)
income_std = np.std(income)
income_standardized = (income - income_mean) / income_std

print("标准化后收入：", income_standardized[:5], "...", income_standardized[-1]) # 输出标准化后收入： [-0.65304786  0.27259599 -1.38069873 -1.01122227  0.44585465] ... 4.157483550060738

import numpy as np
# 创建含缺失值的模拟特征数据（nan表示缺失）
data = np.array([[1.2, np.nan, 3.5],
                 [2.1, 4.3, np.nan],
                 [np.nan, 5.2, 6.1]])
# 计算数据均值（忽略缺失值）
data_mean = np.nanmean(data)
# 用均值填充所有缺失值
filled_data = np.nan_to_num(data, nan=data_mean)
print("填充后数据：\n", filled_data)
'''
 [[1.2        3.73333333 3.5       ]
 [2.1        4.3        3.73333333]
 [3.73333333 5.2        6.1       ]]
'''