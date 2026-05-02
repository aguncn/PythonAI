# 导入numpy包，简写为np（行业通用别名，大家都这么写）
import numpy as np

# 创建一个2x3的矩阵（AI项目中处理数据的基础操作）
data = np.array([[1,2,3], [4,5,6]])
print("矩阵形状：", data.shape)  # 输出(2,3)，查看矩阵维度
print("矩阵求和：", np.sum(data))  # 输出21，计算所有元素和