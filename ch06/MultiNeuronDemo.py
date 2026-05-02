import numpy as np

# 定义三层神经网络（简化版猫图片识别）
def cat_recognize_nn(inputs):
    """
    inputs: 图片的两个特征（耳朵长度、脸的圆形度）
    返回：输入层、隐藏层、输出层的数值
    """
    # 1. 输入层：2个神经元（耳朵长度、脸的圆形度）
    input_layer = inputs

    # 2. 隐藏层：3个神经元，权重(2×3)，偏置(3)
    hidden_weights = np.array([[0.8, 0.4, 0.3], [0.2, 0.9, 0.5]])
    hidden_bias = np.array([0.1, 0.2, 0.3])
    # 隐藏层计算：加权求和+偏置
    hidden_sum = np.dot(input_layer, hidden_weights) + hidden_bias
    # 隐藏层激活（先用ReLU，后面讲）
    hidden_layer = np.maximum(0, hidden_sum)  # ReLU：小于0输出0，大于0保留

    # 3. 输出层：1个神经元，权重(3×1)，偏置(1)
    output_weights = np.array([[0.6], [0.7], [0.8]])
    output_bias = np.array([0.1])
    # 输出层计算
    output_sum = np.dot(hidden_layer, output_weights) + output_bias
    # 输出层激活（二分类用Sigmoid，输出0-1概率）
    output_layer = 1 / (1 + np.exp(-output_sum))  # Sigmoid函数

    return input_layer, hidden_layer, output_layer


# 测试：输入（耳朵长度0.8，脸圆形度0.5）——猫的特征
cat_features = np.array([0.8, 0.5])
input_layer, hidden_layer, output_layer = cat_recognize_nn(cat_features)

print(f"输入层（猫的特征）：{input_layer}") # 输入层（猫的特征）：[0.8 0.5]
print(f"隐藏层（提取的复杂特征）：{hidden_layer.round(2)}") # 隐藏层（提取的复杂特征）：[0.84 0.97 0.79]
print(f"输出层（是猫的概率）：{output_layer.round(2)}") # 输出层（是猫的概率）：[0.87]