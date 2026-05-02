import numpy as np


# 定义激活函数（复用6.3节）
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


# 三层神经网络（前向传播，记录中间值）
def forward_propagation(inputs, hidden_weights, hidden_bias, output_weights, output_bias):
    """
    前向传播并记录中间值
    返回：中间值字典（方便反向传播调用）
    """
    # 输入层
    input_layer = inputs
    # 隐藏层计算
    hidden_sum = np.dot(input_layer, hidden_weights) + hidden_bias
    hidden_layer = relu(hidden_sum)
    # 输出层计算
    output_sum = np.dot(hidden_layer, output_weights) + output_bias
    output_layer = sigmoid(output_sum)

    # 记录所有中间值
    cache = {
        "input_layer": input_layer,
        "hidden_sum": hidden_sum,
        "hidden_layer": hidden_layer,
        "output_sum": output_sum,
        "output_layer": output_layer
    }
    return output_layer, cache


# 初始化参数（猫图片识别）
# 输入层2个特征（耳朵长度、脸圆形度），隐藏层3个神经元，输出层1个（是猫的概率）
hidden_weights = np.array([[0.8, 0.4, 0.3], [0.2, 0.9, 0.5]])
hidden_bias = np.array([0.1, 0.2, 0.3])
output_weights = np.array([[0.6], [0.7], [0.8]])
output_bias = np.array([0.1])

# 测试输入（猫的特征）
cat_input = np.array([0.8, 0.5])
# 前向传播
pred_prob, cache = forward_propagation(cat_input, hidden_weights, hidden_bias, output_weights, output_bias)
print(f"预测是猫的概率：{pred_prob[0]:.4f}") # 预测是猫的概率：0.8716
print(f"隐藏层输出：{cache['hidden_layer']}") # 隐藏层输出：[0.84 0.97 0.79]

# 真实标签（是猫，标签=1）
y_true = np.array([1.0])
# 计算输出层误差
output_error = pred_prob - y_true
print(f"输出层误差：{output_error[0]:.4f}")

# 计算输出层权重和偏置的梯度
# 输出层权重梯度 = 隐藏层输出 × 输出层误差
output_weights_grad = np.dot(cache['hidden_layer'].reshape(-1, 1), output_error.reshape(1, -1))
# 输出层偏置梯度 = 输出层误差（偏置的导数是1）
output_bias_grad = output_error

# 计算隐藏层误差（ReLU激活，导数是1 if x>0 else 0）
hidden_error = np.dot(output_error, output_weights.T) * (cache['hidden_sum'] > 0).astype(float)
# 计算隐藏层权重和偏置的梯度
hidden_weights_grad = np.dot(cache['input_layer'].reshape(-1, 1), hidden_error.reshape(1, -1))
hidden_bias_grad = hidden_error

# 打印梯度
print(f"输出层权重梯度：\n{output_weights_grad.round(4)}")
'''
输出层权重梯度：
[[-0.1079]
 [-0.1246]
 [-0.1015]]
'''
print(f"隐藏层权重梯度：\n{hidden_weights_grad.round(4)}")
'''
[[-0.0616 -0.0719 -0.0822]
 [-0.0385 -0.0449 -0.0514]]
'''