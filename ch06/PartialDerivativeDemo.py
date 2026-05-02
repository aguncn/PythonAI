import numpy as np
# 定义损失函数：模拟深度学习中的简单误差（y_true是真实值，y_pred是预测值）
def loss_function(w1, w2):
    y_true = 5.0
    y_pred = w1 * 2.0 + w2 * 3.0  # 模拟神经元的线性输出
    return (y_true - y_pred) ** 2  # MSE损失
# 数值方法计算偏导数（深度学习框架的核心原理，简化版）
def partial_derivative(f, x, h=1e-5):
    # 对x求偏导：(f(x+h) - f(x-h))/(2h)，更精准的中心差分
    return (f(x + h) - f(x - h)) / (2 * h)
# 初始参数：模拟神经网络的两个权重
w1, w2 = 0.5, 0.5
# 计算对w1的偏导数（固定w2）
df_dw1 = partial_derivative(lambda x: loss_function(x, w2), w1)
# 计算对w2的偏导数（固定w1）
df_dw2 = partial_derivative(lambda x: loss_function(w1, x), w2)
print(f"w1的偏导数：{df_dw1:.4f}")  # 输出：-10.0000（说明w1需要调大）
print(f"w2的偏导数：{df_dw2:.4f}")  # 输出：-15.0000（说明w2需要调大）
