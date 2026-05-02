import numpy as np


# 定义激活函数（先补全，保证代码可独立运行）
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def relu(x):
    return np.maximum(0, x)


def tanh(x):
    return np.tanh(x)

def gradient_vanish_simple(activation, layers=10):
    x = 2.0  # 直接用浮点数，不是数组
    grad = 1.0  # 初始梯度
    for i in range(layers):
        if activation == 'sigmoid':
            sig = 1/(1+np.exp(-x))
            grad *= sig * (1 - sig)
        elif activation == 'relu':
            grad *= 1 if x > 0 else 0
        elif activation == 'tanh':
            t = np.tanh(x)
            grad *= 1 - t**2
        x = x * 1.5
    print(f"{activation}（极简版）经过{layers}层后的梯度：{grad:.10f}")

# 测试极简版
print("\n极简版梯度传递结果：")
gradient_vanish_simple('sigmoid') # sigmoid（极简版）经过10层后的梯度：0.0000000000
gradient_vanish_simple('relu') # relu（极简版）经过10层后的梯度：1.0000000000
gradient_vanish_simple('tanh') # tanh（极简版）经过10层后的梯度：0.0000000000