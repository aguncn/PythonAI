import numpy as np


class Neuron:
    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def feedforward(self, inputs):
        # 1. 加权求和： Dot Product (点积)
        # 这里的 np.dot 对应表格中的 Σ(w * x)
        total = np.dot(self.weights, inputs) + self.bias

        # 2. 激活：这里暂时用简单的 Sigmoid 函数
        return self._sigmoid(total)

    def _sigmoid(self, x):
        # 将任意实数压缩到 (0, 1) 之间
        return 1 / (1 + np.exp(-x))


# 设定权重：假设有两个输入，权重分别为 0.5 和 1.0
weights = np.array([0.5, 1.0])
bias = 0.5  # 偏置

n = Neuron(weights, bias)

# 输入数据：比如 [2, 3]
x = np.array([2, 3])

# 神经元思考的结果
output = n.feedforward(x)
print(f"神经元输出: {output:.4f}") # 神经元输出: 0.9890