import numpy as np

def relu(x):
    return np.maximum(0, x)

# 定义Leaky ReLU
def leaky_relu(x, alpha=0.01):
    return np.maximum(alpha * x, x)

# 测试：输入为负的情况
x = np.array([-5, -3, 0, 2, 4])
y_leaky = leaky_relu(x)
y_普通relu = relu(x)

print(f"输入：{x}") # 输入：[-5 -3  0  2  4]
print(f"普通ReLU输出：{y_普通relu}") # 普通ReLU输出：[0 0 0 2 4]
print(f"Leaky ReLU输出：{y_leaky}") # Leaky ReLU输出：[-0.05 -0.03 0. 2. 4.]