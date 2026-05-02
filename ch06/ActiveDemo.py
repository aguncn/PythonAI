import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
# 设置字体路径
plt.rcParams['font.sans-serif'] = ['SimHei']  # 例如使用SimHei字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 定义三种激活函数
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def relu(x):
    return np.maximum(0, x)

def tanh(x):
    return np.tanh(x)

# 生成x轴数据（-10到10），覆盖激活函数的主要输入范围
x = np.linspace(-10, 10, 200)
# 计算各函数的y值
y_sigmoid = sigmoid(x)
y_relu = relu(x)
y_tanh = tanh(x)

# 画图
plt.figure(figsize=(15, 5))

# 子图1：Sigmoid
plt.subplot(1, 3, 1)
plt.plot(x, y_sigmoid, color='#E74C3C', linewidth=2, label='Sigmoid')
plt.title('Sigmoid函数', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()
plt.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)  # 二分类分界点
plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

# 子图2：ReLU
plt.subplot(1, 3, 2)
plt.plot(x, y_relu, color='#2ECC71', linewidth=2, label='ReLU')
plt.title('ReLU函数', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()
plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)  # 正负分界

# 子图3：Tanh
plt.subplot(1, 3, 3)
plt.plot(x, y_tanh, color='#3498DB', linewidth=2, label='Tanh')
plt.title('Tanh函数', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()
plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)  # 均值线
plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()