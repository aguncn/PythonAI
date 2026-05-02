import numpy as np
import matplotlib.pyplot as plt

# 生成 x 值
x = np.linspace(-10, 10, 400)

# 计算 Sigmoid 值
y = 1 / (1 + np.exp(-x))

# 绘制 Sigmoid 曲线
plt.plot(x, y, label="Sigmoid(x)", color="blue")
plt.title("Sigmoid Activation Function")
plt.xlabel("x")
plt.ylabel("Sigmoid(x)")
plt.grid(True)
plt.axhline(0, color='black',linewidth=0.5)
plt.axvline(0, color='black',linewidth=0.5)
plt.legend()
plt.show()