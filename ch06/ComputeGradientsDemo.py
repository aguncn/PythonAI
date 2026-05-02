import numpy as np
# 复用前面的前向传播和梯度计算函数
def forward(x, w1, w2):
    h = np.dot(w1, x)
    y = np.dot(w2, h)
    return h, y
def compute_gradients(x, y_true, w1, w2):
    h, y_pred = forward(x, w1, w2)
    d_loss_dy = 2 * (y_pred - y_true)
    d_loss_dw2 = d_loss_dy * h
    d_loss_dh = d_loss_dy * w2
    d_loss_dw1 = np.outer(d_loss_dh, x)
    return d_loss_dw1, d_loss_dw2, (y_pred - y_true) ** 2
# 初始化参数和超参数
x = np.array([2.0, 3.9])
y_true = 10.2
w1 = np.random.randn(2, 2)  # 随机初始化权重
w2 = np.random.randn(2)
learning_rate = 0.01  # 学习率：每一步走多远
epochs = 50  # 迭代次数：走多少步
# 梯度下降迭代
for i in range(epochs):
    dw1, dw2, loss = compute_gradients(x, y_true, w1, w2)
    # 沿梯度反方向更新参数：w = w - lr * dw
    w1 -= learning_rate * dw1
    w2 -= learning_rate * dw2
    # 每10次迭代打印一次损失
    if (i + 1) % 10 == 0:
        print(f"第{i+1}次迭代，损失：{loss:.4f}")