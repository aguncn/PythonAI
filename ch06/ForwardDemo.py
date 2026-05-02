import numpy as np
# 两层网络：输入x → 隐藏层h → 输出y
def forward(x, w1, w2):
    h = np.dot(w1, x)  # 隐藏层（无激活函数，简化版）
    y = np.dot(w2, h)  # 输出层
    return h, y
# 真实值和输入
y_true = 10.0
x = np.array([2.0, 3.0])  # 输入向量
# 初始权重
w1 = np.array([[0.5, 0.3], [0.2, 0.4]])  # 隐藏层权重（2x2）
w2 = np.array([0.6, 0.8])  # 输出层权重（1x2）
# 前向传播
h, y_pred = forward(x, w1, w2)
# 损失
loss = (y_true - y_pred) ** 2
# 链式法则计算梯度：从输出层往回传
# 1. 输出层梯度：d(loss)/d(y_pred)
d_loss_dy = 2 * (y_pred - y_true)
# 2. 输出层权重梯度：d(loss)/d(w2) = d(loss)/d(y_pred) * d(y_pred)/d(w2)
d_loss_dw2 = d_loss_dy * h
# 3. 隐藏层梯度：d(loss)/d(h) = d(loss)/d(y_pred) * d(y_pred)/d(h)
d_loss_dh = d_loss_dy * w2
# 4. 输入层权重梯度：d(loss)/d(w1) = d(loss)/d(h) * d(h)/d(w1)
d_loss_dw1 = np.outer(d_loss_dh, x)
print(f"输出层权重梯度w2：{d_loss_dw2}") # 输出层权重梯度w2：[-28.804 -24.256]
print(f"输入层权重梯度w1：\n{d_loss_dw1}")
'''
输入层权重梯度w1：
[[-18.192 -27.288]
 [-24.256 -36.384]]
'''