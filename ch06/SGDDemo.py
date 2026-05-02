import numpy as np

# 定义MSE损失和梯度计算
def mse_loss_batch(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# 随机梯度下降：每次选1个样本算梯度
def gradient_stochastic(X_i, y_true_i, W, b):
    """
    X_i: 单个样本特征（1×2）
    y_true_i: 单个样本真实值（1×1）
    """
    y_pred_i = np.dot(X_i, W) + b
    error_i = y_pred_i - y_true_i
    # 单个样本的梯度（不用除以n）
    W_grad = 2 * np.dot(X_i.T, error_i)
    b_grad = 2 * error_i
    return W_grad, b_grad

# 复用之前的训练数据
X = np.array([[1.2, 1], [1.5, 2], [0.9, 1], [2.0, 2], [0.8, 1]])
y_true = np.array([[100], [120], [90], [150], [80]])

# 初始化参数（和批量版一致）
W = np.array([[50.0], [10.0]])
b = np.array([20.0])
learning_rate = 0.01
epochs = 100  # 训练轮数（每次轮选1个样本）

# 随机梯度下降训练
for epoch in range(epochs):
    # 随机选1个样本（索引0-4）
    idx = np.random.randint(0, len(X))
    X_i = X[idx:idx+1]  # 单个样本（1×2）
    y_true_i = y_true[idx:idx+1]
    # 算梯度（只用水选的样本）
    W_grad, b_grad = gradient_stochastic(X_i, y_true_i, W, b)
    # 更新参数
    W = W - learning_rate * W_grad
    b = b - learning_rate * b_grad
    # 每20轮打印一次损失（用全量样本算损失，方便对比）
    if (epoch+1) % 20 == 0:
        y_pred = np.dot(X, W) + b
        loss = mse_loss_batch(y_true, y_pred)
        print(f"第{epoch+1}轮损失：{loss:.2f}")
'''
第20轮损失：25.77
第40轮损失：23.39
第60轮损失：22.83
第80轮损失：21.10
第100轮损失：23.70
'''