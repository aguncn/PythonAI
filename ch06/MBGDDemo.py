import numpy as np

# 定义MSE损失和梯度计算
def mse_loss_batch(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# 小批量梯度下降：每次选batch_size个样本
def gradient_minibatch(X_batch, y_true_batch, W, b):
    """
    X_batch: 小批量样本（batch_size×2）
    y_true_batch: 小批量真实值（batch_size×1）
    """
    batch_size = len(X_batch)
    y_pred_batch = np.dot(X_batch, W) + b
    error_batch = y_pred_batch - y_true_batch
    # 批次内梯度平均
    W_grad = (2 / batch_size) * np.dot(X_batch.T, error_batch)
    b_grad = (2 / batch_size) * np.sum(error_batch)
    return W_grad, b_grad


# 复用训练数据
X = np.array([[1.2, 1], [1.5, 2], [0.9, 1], [2.0, 2], [0.8, 1]])
y_true = np.array([[100], [120], [90], [150], [80]])

# 初始化参数
W = np.array([[50.0], [10.0]])
b = np.array([20.0])
learning_rate = 0.01
epochs = 100
batch_size = 2  # 批次大小=2（新手通用选择：32/64/128）

# 小批量梯度下降训练
for epoch in range(epochs):
    # 打乱样本顺序（避免每次批次相同，提高泛化能力）
    shuffle_idx = np.random.permutation(len(X))
    X_shuffled = X[shuffle_idx]
    y_shuffled = y_true[shuffle_idx]

    # 按批次遍历所有样本
    for i in range(0, len(X), batch_size):
        # 取当前批次
        X_batch = X_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]
        # 算梯度
        W_grad, b_grad = gradient_minibatch(X_batch, y_batch, W, b)
        # 更新参数
        W = W - learning_rate * W_grad
        b = b - learning_rate * b_grad

    # 每20轮打印损失
    if (epoch + 1) % 20 == 0:
        y_pred = np.dot(X, W) + b
        loss = mse_loss_batch(y_true, y_pred)
        print(f"第{epoch + 1}轮损失：{loss:.2f}")

'''
第20轮损失：21.99
第40轮损失：18.97
第60轮损失：16.60
第80轮损失：14.59
第100轮损失：13.19
'''