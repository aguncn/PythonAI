import numpy as np

# 定义MSE损失和梯度计算（批量版）
def mse_loss_batch(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

def gradient_batch(X, y_true, W, b):
    """
    批量梯度计算：用所有样本算平均梯度
    X: 特征矩阵（样本数×特征数），比如5套房子的面积、户型（5×2）
    y_true: 真实房价（5×1）
    W: 权重（2×1）
    b: 偏置（1×1）
    """
    n = len(X)
    y_pred = np.dot(X, W) + b  # 批量预测
    error = y_pred - y_true
    # 批量梯度（所有样本梯度的平均）
    W_grad = (2/n) * np.dot(X.T, error)
    b_grad = (2/n) * np.sum(error)
    return W_grad, b_grad

# 训练数据：5套房子（特征：面积/100㎡，户型：1=两室，2=三室）
X = np.array([[1.2, 1], [1.5, 2], [0.9, 1], [2.0, 2], [0.8, 1]])  # 5×2
y_true = np.array([[100], [120], [90], [150], [80]])  # 5×1（房价万元）

# 初始化参数
W = np.array([[50.0], [10.0]])  # 权重（面积权重50，户型权重10）
b = np.array([20.0])            # 偏置20
learning_rate = 0.01
epochs = 100  # 训练轮数（全量样本算100次梯度）

# 批量梯度下降训练
for epoch in range(epochs):
    # 算梯度（用所有5个样本）
    W_grad, b_grad = gradient_batch(X, y_true, W, b)
    # 更新参数
    W = W - learning_rate * W_grad
    b = b - learning_rate * b_grad
    # 每20轮打印一次损失
    if (epoch+1) % 20 == 0:
        y_pred = np.dot(X, W) + b
        loss = mse_loss_batch(y_true, y_pred)
        print(f"第{epoch+1}轮损失：{loss:.2f}")
'''
第20轮损失：25.51
第40轮损失：23.03
第60轮损失：21.92
第80轮损失：20.89
第100轮损失：19.94
'''