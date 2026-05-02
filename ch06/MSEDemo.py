import numpy as np

# 定义MSE损失函数（适配任意数量的样本）
def mse_loss(y_true, y_pred):
    """
    计算均方误差（MSE）
    参数：
    y_true: 真实值数组，比如[100, 120, 90, 150, 80]（单位：万元）
    y_pred: 预测值数组，和y_true维度一致
    返回：
    mse_value: MSE损失值
    """
    # 第一步：计算每个样本的误差
    errors = y_true - y_pred
    # 第二步：误差平方（放大惩罚）
    squared_errors = errors ** 2
    # 第三步：求平均值（整体损失）
    mse_value = np.mean(squared_errors)
    return mse_value

# 测试数据：5套房子的真实房价和模型预测房价
true_house_prices = np.array([100, 120, 90, 150, 80])
pred_house_prices = np.array([95, 125, 88, 155, 85])

# 计算MSE
loss = mse_loss(true_house_prices, pred_house_prices)
print(f"房价预测的MSE损失值：{loss:.2f}") # 房价预测的MSE损失值：20.80