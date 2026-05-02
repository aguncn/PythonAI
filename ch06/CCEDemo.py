import numpy as np

# 定义多分类交叉熵损失函数
def categorical_cross_entropy(y_true, y_pred, epsilon=1e-10):
    """
    计算多分类交叉熵损失
    参数：
    y_true: 独热编码的真实标签数组，形状=(样本数, 类别数)
    y_pred: 预测概率数组，形状和y_true一致（每行和为1）
    epsilon: 避免log(0)的微小值
    返回：
    cce_value: 多分类交叉熵损失值
    """
    # 防止log(0)
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    # 计算每个样本的交叉熵
    sample_losses = -np.sum(y_true * np.log(y_pred), axis=1)
    # 求所有样本的平均损失
    cce_value = np.mean(sample_losses)
    return cce_value

# 测试数据：3个手写数字样本（真实数字：5, 0, 7）
# 独热编码（10类）：5=[0,0,0,0,0,1,0,0,0,0]，
# 0=[1,0,0,0,0,0,0,0,0,0]，
# 7=[0,0,0,0,0,0,0,1,0,0]
true_digits = np.array([
    [0,0,0,0,0,1,0,0,0,0],  # 数字5
    [1,0,0,0,0,0,0,0,0,0],  # 数字0
    [0,0,0,0,0,0,0,1,0,0]   # 数字7
])

# 模型预测概率（每行和为1）
pred_digits = np.array([
    [0.01,0.01,0.01,0.01,0.01,0.92,0.01,0.01,0.01,0.01],  # 预测5（概率0.92）
    [0.88,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02,0.02],  # 预测0（概率0.88）
    [0.01,0.01,0.01,0.01,0.01,0.01,0.01,0.91,0.01,0.01]   # 预测7（概率0.91）
])

# 计算多分类交叉熵损失
cce_loss = categorical_cross_entropy(true_digits, pred_digits)
print(f"手写数字识别的多分类交叉熵损失值：{cce_loss:.4f}")
# 手写数字识别的多分类交叉熵损失值：0.1018