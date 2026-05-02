import numpy as np

# 定义二分类交叉熵损失函数（避免log(0)报错，加微小值epsilon）
def binary_cross_entropy(y_true, y_pred, epsilon=1e-10):
    """
    计算二分类交叉熵损失
    参数：
    y_true: 真实标签数组（0或1），比如[1, 0, 1, 0, 1]（1=是猫，0=不是）
    y_pred: 预测概率数组（0-1），和y_true维度一致
    epsilon: 微小值，避免log(0)导致的数值错误
    返回：
    bce_value: 二分类交叉熵损失值
    """
    # 第一步：防止log(0)，把预测值限制在[epsilon, 1-epsilon]
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    # 第二步：计算交叉熵项
    term1 = y_true * np.log(y_pred)
    term2 = (1 - y_true) * np.log(1 - y_pred)
    # 第三步：求平均并加负号（让损失为正）
    bce_value = -np.mean(term1 + term2)
    return bce_value

# 测试数据：5张图片的真实标签和预测概率
true_cat_labels = np.array([1, 0, 1, 0, 1])  # 1=猫，0=非猫
pred_cat_probs = np.array([0.9, 0.1, 0.8, 0.2, 0.95])  # 预测概率

# 计算交叉熵损失
bce_loss = binary_cross_entropy(true_cat_labels, pred_cat_probs)
print(f"猫图片识别的交叉熵损失值：{bce_loss:.4f}") # 猫图片识别的交叉熵损失值：0.1417