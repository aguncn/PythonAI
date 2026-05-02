import numpy as np

# 定义Softmax激活函数（适配任意类别数）
def softmax(z):
    """
    计算Softmax激活值
    参数：
    z: 输出层原始数值数组，形状=(类别数,) 或 (样本数, 类别数)
    返回：
    softmax_values: 概率分布数组，每行和为1
    """
    # 技巧：减去z的最大值，避免指数爆炸（e^1000会超出浮点数范围）
    z_shifted = z - np.max(z, axis=-1, keepdims=True)
    # 第一步：计算每个值的指数
    exp_z = np.exp(z_shifted)
    # 第二步：归一化（除以总和）
    softmax_values = exp_z / np.sum(exp_z, axis=-1, keepdims=True)
    return softmax_values

# 测试1：单个样本（手写数字，10个类别）
# 输出层原始数值（假设数字5的输出值最高）
z_digit = np.array([1.2, 0.8, 0.5, 0.3, 0.9, 4.5, 0.7, 1.1, 0.6, 0.4])
# 计算Softmax概率
prob_digit = softmax(z_digit)
# 打印结果（保留3位小数）
print("手写数字预测概率：")
for i, prob in enumerate(prob_digit):
    print(f"数字{i}：{prob:.3f}")
print(f"概率总和：{np.sum(prob_digit):.3f}")  # 验证和为1

# 测试2：多个样本（2个手写数字样本）
z_two_samples = np.array([
    [1.2, 0.8, 0.5, 0.3, 0.9, 4.5, 0.7, 1.1, 0.6, 0.4],  # 样本1：数字5
    [5.1, 0.2, 0.1, 0.3, 0.8, 1.0, 0.7, 0.9, 0.4, 0.6]   # 样本2：数字0
])
prob_two_samples = softmax(z_two_samples)
print("\n两个样本的概率分布：")
print(f"样本1（数字5）概率最高：{np.argmax(prob_two_samples[0])}")
print(f"样本2（数字0）概率最高：{np.argmax(prob_two_samples[1])}")