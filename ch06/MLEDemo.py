import numpy as np
# 生成带噪声的正态分布数据（模拟真实观测数据）
true_mean = 5.0  # 真实期望
true_var = 2.0   # 真实方差
data = np.random.normal(loc=true_mean, scale=np.sqrt(true_var), size=1000)
# 最大似然估计求解正态分布的期望和方差
# 正态分布的似然估计：期望=样本均值，方差=样本方差（无偏估计）
mle_mean = np.mean(data)
mle_var = np.var(data, ddof=1)  # ddof=1表示无偏估计（除以n-1而非n）
print(f"真实期望：{true_mean}，估计期望：{mle_mean:.2f}") # 真实期望：5.0，估计期望：4.98
print(f"真实方差：{true_var}，估计方差：{mle_var:.2f}") # 真实方差：2.0，估计方差：1.99