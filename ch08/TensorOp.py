import torch

# 1. 张量创建（常用方式）
tensor_zeros = torch.zeros(3, 3)  # 全0张量，模拟初始参数
tensor_ones = torch.ones(3, 3)    # 全1张量，模拟偏置项
tensor_rand = torch.rand(3, 3)    # 0-1随机张量，模拟初始化权重
tensor_arange = torch.arange(0, 9).reshape(3, 3)  # 序列张量，模拟Token索引
print("全0张量：\n", tensor_zeros)
print("序列张量（重塑后）：\n", tensor_arange)

# 2. 维度变换（大模型核心操作）
x = torch.randn(2, 4)  # 2行4列
# 重塑维度（reshape）：2×4 → 4×2
x_reshaped = x.reshape(4, 2)
print("原张量shape：", x.shape, "重塑后：", x_reshaped.shape)
# 维度置换（permute）：模拟大模型中“批次×序列”→“序列×批次”的变换
x_permuted = x.permute(1, 0)  # 交换第0和第1维度
print("置换后shape：", x_permuted.shape)
# 压缩维度（squeeze）：去掉长度为1的维度（比如[2,1,4]→[2,4]）
x_squeezed = torch.randn(2, 1, 4).squeeze(1)
print("压缩后shape：", x_squeezed.shape)

# 3. 索引切片（提取部分数据）
y = torch.arange(10).reshape(2, 5)
print("原张量：\n", y)
print("取第0行：", y[0])  # 按行索引
print("取所有行的第2列：", y[:, 2])  # 按列切片
print("取第1行前3个元素：", y[1, :3])  # 范围切片

# 4. 广播机制（不同维度张量运算）
a = torch.ones(3, 3)
b = torch.tensor([1, 2, 3])  # 1维张量
c = a + b  # b自动扩展为3行3列，每行都是[1,2,3]
print("广播运算结果：\n", c)