import torch

# 创建一个2行3列的随机张量（模拟大模型的输入数据）
x = torch.randn(2, 3)
print("张量本身：\n", x)
print("shape（维度）：", x.shape)  # 输出torch.Size([2, 3])，对应2行3列
print("dtype（数据类型）：", x.dtype)  # 输出torch.float32，默认训练用浮点型
print("device（存储设备）：", x.device)  # 输出cpu，默认在CPU上

# 把张量移到GPU（如果有）
if torch.cuda.is_available():
    x = x.to("cuda:0")
    print("移到GPU后的device：", x.device)  # 输出cuda:0