import torch
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# 1. 张量创建（PyTorch核心功能）
x = torch.tensor([[1, 2], [3, 4]])
print("创建的张量：\n", x)

# 2. 矩阵乘法（深度学习基础运算）
y = torch.tensor([[5, 6], [7, 8]])
z = torch.matmul(x, y)
print("矩阵乘法结果：\n", z)

# 3. GPU可用性检测（关键优化点）
if torch.cuda.is_available():
    print("GPU可用！当前GPU：", torch.cuda.get_device_name(0))
    # 把张量移到GPU上（体验硬件加速）
    x_gpu = x.to("cuda")
    print("GPU上的张量：\n", x_gpu)
else:
    print("暂未检测到GPU，将使用CPU运行")

# 4. numpy与pandas联动（数据处理基础）
# numpy数组转pandas DataFrame
arr = np.array([[1, "春眠不觉晓"], [2, "处处闻啼鸟"]])
df = pd.DataFrame(arr, columns=["序号", "诗句"])
print("pandas数据框：\n", df)

# 5. tqdm进度条演示（训练可视化）
for i in tqdm(range(100), desc="进度条演示"):
    pass  # 模拟训练循环