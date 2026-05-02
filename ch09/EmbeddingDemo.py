import torch
import torch.nn as nn
import torch.optim as optim

# 假设词表大小为 10 (只认识10个字)
# 假设每个词用一个 4维 的向量表示 (Hidden Dimension)
vocab_size = 10
embedding_dim = 4

# 1. 准备数据
# 输入 ID: 1 (假设是 "cat")
input_id = torch.LongTensor([1])
# 目标向量: 假设我们希望 "cat" 的向量最终接近 [1.0, 1.0, 1.0, 1.0]
target_vector = torch.tensor([[1.0, 1.0, 1.0, 1.0]])

# 2. 定义组件
embed = nn.Embedding(vocab_size, embedding_dim)
optimizer = optim.SGD(embed.parameters(), lr=0.1) # 学习率 0.1

print("--- 训练前 ---")
print("Cat 的初始向量:", embed(input_id).detach())

# 3. 训练循环 (模拟一步)
optimizer.zero_grad() # 清空梯度

# 前向传播
output_vector = embed(input_id)

# 计算损失 (MSE Loss: 均方误差)
# 衡量当前向量和目标向量有多大差距
loss = nn.functional.mse_loss(output_vector, target_vector)
print(f"当前 Loss: {loss.item():.4f}")

# 反向传播 (计算梯度)
loss.backward()

# 查看梯度：PyTorch 算出了应该怎么修改这个向量
print("Cat 向量的梯度 (Gradient):", embed.weight.grad[1])

# 更新权重
optimizer.step()

print("\n--- 训练后 ---")
print("Cat 的新向量:", embed(input_id).detach())
print("可以看到，数值发生了变化，向着目标 [1,1,1,1] 靠近了一点点。")