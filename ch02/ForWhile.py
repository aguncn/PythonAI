# 假设有10个样本的点击次数列表
click_counts = [12, 8, 25, 5, 18, 3, 10, 15, 20, 7]

# for循环遍历每个样本，计算点击频率（假设总访问次数是100）
click_rates = []
for count in click_counts:
    rate = count / 100  # 计算频率
    click_rates.append(rate)  # 存结果

print(click_rates)
# 输出：[0.12, 0.08, 0.25, 0.05, 0.18, 0.03, 0.1, 0.15, 0.2, 0.07]

# 模型初始损失值
loss = 0.05

# while循环：损失值>0.01就继续训练
while loss > 0.01:
    # 模拟训练：每次损失值减少0.005
    loss -= 0.005
    print(f"当前损失值：{loss}")

print("训练完成！")

# 模拟包含异常值的样本数据（-1是异常值）
sample_data = [0.2, 0.5, -1, 0.8, 0.3, -1, 0.6]

for data in sample_data:
    if data == -1:  # 遇到异常值，直接终止循环
        print("发现异常值，终止处理！")
        break
    elif data < 0.3:  # 遇到小于0.3的无效样本，跳过
        continue
    print(f"有效数据：{data}")