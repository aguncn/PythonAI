model_params = (0.001, 64, 10)
# 尝试修改学习率（会报错）
# model_params[0] = 0.01

# 元组存储MNIST数据集信息：(样本数量, 图像高度, 图像宽度, 类别数)
mnist_info = (60000, 28, 28, 10)
print("训练样本数：", mnist_info[0])  # 输出：训练样本数：60000
print("图像尺寸：", (mnist_info[1], mnist_info[2]))  # 输出：图像尺寸：(28, 28)