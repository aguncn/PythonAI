# 存储单个样本的信息，key是特征名称，value是特征值
sample = {
    "user_id": 1001,
    "age": 25,
    "gender": "male",
    "click_count": 12,
    "purchase_amount": 399.9,
    "score": 0.78  # 模型预测的购买概率
}
# 直接通过key查询value，像查字典一样方便
print("用户年龄：", sample["age"])  # 输出：用户年龄：25
print("购买概率：", sample["score"])  # 输出：购买概率：0.78

# 存储模型参数配置，key是参数名称，value是参数值
model_config = {
    "learning_rate": 0.001,
    "batch_size": 64,
    "epochs": 10,
    "optimizer": "adam",
    "loss_function": "cross_entropy"
}
# 修改学习率（字典支持修改value）
model_config["learning_rate"] = 0.0005
print("修改后的学习率：", model_config["learning_rate"])  # 输出：修改后的学习率：0.0005

# 获取所有特征名称（key）
feature_names = sample.keys()
print("特征名称：", list(feature_names))  # 输出：特征名称：['user_id', 'age', 'gender', 'click_count', 'purchase_amount', 'score']
# 获取所有特征值（value）
feature_values = sample.values()
print("特征值：", list(feature_values))  # 输出：特征值：[1001, 25, 'male', 12, 399.9, 0.78]
# 遍历所有键值对，像翻阅档案一样逐个查看
for key, value in sample.items():
    print(f"{key}: {value}")

# 嵌套字典存储深度学习模型的多层参数
model_params = {
    "conv1": {"filters": 32, "kernel_size": (3, 3), "activation": "relu"},
    "conv2": {"filters": 64, "kernel_size": (3, 3), "activation": "relu"},
    "dense1": {"units": 128, "activation": "relu"},
    "dense2": {"units": 10, "activation": "softmax"}
}
# 访问conv2层的过滤器数量
print("conv2层过滤器数量：", model_params["conv2"]["filters"])  # 输出：conv2层过滤器数量：64