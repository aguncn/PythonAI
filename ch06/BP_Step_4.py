import numpy as np

# 复用之前的函数（激活、前向传播、损失函数）
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def relu(x):
    return np.maximum(0, x)
def forward_propagation(inputs, W1, b1, W2, b2):
    input_layer = inputs
    hidden_sum = np.dot(input_layer, W1) + b1
    hidden_layer = relu(hidden_sum)
    output_sum = np.dot(hidden_layer, W2) + b2
    output_layer = sigmoid(output_sum)
    cache = {"input": input_layer, "hidden_sum": hidden_sum, "hidden": hidden_layer}
    return output_layer, cache
def binary_cross_entropy(y_true, y_pred):
    eps = 1e-10
    y_pred = np.clip(y_pred, eps, 1-eps)
    return -np.mean(y_true*np.log(y_pred) + (1-y_true)*np.log(1-y_pred))

# 初始化参数（和之前一致，保证衔接）
W1 = np.array([[0.8, 0.4, 0.3], [0.2, 0.9, 0.5]])  # 隐藏层权重
b1 = np.array([0.1, 0.2, 0.3])                    # 隐藏层偏置
W2 = np.array([[0.6], [0.7], [0.8]])               # 输出层权重
b2 = np.array([0.1])                               # 输出层偏置
X = np.array([0.8, 0.5])                           # 输入（猫的特征）
y_true = np.array([1.0])                           # 真实标签（是猫）

# 学习率（关键参数）
learning_rate = 0.01

# 1. 前向传播
y_pred, cache = forward_propagation(X, W1, b1, W2, b2)
# 2. 算损失
loss = binary_cross_entropy(y_true, y_pred)
print(f"更新前损失：{loss:.4f}") # 更新前损失：0.1374

# 3. 算梯度（复用之前的梯度计算逻辑）
output_error = y_pred - y_true
# 输出层梯度
W2_grad = np.dot(cache["hidden"].reshape(-1,1), output_error.reshape(1,-1))
b2_grad = output_error
# 隐藏层梯度
hidden_error = np.dot(output_error, W2.T) * (cache["hidden_sum"]>0).astype(float)
W1_grad = np.dot(cache["input"].reshape(-1,1), hidden_error.reshape(1,-1))
b1_grad = hidden_error

# 4. 更新参数（核心步骤）
W1_new = W1 - learning_rate * W1_grad
b1_new = b1 - learning_rate * b1_grad
W2_new = W2 - learning_rate * W2_grad
b2_new = b2 - learning_rate * b2_grad

# 验证更新后效果
y_pred_new, _ = forward_propagation(X, W1_new, b1_new, W2_new, b2_new)
loss_new = binary_cross_entropy(y_true, y_pred_new)
print(f"更新后损失：{loss_new:.4f}") # 更新后损失：0.1364
print(f"输出层权重更新前：\n{W2.round(4)}\n更新后：\n{W2_new.round(4)}")
'''
输出层权重更新前：
[[0.6]
 [0.7]
 [0.8]]
更新后：
[[0.6011]
 [0.7012]
 [0.801 ]]
'''