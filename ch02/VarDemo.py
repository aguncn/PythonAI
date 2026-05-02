# 定义整数变量：训练样本数量，用“用途+类型”命名，清晰明了
train_sample_num = 5000
# 定义浮点数变量：模型准确率，带小数点体现精度
model_accuracy = 0.895
# 定义字符串变量：文本数据，存储用户评论
user_comment = "这个AI推荐的商品很合我意"
# 定义布尔值变量：判断模型是否达标（准确率>0.85为达标）
is_model_ok = model_accuracy > 0.85

print(train_sample_num)  # 输出：5000（int类型）
print(model_accuracy)    # 输出：0.895（float类型）
print(user_comment)      # 输出：这个AI推荐的商品很合我意（str类型）
print(is_model_ok)       # 输出：True（bool类型）