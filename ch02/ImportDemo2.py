# 从sklearn的metrics模块中，只导入accuracy_score函数
from sklearn.metrics import accuracy_score

# 模拟模型预测结果和真实标签（AI评估的基础数据）
y_pred = [0,1,0,1,1]  # 模型预测的类别
y_true = [0,1,1,1,0]  # 数据的真实类别

# 计算准确率：正确预测的数量/总数量
acc = accuracy_score(y_true, y_pred)
print("准确率：", acc)  # 输出0.6，即60%的预测正确