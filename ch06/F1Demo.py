from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np

# 模拟预测结果
y_true = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0])  # 1=猫，0=非猫（均衡数据）
y_pred = np.array([1, 0, 0, 0, 1, 1, 1, 0, 1, 0])  # 有2个错误预测

# 计算准确率
acc = accuracy_score(y_true, y_pred)
# 计算F1分数
f1 = f1_score(y_true, y_pred)

print(f"准确率：{acc:.2f}") # 准确率：0.80
print(f"F1分数：{f1:.2f}") # F1分数：0.80
# 详细报告
print("\n分类报告：")
print(classification_report(y_true, y_pred))
'''
分类报告：
              precision    recall  f1-score   support

           0       0.80      0.80      0.80         5
           1       0.80      0.80      0.80         5

    accuracy                           0.80        10
   macro avg       0.80      0.80      0.80        10
weighted avg       0.80      0.80      0.80        10
'''