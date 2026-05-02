from sklearn.metrics import mean_squared_error, r2_score
import  numpy as np

# 模拟房价预测结果
y_true_price = np.array([80, 95, 105, 110, 125])
y_pred_price = np.array([78, 98, 102, 115, 123])

# 计算MSE
mse = mean_squared_error(y_true_price, y_pred_price)
# 计算R²
r2 = r2_score(y_true_price, y_pred_price)

print(f"\n房价预测MSE：{mse:.2f}") # 房价预测MSE：10.20
print(f"房价预测R²：{r2:.2f}") # 房价预测R²：0.95