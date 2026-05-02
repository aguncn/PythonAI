# 规则编程：判断高价值用户
import pandas as pd

# 读取用户数据
user_data = pd.read_csv("user_data.csv")

# 定义高价值用户规则（硬编码阈值）
def is_high_value(user):
    if user["3month_spend"] >= 5000 and user["monthly_login"] >= 10:
        return True
    elif user["3month_spend"] >= 3000 and user["member_level"] >= 3:
        return True
    else:
        return False

# 批量判断并添加标签
user_data["is_high_value"] = user_data.apply(is_high_value, axis=1)

# 输出结果
print(user_data[["user_id", "is_high_value"]].head())
'''
   user_id  is_high_value
0        1           True
1        2           True
2        3          False
3        4           True
4        5          False
'''