# 原始用户ID列表，包含重复值
raw_ids = [1001, 1002, 1003, 1002, 1001, 1004]
# 转换为集合，自动去重
user_ids = set(raw_ids)
print(user_ids)  # 输出：{1001, 1002, 1003, 1004}
# 转换回列表，方便后续处理
unique_ids = list(user_ids)
print(unique_ids)  # 输出：[1001, 1002, 1003, 1004]（顺序可能不同，集合无序）

# 点击了商品A的用户ID集合
click_a_users = {1001, 1002, 1003, 1004}
# 购买了商品B的用户ID集合
buy_b_users = {1002, 1004, 1005, 1006}
# 交集：同时点击A且购买B的用户（潜在高价值用户）
high_value_users = click_a_users & buy_b_users
print(high_value_users)  # 输出：{1002, 1004}

# 训练集用户ID集合
train_users = {1001, 1002, 1003, 1004}
# 验证集用户ID集合（包含部分训练集用户）
val_users = {1003, 1004, 1005, 1006}
# 并集：合并训练集和验证集用户，去除重复
all_users = train_users | val_users
print(all_users)  # 输出：{1001, 1002, 1003, 1004, 1005, 1006}

# 所有用户ID集合
all_users = {1001, 1002, 1003, 1004, 1005, 1006}
# 已经推送过优惠券的用户ID集合
coupon_users = {1002, 1004, 1006}
# 差集：未推送优惠券的用户（目标推送用户）
target_users = all_users - coupon_users
print(target_users)  # 输出：{1001, 1003, 1005}