# 模型准确率
model_acc = 0.78

# if-else判断：准确率>0.8就保留，否则优化
if model_acc > 0.8:
    print("模型达标，直接使用！")
else:
    print("模型不达标，需要调整学习率优化！")

user_age = 28
user_purchase = 15000  # 月消费金额

if user_age < 30:
    if user_purchase > 10000:
        print("年轻高消费用户，推荐轻奢商品")
    else:
        print("年轻普通用户，推荐平价商品")
else:
    print("成熟用户，推荐品质商品")