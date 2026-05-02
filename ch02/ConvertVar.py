# 爬虫获取的商品价格，是带单位的字符串
price_str = "299.9元"
# 先去掉“元”字，再转成浮点数
price_float = float(price_str.replace("元", ""))
print(price_float)  # 输出：299.9（float类型，能参与计算了）

# 用户年龄是字符串“25”，转成整数
age_str = "25"
age_int = int(age_str)
print(age_int + 1)  # 输出：26（整数能做加减）

# 把模型准确率转成字符串，方便拼接成报告
acc_float = 0.895
acc_str = str(acc_float) + "%"
print(acc_str)  # 输出：0.895%（字符串能拼接文本）