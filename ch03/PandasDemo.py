# 导入Pandas库（必须先导入才能使用，as pd是约定俗成的简写）
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
# 设置字体路径
plt.rcParams['font.sans-serif'] = ['SimHei']  # 例如使用SimHei字体
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 从字典创建DataFrame，键=列名，值=对应列的样本数据（列表格式）
df = pd.DataFrame({
    "user_id": [1, 2, 3],
    "age": [25, 32, 28],
    "gender": ["男", "女", "男"],
    "spend": [399, 899, 599]
})


# 导入Pandas库（若已导入可省略）
import pandas as pd

# 从CSV文件读取数据，生成DataFrame
df = pd.read_csv("data.csv")

# 查看前5行数据（默认head()=head(5)）
print(df.head()) # （基于 data.csv）
# 若想查看前10行，传入参数10：df.head(10)
'''
   user_id   age gender  spend register_date
0        1  25.0      男    399    2024-01-15
1        2  32.0      女    899    2024-02-20
2        3  28.0      男    599    2024-01-30
3        4   NaN      女    699    2024-03-05
4        5  35.0      男   1299    2024-02-18
'''
# 查看数据基本信息
print(df.info()) # 输出如下：
'''
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 6 entries, 0 to 5
Data columns (total 5 columns):
 #   Column         Non-Null Count  Dtype  
---  ------         --------------  -----  
 0   user_id        6 non-null      int64  
 1   age            5 non-null      float64
 2   gender         6 non-null      object 
 3   spend          6 non-null      int64  
 4   register_date  6 non-null      object 
dtypes: float64(1), int64(2), object(2)
memory usage: 372.0+ bytes
None
'''
# 查看数值型列的统计信息
print(df.describe())
'''
        user_id        age        spend
count  6.000000   5.000000     6.000000
mean   3.500000  30.400000   799.000000
std    1.870829   3.911521   309.838668
min    1.000000  25.000000   399.000000
25%    2.250000  28.000000   624.000000
50%    3.500000  32.000000   799.000000
75%    4.750000  32.000000   899.000000
max    6.000000  35.000000  1299.000000
'''
# 1. 新增“消费等级”列：spend≥1000为“高消费”，否则为“普通消费”
df["consume_level"] = df["spend"].apply(
    lambda x: "高消费" if x >= 1000 else "普通消费"
)

# 2. 新增“年龄分组”列：处理缺失值，避免报错
df["age_group"] = df["age"].apply(
    lambda x: "青年" if x < 30 and pd.notna(x) else  # 年龄<30且非缺失→青年
              "中青年" if pd.notna(x) else "未知"   # 年龄≥30且非缺失→中青年，否则→未知
)
print(df.head())
'''
   user_id   age gender  spend register_date consume_level age_group
0        1  25.0      男    399    2024-01-15          普通消费        青年
1        2  32.0      女    899    2024-02-20          普通消费       中青年
2        3  28.0      男    599    2024-01-30          普通消费        青年
3        4   NaN      女    699    2024-03-05          普通消费        未知
4        5  35.0      男   1299    2024-02-18           高消费       中青年
'''
# 1. 删除单列：删除“register_date”列，axis=1表示删除列（必传参数）
df = df.drop("register_date", axis=1)

# 2. 删除多列：删除“user_id”和“age_group”列，列名用列表包裹
df = df.drop(["user_id", "age_group"], axis=1)
print(df.head())
'''
    age gender  spend consume_level
0  25.0      男    399          普通消费
1  32.0      女    899          普通消费
2  28.0      男    599          普通消费
3   NaN      女    699          普通消费
4  35.0      男   1299           高消费
'''

# 之前的测试数据乱了，现在重新读取一次
df = pd.read_csv("data.csv")

# 方式1：删除包含任意缺失值的行（how="any"为默认值）
df_clean1 = df.dropna(how="any")

# 方式2：只删除指定列（age）有缺失值的行（推荐，避免误删其他列有效数据）
df_clean2 = df.dropna(subset=["age"], how="any")
print(df_clean1)
print(df_clean2)
'''
在这个文件示例中，这两种方式输出的内容一样
   user_id   age gender  spend register_date
0        1  25.0      男    399    2024-01-15
1        2  32.0      女    899    2024-02-20
2        3  28.0      男    599    2024-01-30
4        5  35.0      男   1299    2024-02-18
5        6  32.0      女    899    2024-02-20
'''
df = pd.read_csv("data.csv")
# 方式1：数值型列（age）用均值填充（也可用中位数：median()，更抗异常值）
df["age"] = df["age"].fillna(df["age"].mean())

# 方式2：分类列（如gender）用众数填充（众数=出现次数最多的值）
# df["gender"] = df["gender"].fillna(df["gender"].mode()[0])  # 若gender有缺失值时使用
print(df)
'''
   user_id   age gender  spend register_date
0        1  25.0      男    399    2024-01-15
1        2  32.0      女    899    2024-02-20
2        3  28.0      男    599    2024-01-30
3        4  30.4      女    699    2024-03-05
4        5  35.0      男   1299    2024-02-18
5        6  32.0      女    899    2024-02-20
'''

# 方式1：删除完全重复的行（所有列值都相同），保留第一行（keep="first"为默认值）
df_clean = df.drop_duplicates(keep="first")
# 以上删除重复行，不会有变化，因为user_id这列值存在不一样
# 方式2：基于指定列去重（比如按gender和spend去重，忽略其他列差异）
df_clean = df.drop_duplicates(subset=["gender", "spend"], keep="last")
print(df_clean)
'''
   user_id   age gender  spend register_date
0        1  25.0      男    399    2024-01-15
2        3  28.0      男    599    2024-01-30
3        4  30.4      女    699    2024-03-05
4        5  35.0      男   1299    2024-02-18
5        6  32.0      女    899    2024-02-20
'''

# 绘制spend列（消费金额）的箱线图
# print(df[["spend"]].boxplot())

# 直接用plt.boxplot()绘制Series数据
plt.boxplot(df["spend"])
plt.title("消费金额箱线图")  # 添加标题
plt.xlabel("消费金额")       # 添加x轴标签
# plt.show()  # 显示图像（Jupyter环境可省略，PyCharm等需手动调用）

# 步骤1：计算spend列的均值和标准差
mean_spend = df["spend"].mean()  # 均值：799.0
std_spend = df["spend"].std()    # 标准差：309.83

# 步骤2：定义正常数据的范围（均值±3倍标准差）
lower_bound = mean_spend - 3 * std_spend  # 下界：799.0 - 3*309.83 ≈ -130.51
upper_bound = mean_spend + 3 * std_spend  # 上界：799.0 + 3*309.83 ≈ 1728.51

# 方式1：删除异常值（保留正常范围的数据）
df_clean = df[(df["spend"] >= lower_bound) & (df["spend"] <= upper_bound)]

# 方式2：用中位数填充异常值（更稳健，避免删除过多样本）
median_spend = df["spend"].median()  # 计算中位数
# 定位异常值并填充
df.loc[
    (df["spend"] < lower_bound) | (df["spend"] > upper_bound),  # 异常值条件
    "spend"  # 要填充的列
] = median_spend

# 1. 单条件筛选：30岁以上的用户（age≥30）
df_over30 = df[df["age"] >= 30]
print(df_over30)
'''
   user_id   age gender  spend register_date
1        2  32.0      女    899    2024-02-20
3        4  30.4      女    699    2024-03-05
4        5  35.0      男   1299    2024-02-18
5        6  32.0      女    899    2024-02-20
'''
# 2. 多条件筛选：30岁以上且消费≥800元的女性用户
# 注意：多条件用&（且）/|（或）连接，每个条件必须加括号
df_target = df[
    (df["age"] >= 30) &  # 年龄≥30
    (df["spend"] >= 800) &  # 消费≥800元
    (df["gender"] == "女")  # 性别为女
]
print(df_target)
'''
   user_id   age gender  spend register_date
1        2  32.0      女    899    2024-02-20
5        6  32.0      女    899    2024-02-20
'''
# 3. 日期条件筛选（需先转换日期类型）
# 第一步：将register_date列转为datetime类型（若之前删除可忽略）
df["register_date"] = pd.to_datetime(df["register_date"])
# 第二步：筛选2024-02-01之后注册的用户
df_new = df[df["register_date"] > "2024-02-01"]
print(df_new)
'''
   user_id   age gender  spend register_date
1        2  32.0      女    899    2024-02-20
3        4  30.4      女    699    2024-03-05
4        5  35.0      男   1299    2024-02-18
5        6  32.0      女    899    2024-02-20
'''

# 1. 单分组：按性别分组，计算每组的平均消费金额
gender_spend = df.groupby("gender")["spend"].mean()
print(gender_spend)
'''
gender
女    832.333333
男    765.666667
Name: spend, dtype: float64
'''
# 2. 多分组+多指标聚合：按性别和年龄分组，计算用户数和消费中位数
df["age_group"] = df["age"].apply(
    lambda x: "青年" if x < 30 and pd.notna(x) else  # 年龄<30且非缺失→青年
              "中青年" if pd.notna(x) else "未知"   # 年龄≥30且非缺失→中青年，否则→未知
)
group_stats = df.groupby(["gender", "age_group"]).agg({
    "user_id": "count",  # 统计每组用户数量
    "spend": "median"    # 计算每组消费金额中位数
}).reset_index()  # 重置索引，让分组列变回普通列
print(group_stats)
'''
  gender age_group  user_id   spend
0      女       中青年        3   899.0
1      男       中青年        1  1299.0
2      男        青年        2   499.0
'''

# 准备两个示例DataFrame（模拟不同来源数据）
# 1. 用户信息数据（user_df）
user_df = pd.DataFrame({
    "user_id": [1,2,3,4],
    "age": [25,32,28,30],
    "gender": ["男","女","男","女"]
})

# 2. 用户行为数据（behavior_df）
behavior_df = pd.DataFrame({
    "user_id": [2,3,4,5],
    "click_count": [10,15,8,20],  # 点击次数
    "purchase_count": [2,3,1,4]   # 购买次数
})

# 3. 按user_id合并数据（内连接，默认how="inner"）
merged_df = pd.merge(
    user_df,  # 左表
    behavior_df,  # 右表
    on="user_id",  # 连接键（两表都有的列）
    how="inner"  # 连接方式：只保留两表都有的user_id
)
print(merged_df)
'''
   user_id  age gender  click_count  purchase_count
0        2   32      女           10               2
1        3   28      男           15               3
2        4   30      女            8               1
'''
# 4. 左连接（保留左表所有用户，右表无数据则填充NaN，读者自行测试左链接的效果）
# merged_df_left = pd.merge(user_df, behavior_df, on="user_id", how="left")