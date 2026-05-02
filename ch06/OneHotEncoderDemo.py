from sklearn.preprocessing import OneHotEncoder
# 对清洗后的数值特征做标准化
from sklearn.preprocessing import StandardScaler  # 专业工具包
import numpy as np
import pandas as pd  # 用pandas更方便处理表格数据

# 模拟房价数据集（含缺失值、异常值）
data = {
    "面积(㎡)": [80, 90, np.nan, 100, 110, 120, 500],  # 500是异常值，np.nan是缺失值
    "户型": [2, 2, 3, 3, 4, np.nan, 4],
    "房价(万)": [80, 95, 105, 110, 125, 130, 500]
}
df = pd.DataFrame(data)
print("原始数据：")
print(df)

# 1. 缺失值填充（数值特征用均值，离散特征用众数）
# 数值特征：面积、房价
df["面积(㎡)"] = df["面积(㎡)"].fillna(df["面积(㎡)"].mean())
# 离散特征：户型（众数是出现次数最多的数）
df["户型"] = df["户型"].fillna(df["户型"].mode()[0])

# 2. 异常值识别（Z-score法）
def z_score_outliers(data, threshold=3):
    mean = np.mean(data)
    std = np.std(data)
    z_scores = (data - mean) / std
    return np.abs(z_scores) > threshold

# 识别面积的异常值
area_outliers = z_score_outliers(df["面积(㎡)"])
df["面积异常"] = area_outliers
# 识别房价的异常值
price_outliers = z_score_outliers(df["房价(万)"])
df["房价异常"] = price_outliers

# 剔除异常值
df_clean = df[(~df["面积异常"]) & (~df["房价异常"])]

# 提取数值特征（面积、房价）
numeric_features = df_clean[["面积(㎡)", "房价(万)"]]
# 初始化标准化器
scaler = StandardScaler()
# 拟合+转换
numeric_features_std = scaler.fit_transform(numeric_features)
# 转成DataFrame方便查看
df_std = pd.DataFrame(
    numeric_features_std,
    columns=["面积_标准化", "房价_标准化"],
    index=df_clean.index
)
# 合并数据
df_final = pd.concat([df_clean.drop(["面积异常", "房价异常"], axis=1), df_std], axis=1)
print("\n标准化后数据：")
'''
标准化后数据：
        面积(㎡)   户型  房价(万)    面积_标准化    房价_标准化
0   80.000000  2.0     80 -0.625618 -0.604508
1   90.000000  2.0     95 -0.553431 -0.496006
2  166.666667  3.0    105  0.000000 -0.423672
3  100.000000  3.0    110 -0.481245 -0.387505
4  110.000000  4.0    125 -0.409058 -0.279004
5  120.000000  2.0    130 -0.336871 -0.242837
6  500.000000  4.0    500  2.406223  2.433532
'''
print(df_final)
print(f"面积标准化后均值：{np.mean(df_final['面积_标准化']):.4f}（接近0）")
# 面积标准化后均值：0.0000（接近0）
print(f"面积标准化后标准差：{np.std(df_final['面积_标准化']):.4f}（接近1）")
# 面积标准化后标准差：1.0000（接近1）

# 提取户型特征（离散特征）
house_type = df_final[["户型"]]
# 初始化独热编码器
onehot_encoder = OneHotEncoder(sparse_output=False, drop="first")  # drop="first"避免冗余
# 编码
house_type_onehot = onehot_encoder.fit_transform(house_type)
# 转成DataFrame
house_type_df = pd.DataFrame(
    house_type_onehot,
    columns=[f"户型_{i}" for i in [3,4]],  # 2室作为基准，drop掉了
    index=df_final.index
)
# 合并数据
df_onehot = pd.concat([df_final, house_type_df], axis=1)
print("\n独热编码后数据：")
print(df_onehot[["户型", "户型_3", "户型_4"]])
'''
独热编码后数据：
    户型  户型_3  户型_4
0  2.0   0.0   0.0
1  2.0   0.0   0.0
2  3.0   1.0   0.0
3  3.0   1.0   0.0
4  4.0   0.0   1.0
5  2.0   0.0   0.0
6  4.0   0.0   1.0
'''