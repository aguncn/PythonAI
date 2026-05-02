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
print("\n清洗后数据：")
print(df_clean.drop(["面积异常", "房价异常"], axis=1))