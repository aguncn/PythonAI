from sklearn.preprocessing import MinMaxScaler
import numpy as np

# 模拟图像像素数据（3张2×2的灰度图，像素值0-255）
pixels = np.array([
    [[100, 150], [200, 250]],
    [[50, 75], [100, 125]],
    [[0, 25], [50, 75]]
])
# 展平（2×2→4维）
pixels_flat = pixels.reshape(3, -1)
# 初始化归一化器
minmax_scaler = MinMaxScaler()
# 归一化
pixels_norm = minmax_scaler.fit_transform(pixels_flat)
print("\n图像像素归一化前：")
print(pixels_flat)
print("\n图像像素归一化后（压缩到0-1）：")
print(pixels_norm.round(2))
'''
图像像素归一化后（压缩到0-1）：
[[1.   1.   1.   1.  ]
 [0.5  0.4  0.33 0.29]
 [0.   0.   0.   0.  ]]
'''