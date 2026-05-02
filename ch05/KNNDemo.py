# 导入需要的库
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib as mpl

mpl.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
mpl.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 加载手写数字数据集：内置的8x8像素数字，不用自己找数据
digits = load_digits()
X = digits.data  # 特征：每个数字8x8=64个像素值（0-16，代表深浅）
y = digits.target  # 标签：0-9的数字

# 先看一下数据样子，画第一个数字（新手必做，直观理解数据）
plt.imshow(digits.images[0], cmap='gray')  # 显示第1个数字的图像
plt.title(f"这个数字是：{digits.target[0]}")  # 显示真实标签
plt.axis('off')  # 隐藏坐标轴
plt.show()

# 划分训练集和测试集：80%学习，20%测试
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化KNN模型，K=5（看最近的5个邻居）
knn_model = KNeighborsClassifier(n_neighbors=5)

# 训练模型：KNN是“懒学习”，训练时其实就是存数据，预测时才找邻居
knn_model.fit(X_train, y_train)

# 预测测试集的数字
y_pred = knn_model.predict(X_test)

# 计算准确率
accuracy = accuracy_score(y_test, y_pred)
print(f"K=5时，手写数字识别准确率：{accuracy:.2f}")  # 一般能到0.97左右

# 试试不同K值的效果，帮你理解K的影响
ks = [1, 3, 5, 7, 9, 11]  # 不同的邻居数量
accuracies = []  # 存对应K值的准确率

for k in ks:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    accuracies.append(acc)

# 画图看K值和准确率的关系
plt.plot(ks, accuracies, marker='o', color='blue', linewidth=2)
plt.xlabel('K值（邻居数量）')
plt.ylabel('准确率')
plt.title('KNN中K值对识别准确率的影响')
plt.grid(True, alpha=0.3)  # 加网格更易读
plt.show()
