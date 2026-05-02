import os

# 数据集路径
data_path = "./dataset/train.csv"

# 判断文件是否存在（避免读取不存在的文件报错）
if os.path.exists(data_path):
    print("文件存在，开始读取数据...")
else:
    print("文件不存在，请检查路径！")

# 创建模型保存文件夹（保存训练好的模型权重）
model_dir = "./saved_models"
if not os.path.exists(model_dir):
    os.makedirs(model_dir)
    print("创建模型保存文件夹成功！")