class ClassificationModel:
    # 初始化方法：给模型设置初始参数（属性）
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate  # 学习率（模型的“步长”）
        self.accuracy = 0.0  # 准确率（模型的“成绩单”）

    # 训练方法：模型的“学习过程”
    def train(self, data):
        print(f"用学习率{self.learning_rate}训练数据")
        # 实际场景中这里会有复杂的训练逻辑，比如梯度下降
        self.accuracy = 0.85  # 训练后更新准确率

    # 预测方法：模型的“工作输出”
    def predict(self, x):
        print(f"基于训练好的模型预测输入：{x}")
        return "类别A"  # 实际场景中会返回真实预测结果
# 创建模型实例
model1 = ClassificationModel ()
print(model1.learning_rate)
model1.train([1, 2, 3, 4, 5])


class ImageClassificationModel:
    def __init__(self, img_size=(224, 224), num_classes=10, learning_rate=0.001):
        self.img_size = img_size  # 输入图片尺寸（模型的“接收标准”）
        self.num_classes = num_classes  # 分类类别数（模型的“识别范围”）
        self.learning_rate = learning_rate  # 学习率
        self.model_weights = None  # 模型权重（相当于“大脑突触”）
        self.training_history = []  # 训练历史（记录每次迭代的准确率/损失）

    def preprocess_data(self, data):
        # 数据预处理：图片缩放、归一化（模型的“食材处理”）
        print(f"将图片缩放至{self.img_size}，归一化处理")
        return data / 255.0  # 像素值归一到0-1区间

    def train(self, train_data, epochs=10):
        processed_data = self.preprocess_data(train_data)
        for epoch in range(epochs):
            # 模拟训练：每个epoch更新权重，记录进度
            loss = 0.3 / (epoch + 1)  # 损失值逐渐降低
            acc = 0.6 + epoch * 0.04  # 准确率逐渐提升
            self.training_history.append({"epoch": epoch + 1, "loss": loss, "acc": acc})
            print(f"第{epoch + 1}轮训练：损失={loss:.4f}，准确率={acc:.4f}")
        self.model_weights = "训练后的权重参数"  # 训练结束保存权重

    def predict(self, img):
        if self.model_weights is None:
            raise ValueError("模型未训练，请先调用train方法！")
        # 预测前先预处理图片，保证输入符合要求
        processed_img = self.preprocess_data(img)
        print(f"对{self.img_size}尺寸的图片进行预测")
        return "类别3"  # 模拟预测结果

model2 = ImageClassificationModel (num_classes=100, learning_rate=0.0005)
model2.train (34, epochs=20)


# 父类：通用分类模型（包含所有分类模型的基础功能）
class ClassificationModel:
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate
        self.accuracy = 0.0

    def train(self, data):
        print("执行基础训练逻辑...")
        self.accuracy = 0.8  # 基础训练准确率

    def predict(self, x):
        print("执行基础预测逻辑...")
        return "基础分类结果"


# 子类：CNN分类模型（继承父类，添加卷积层专属功能）
class CNNModel(ClassificationModel):
    def __init__(self, learning_rate=0.01, num_conv_layers=2):
        # 调用父类的初始化方法，继承学习率属性
        super().__init__(learning_rate=learning_rate)
        self.num_conv_layers = num_conv_layers  # 卷积层数量（CNN专属属性）
        self.conv_filters = [32, 64]  # 卷积核数量（CNN专属属性）

    # 重写train方法：在基础训练逻辑上添加卷积层训练
    def train(self, data):
        print(f"初始化{self.num_conv_layers}层卷积网络...")
        print(f"使用卷积核{self.conv_filters}提取特征...")
        # 调用父类的train方法，复用基础训练逻辑
        super().train(data)
        # 提升准确率（CNN的特征提取能力更强）
        self.accuracy = 0.92

    # CNN专属方法：卷积特征可视化
    def visualize_conv_features(self):
        print("可视化卷积层提取的图像特征...")

model3 = CNNModel()
print(model3.num_conv_layers)


# 子类：RNN分类模型（继承父类，添加循环层专属功能）
class RNNModel(ClassificationModel):
    def __init__(self, learning_rate=0.01, hidden_size=128):
        super().__init__(learning_rate=learning_rate)
        self.hidden_size = hidden_size  # 隐藏层大小（RNN专属属性）

    # 重写predict方法：RNN的预测逻辑（处理序列数据）
    def predict(self, x):
        print(f"用隐藏层大小{self.hidden_size}处理序列数据...")
        print("执行RNN专属预测逻辑...")
        return "RNN分类结果"


# 多态：统一调用接口，自动适配不同模型
def model_predict(model, x):
    result = model.predict(x)
    print(f"预测结果：{result}，模型准确率：{model.accuracy}")


# 创建不同模型实例
cnn_model = CNNModel(learning_rate=0.001)
rnn_model = RNNModel(learning_rate=0.002)

# 训练模型
cnn_model.train("图像数据")
rnn_model.train("文本序列数据")

# 统一调用predict方法，无需区分模型类型
model_predict(cnn_model, "一张猫的图片")
model_predict(rnn_model, "一段电影评论文本")


# 数据处理类
class DataProcessor:
    def __init__(self, data_path):
        self.data_path = data_path

    def load(self):
        print(f"加载{self.data_path}数据...")
        return {"train_data": "训练数据", "val_data": "验证数据"}

    def preprocess(self, data):
        print("数据清洗、归一化、划分...")
        return data


# 模型类（继承自之前的ClassificationModel）
class MyCNNModel(ClassificationModel):
    def train(self, train_data, val_data):
        print("CNN模型训练中...")
        self.accuracy = 0.93


# 评估类
class Evaluator:
    def __init__(self, model):
        self.model = model

    def calculate_metrics(self, val_data):
        print("计算准确率、召回率、F1分数...")
        return {"accuracy": self.model.accuracy, "f1": 0.91}


# 项目流程：数据处理→模型训练→评估
processor = DataProcessor("dataset.csv")
data = processor.load()
processed_data = processor.preprocess(data)

model = MyCNNModel(learning_rate=0.001)
model.train(processed_data["train_data"], processed_data["val_data"])

evaluator = Evaluator(model)
metrics = evaluator.calculate_metrics(processed_data["val_data"])
print("模型评估结果：", metrics)