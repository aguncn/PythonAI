import json

# 模型配置信息（AI项目中需要记录的关键参数）
config = {
    "learning_rate": 0.001,
    "epochs": 50,
    "batch_size": 32,
    "accuracy": 0.92
}

# 保存配置到JSON文件
with open("model_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4)  # indent=4让文件格式更整洁

# 读取JSON文件中的配置
with open("model_config.json", "r", encoding="utf-8") as f:
    loaded_config = json.load(f)
print("加载的模型配置：", loaded_config)