import os
import sys
import logging
import torch
import yaml
from datetime import datetime
# 只导入这1行，删除重复的路径代码
from base_utils import init_project_env
PROJECT_ROOT = init_project_env()

# ===================== 日志工具 =====================
def setup_logger():
    """配置日志（自动创建output目录）"""
    # 加载训练配置
    config_path = os.path.join(PROJECT_ROOT, "configs", "train_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    log_file = config["train"]["log"]["log_file"]
    # 自动创建日志目录
    log_dir = os.path.dirname(log_file)
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("gpt_pretrain")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    # 文件handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# ===================== 检查点工具 =====================
def save_checkpoint(model, optimizer, step, loss):
    """保存检查点（自动创建output目录）"""
    config_path = os.path.join(PROJECT_ROOT, "configs", "train_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    save_dir = os.path.join(PROJECT_ROOT, "output", "checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    checkpoint_path = os.path.join(save_dir, f"checkpoint_step_{step}.pth")

    checkpoint = {
        "step": step,
        "loss": loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    }
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_checkpoint(model, optimizer, checkpoint_path):
    """加载检查点"""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"检查点不存在：{checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return model, optimizer, checkpoint["step"], checkpoint["loss"]


# 测试（单独运行也能正常执行）
if __name__ == "__main__":
    logger = setup_logger()
    logger.info("日志工具初始化成功")
    print("检查点工具加载完成")