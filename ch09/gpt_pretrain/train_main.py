import os
import sys
# 只导入这1行，删除重复的路径代码
from base_utils import init_project_env
PROJECT_ROOT = init_project_env()


# 导入训练器（代码内已处理所有依赖）
from trainer import GPTTrainer

# 一键启动训练
if __name__ == "__main__":
    trainer = GPTTrainer()
    trainer.train()