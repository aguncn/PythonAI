import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR
import yaml
from tqdm import tqdm
# 只导入这1行，删除重复的路径代码
from base_utils import init_project_env
PROJECT_ROOT = init_project_env()

# 导入自定义模块（代码内已处理路径）
from gpt_model import get_model
from tokenizer_wrapper import get_tokenizer
from data_utils import get_data_loader
from train_utils import setup_logger, save_checkpoint, load_checkpoint


# ===================== 训练器核心逻辑 =====================
class GPTTrainer:
    def __init__(self):
        # 加载所有配置（绝对路径）
        self.model_config = \
        yaml.safe_load(open(os.path.join(PROJECT_ROOT, "configs", "model_config.yaml"), "r", encoding="utf-8"))["model"]
        self.train_config = \
        yaml.safe_load(open(os.path.join(PROJECT_ROOT, "configs", "train_config.yaml"), "r", encoding="utf-8"))["train"]
        self.data_config = \
        yaml.safe_load(open(os.path.join(PROJECT_ROOT, "configs", "data_config.yaml"), "r", encoding="utf-8"))["data"]

        # 初始化日志
        self.logger = setup_logger()

        # 设备
        self.device = torch.device(self.train_config["device"])
        self.logger.info(f"使用设备：{self.device}")

        # 初始化组件
        self.model = get_model().to(self.device)
        self.dataloader = get_data_loader()

        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.train_config["learning_rate"],
            betas=tuple(self.train_config["betas"]),
            eps=self.train_config["eps"],
            weight_decay=self.train_config["weight_decay"]
        )

        # 学习率调度器
        warmup_scheduler = LinearLR(self.optimizer, start_factor=1e-4, end_factor=1.0,
                                    total_iters=self.train_config["warmup_steps"])
        main_scheduler = CosineAnnealingLR(self.optimizer,
                                           T_max=self.train_config["max_steps"] - self.train_config["warmup_steps"],
                                           eta_min=1e-5)
        self.scheduler = optim.lr_scheduler.SequentialLR(self.optimizer, schedulers=[warmup_scheduler, main_scheduler],
                                                         milestones=[self.train_config["warmup_steps"]])

        # 损失函数
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)

        # 训练状态
        self.global_step = 0
        self.best_loss = float("inf")

        # 加载检查点（如果需要）
        if self.train_config["checkpoint"]["load_checkpoint"]:
            self.model, self.optimizer, self.global_step, self.best_loss = load_checkpoint(
                self.model, self.optimizer, self.train_config["checkpoint"]["load_checkpoint"]
            )
            self.logger.info(f"恢复到步骤：{self.global_step}，最佳损失：{self.best_loss:.4f}")

    def _compute_loss(self, logits, input_ids):
        """计算自回归损失"""
        logits = logits[:, :-1, :].reshape(-1, self.model_config["vocab_size"])
        targets = input_ids[:, 1:].reshape(-1)
        return self.criterion(logits, targets)

    def train_step(self, batch):
        """单步训练"""
        self.model.train()
        batch = batch.to(self.device)
        logits = self.model(batch)
        loss = self._compute_loss(logits, batch)
        loss = loss / self.train_config["gradient_accumulation_steps"]
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.train_config["max_grad_norm"])

        # 优化器更新
        if (self.global_step + 1) % self.train_config["gradient_accumulation_steps"] == 0:
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

        return loss.item() * self.train_config["gradient_accumulation_steps"]

    def train(self):
        """主训练循环"""
        self.logger.info("开始预训练...")
        pbar = tqdm(total=self.train_config["max_steps"], initial=self.global_step, desc="Training")

        while self.global_step < self.train_config["max_steps"]:
            for batch in self.dataloader:
                if self.global_step >= self.train_config["max_steps"]:
                    break

                loss = self.train_step(batch)
                self.global_step += 1
                pbar.update(1)

                # 日志打印
                if self.global_step % self.train_config["log"]["log_steps"] == 0:
                    lr = self.optimizer.param_groups[0]["lr"]
                    self.logger.info(f"Step: {self.global_step} | Loss: {loss:.4f} | LR: {lr:.6f}")
                    pbar.set_postfix({"loss": f"{loss:.4f}", "lr": f"{lr:.6f}"})

                # 保存检查点
                if self.global_step % self.train_config["checkpoint"]["save_steps"] == 0:
                    checkpoint_path = save_checkpoint(self.model, self.optimizer, self.global_step, loss)
                    self.logger.info(f"保存检查点：{checkpoint_path}")
                    if loss < self.best_loss:
                        self.best_loss = loss
                        self.logger.info(f"更新最佳损失：{self.best_loss:.4f}")

        pbar.close()
        self.logger.info("预训练完成！")
        final_path = save_checkpoint(self.model, self.optimizer, self.global_step, loss)
        self.logger.info(f"最终模型保存路径：{final_path}")