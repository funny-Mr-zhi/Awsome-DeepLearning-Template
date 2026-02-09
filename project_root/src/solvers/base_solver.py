import os
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from torch.utils.tensorboard import SummaryWriter

class BaseSolver(ABC):
    def __init__(self, cfg, model, dataloaders, logger, **kwargs):
        """
        Args:
            cfg: EasyDict 配置
            model: PyTorch Model
            dataloaders: dict {'train': loader, 'val': loader, 'test': loader}
            logger: 已经初始化好的 logger 实例
        """
        self.cfg = cfg
        self.logger = logger
        self.device = torch.device(cfg.experiment.device if torch.cuda.is_available() else 'cpu')
        
        # 1. 组件
        self.model = model.to(self.device)
        self.train_loader = dataloaders.get('train')
        self.val_loader = dataloaders.get('val')
        self.test_loader = dataloaders.get('test')
        
        # 2. 优化器 (由子类调用 build_optimizer 或直接在此处通用构建)
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        
        # 3. 记录器
        self.writer = SummaryWriter(log_dir=os.path.join(cfg.work_dir, 'tb_logs'))
        
        # 4. 状态追踪
        self.start_epoch = 0
        self.best_metric = float('inf')  # 假设 Loss，越小越好
        self.best_model_path = None      # 记录训练过程中产生的最优模型路径
        
        # 5. 自动 Resume
        if cfg.solver.resume_path:
            self.load_checkpoint(cfg.solver.resume_path)

    # ================= 核心接口 =================
    
    def train(self):
        """ 训练主循环 """
        if not self.train_loader:
            self.logger.warning("No train_loader provided. Skipping training.")
            return

        self.logger.info(f"Start training from epoch {self.start_epoch}")
        
        for epoch in range(self.start_epoch, self.cfg.solver.max_epochs):
            self.before_train_epoch(epoch)
            
            # 1. Train One Epoch
            train_metrics = self.run_epoch(epoch)
            self.log_metrics(train_metrics, 'train', epoch)
            
            # 2. Validation
            if epoch % self.cfg.solver.val_freq == 0 and self.val_loader:
                val_metrics = self.validate(epoch)
                self.log_metrics(val_metrics, 'val', epoch)
                
                # Check Best
                current_metric = val_metrics['loss'] # 这里的 Key 可以配置
                is_best = current_metric < self.best_metric
                if is_best:
                    self.best_metric = current_metric
                    self.save_checkpoint(epoch, is_best=True)
                else:
                    self.save_checkpoint(epoch, is_best=False)

            # 3. Scheduler Step
            if self.scheduler:
                self.scheduler.step()
                
            self.after_train_epoch(epoch)

        self.logger.info("Training finished.")

    def test(self, checkpoint_path=None):
        """ 
        测试接口 
        Args:
            checkpoint_path: 指定权重路径。如果不指定，优先加载 Train 过程中保存的 Best，
                             其次尝试加载 Config 中的 test_weights
        """
        if not self.test_loader:
            self.logger.warning("No test_loader provided. Skipping testing.")
            return

        # 1. 确定加载哪个权重
        ckpt_to_load = checkpoint_path or self.best_model_path or self.cfg.solver.get('test_weights')
        
        if ckpt_to_load:
            self.logger.info(f"Testing using checkpoint: {ckpt_to_load}")
            # 注意：测试时通常只需加载权重，不需要加载 Optimizer 状态
            self.load_weights_only(ckpt_to_load)
        else:
            self.logger.warning("No checkpoint provided for testing. Using current model weights.")

        self.model.eval()
        test_metrics = {}
        # 可以用一个 List 收集所有预测结果用于后续分析
        all_preds = [] 
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                batch = batch.to(self.device)
                metrics = self.run_test_step(batch, batch_idx)
                
                # 聚合 Metrics
                for k, v in metrics.items():
                    test_metrics[k] = test_metrics.get(k, 0.0) + v.item()

        # 平均化
        for k in test_metrics:
            test_metrics[k] /= len(self.test_loader)
            
        self.logger.info(f"Test Results: {test_metrics}")
        return test_metrics

    # ================= 抽象方法 (子类实现) =================

    @abstractmethod
    def run_train_step(self, batch, batch_idx):
        """ 返回 dict: {'loss': tensor, ...} """
        pass

    @abstractmethod
    def run_test_step(self, batch, batch_idx):
        """ 返回 dict: {'mae': tensor, ...} """
        pass

    # ================= 内部逻辑 =================

    def run_epoch(self, epoch):
        self.model.train()
        epoch_metrics = {}
        
        for batch_idx, batch in enumerate(self.train_loader):
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            
            step_metrics = self.run_train_step(batch, batch_idx)
            
            loss = step_metrics['loss']
            loss.backward()
            
            if self.cfg.solver.get('clip_grad'):
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.solver.clip_grad)
                
            self.optimizer.step()
            
            # 累加 Epoch Metrics
            for k, v in step_metrics.items():
                epoch_metrics[k] = epoch_metrics.get(k, 0.0) + v.item()
                
            # Step Log
            if batch_idx % self.cfg.solver.log_interval == 0:
                self.logger.info(f"Epoch [{epoch}][{batch_idx}/{len(self.train_loader)}] Loss: {loss.item():.4f}")

        # Average
        for k in epoch_metrics:
            epoch_metrics[k] /= len(self.train_loader)
            
        return epoch_metrics

    def validate(self, epoch):
        self.model.eval()
        val_metrics = {}
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                batch = batch.to(self.device)
                # 复用 run_test_step，或者单独定义 run_val_step
                metrics = self.run_test_step(batch, batch_idx) 
                for k, v in metrics.items():
                    val_metrics[k] = val_metrics.get(k, 0.0) + v.item()
        
        for k in val_metrics:
            val_metrics[k] /= len(self.val_loader)
        return val_metrics

    # ================= 辅助方法 =================
    
    def build_optimizer(self):
        # 简单实现，支持 AdamW
        return torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.cfg.solver.optimizer.lr,
            weight_decay=self.cfg.solver.optimizer.weight_decay
        )
    
    def build_scheduler(self):
        # 简单实现 StepLR
        if 'scheduler' not in self.cfg.solver: return None
        return torch.optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=self.cfg.solver.scheduler.step_size,
            gamma=self.cfg.solver.scheduler.gamma
        )

    def save_checkpoint(self, epoch, is_best=False):
        state = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'best_metric': self.best_metric
        }
        filename = os.path.join(self.cfg.work_dir, 'checkpoints', f'epoch_{epoch}.pth')
        torch.save(state, filename)
        
        if is_best:
            best_path = os.path.join(self.cfg.work_dir, 'checkpoints', 'best_model.pth')
            torch.save(state, best_path)
            self.best_model_path = best_path # 更新内存中的最佳路径
            self.logger.info(f"Saved Best Model: {best_path}")

    def load_checkpoint(self, path):
        """ 恢复所有训练状态 """
        self.logger.info(f"Resuming from {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.start_epoch = ckpt['epoch'] + 1
        self.best_metric = ckpt.get('best_metric', float('inf'))

    def load_weights_only(self, path):
        """ 仅加载权重 (用于 Test 或 Finetune 初始化) """
        self.logger.info(f"Loading weights from {path}")
        ckpt = torch.load(path, map_location=self.device)
        # 兼容 state_dict 在 key 'state_dict' 下或者直接是 dict 的情况
        state_dict = ckpt.get('state_dict', ckpt)
        self.model.load_state_dict(state_dict, strict=False)

    def log_metrics(self, metrics, prefix, step):
        for k, v in metrics.items():
            self.writer.add_scalar(f'{prefix}/{k}', v, step)
        self.logger.info(f"[{prefix}] Step {step} | {metrics}")
        
    def before_train_epoch(self, epoch): pass
    def after_train_epoch(self, epoch): pass