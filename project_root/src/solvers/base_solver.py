# src/solvers/base_solver.py
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from src.utils.registry import SOLVERS

@SOLVERS.register_module()
class BaseSolver:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.get('device', 'cuda'))
        
        # 1. 初始化核心组件 (这里会调用后续我们要写的 build 函数)
        self.model = self.build_model().to(self.device)
        self.train_loader, self.val_loader = self.build_dataloader()
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()
        
        # 2. 状态记录
        self.current_epoch = 0
        self.best_metric = -float('inf')
        self.logger = self.build_logger()

    def train(self):
        self.before_train()
        for epoch in range(self.current_epoch, self.cfg.solver.epochs):
            self.current_epoch = epoch
            
            # 训练逻辑
            train_stats = self.run_epoch(self.train_loader, mode='train')
            
            # 验证逻辑
            val_stats = self.run_epoch(self.val_loader, mode='val')
            
            # 保存与日志
            self.after_epoch(val_stats)
        self.after_train()

    def run_epoch(self, loader, mode='train'):
        if mode == 'train': self.model.train()
        else: self.model.eval()
        
        for i, batch in enumerate(loader):
            batch = self.to_device(batch)
            
            # 子类只需实现 run_step
            loss, output = self.run_step(batch, mode=mode)
            
            if mode == 'train':
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
            if i % self.cfg.solver.log_interval == 0:
                self.logger.log_iter(i, loss.item())

    def run_step(self, batch, mode='train'):
        """子类必须重写：实现具体的 Forward 和 Loss 计算"""
        raise NotImplementedError

    def to_device(self, batch):
        # 递归地将 dict 或 list 中的 tensor 搬运到 GPU
        return {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}