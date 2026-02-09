# src/solvers/pretrain_solver.py
from .base_solver import BaseSolver
import torch.nn.functional as F

from src.utils.registry import SOLVERS

@SOLVERS.register
class PretrainSolver(BaseSolver):
    def run_train_step(self, batch, batch_idx):
        # 1. 拿到数据 (Mask 已经在 Dataloader 里做好了，或者在这里做)
        # 假设 batch.x 已经是被 mask 过的，batch.y_rpa 是标签
        
        # # 2. 前向传播
        # # HGG-Net 返回的是 (grid_pred, cell_coord_pred)
        # pred_rpa, pred_coord = self.model(batch) 
        
        # # 3. 计算 Loss (只计算 Mask 部分)
        # mask_indices = batch.mask_indices # 来自 Collator
        
        # loss_rpa = F.mse_loss(pred_rpa[mask_indices], batch.y_rpa[mask_indices])
        # loss_coord = F.mse_loss(pred_coord[mask_indices], batch.y_coord[mask_indices])
        
        # total_loss = loss_rpa + 0.1 * loss_coord

        node_level, node_level = self.model(batch)

        target = batch['cell'].x[:, -1]

        total_loss = F.mse_loss(node_level, target.unsqueeze(-1))
        
        # 4. 返回 Dict，BaseSolver 会自动帮你记日志
        return {
            'loss': total_loss,
            # 'rpa_loss': loss_rpa,
            # 'coord_loss': loss_coord
        }

    def run_val_step(self, batch, batch_idx):
        # 验证逻辑...
        pass

    def run_test_step(self, batch, batch_idx):
        print("skip test step")