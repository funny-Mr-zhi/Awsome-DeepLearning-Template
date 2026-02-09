import torch
import torch.nn.functional as F

from src.utils.registry import MODELS

# -------------------------- 1. 定义通用简单MLP模块 --------------------------
@MODELS.register
class SimpleMLP(torch.nn.Module):
    """
    极简版多层感知机（MLP）
    包含：输入层 + 隐藏层 + 输出层，支持自定义隐藏层维度、激活函数、dropout
    """
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        # 定义MLP层
        self.fc1 = torch.nn.Linear(in_channels, hidden_channels)  # 第一层
        self.fc2 = torch.nn.Linear(hidden_channels, out_channels) # 第二层（输出层）
        self.dropout = torch.nn.Dropout(dropout)  # dropout层防止过拟合

    def forward(self, x):
        # MLP前向传播：线性→激活→dropout→线性
        x = self.fc1(x)
        x = F.relu(x)  # 激活函数用ReLU（新手最易理解）
        x = self.dropout(x)
        x = self.fc2(x)
        return x, x