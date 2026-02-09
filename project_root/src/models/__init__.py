# src/models/__init__.py
from src.utils.registry import MODELS

def build_model(cfg):
    # 1. 创建 Backbone
    backbone_cfg = cfg['model']['backbone']
    backbone = MODELS.get(backbone_cfg['type'])(**backbone_cfg['params'])
    
    # 2. 创建 Head
    head_cfg = cfg['model']['head']
    head = MODELS.get(head_cfg['type'])(**head_cfg['params'])
    
    # 3. 组合成一个完整的 Module
    class CombinedModel(nn.Module):
        def __init__(self, backbone, head):
            super().__init__()
            self.backbone = backbone
            self.head = head
        
        def forward(self, x_dict, edge_index_dict):
            feats = self.backbone(x_dict, edge_index_dict)
            # 假设我们只对 'cell' 节点进行预测
            return self.head(feats['cell'])
            
    return CombinedModel(backbone, head)