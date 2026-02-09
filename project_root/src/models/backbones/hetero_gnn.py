import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv
from torch_geometric.datasets import Planetoid

from src.utils.registry import MODELS

# -------------------------- 1. 定义基于现成异质卷积的HGNN模型 --------------------------
@MODELS.register
class SimpleHGNN(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()

        self.linear_in_cell = torch.nn.Linear(5, hidden_channels)
        self.linear_in_net = torch.nn.Linear(3, hidden_channels)
        # 使用PYG现成的HeteroConv（异质图卷积），封装基础GCNConv
        self.conv1 = HeteroConv({
            # 定义边类型："node_to_hyperedge"（节点到超边）
            ('cell', 'connects', 'net'): SAGEConv((hidden_channels, hidden_channels), hidden_channels),
            # 定义边类型："hyperedge_to_node"（超边到节点）
            ('net', 'connected_to', 'cell'): SAGEConv((hidden_channels, hidden_channels), hidden_channels),
        }, aggr='sum')  # 聚合方式：求和
        
        # 最终分类层
        self.lin = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, batch):
        x_dict = batch.x_dict
        edge_index_dict = batch.edge_index_dict
        
        # 第一步：节点→超边 聚合，超边→节点 聚合（异质图卷积）
        x_dict = {
            'cell': self.linear_in_cell(x_dict['cell']),
            'net': self.linear_in_net(x_dict['net'])
        }
        x_dict = self.conv1(x_dict, edge_index_dict)
        # 只保留普通节点的特征（超边节点仅作为中间传递）
        x = x_dict['cell']
        # 激活+dropout
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        # 分类
        x = self.lin(x)
        return F.log_softmax(x, dim=1)
