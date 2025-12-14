"""
Graph Attention Networks in DGL using SPMV optimization.
References
----------
Paper: https://arxiv.org/abs/1710.10903
Author's code: https://github.com/PetarV-/GAT
Pytorch implementation: https://github.com/Diego999/pyGAT
"""
import math

import numpy as np
import torch
from scipy.sparse import csc_matrix
from torch.nn import Module, Parameter
from torch_geometric.nn import BatchNorm, GCNConv, LayerNorm, SAGEConv, Sequential, APPNP,GATConv,SAGEConv,SGConv,ChebConv
import torch.nn as nn
import torch.nn.functional as F
from src.args import parse_args

args = parse_args()
class GAT(nn.Module):
    def __init__(self, layer_sizes, batchnorm_mm=0.99):
        super().__init__()

        self.input_size, self.representation_size = layer_sizes[0], layer_sizes[-1]
        self.dropout = 0.5
        layers = []
        for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:]):
            layers.append((GATConv(in_dim, out_dim // args.n_head, heads=args.n_head,concat=True,dropout=0.5), 'x, edge_index -> x'), )
            layers.append(nn.PReLU())

        self.model = Sequential('x, edge_index', layers)

    def forward(self, data):
        x, edge_index = data.x, data.adj_t

        # 逐层处理，保留每一层的输出
        for module in self.model:
            if isinstance(module, GATConv):
                x = module(x, edge_index)
                # 记录最后一层GATConv的输出
                last_gat_output = x
            elif isinstance(module, nn.PReLU):
                x = module(x)

        # 将最后一层GAT的输出按注意力头分离
        # 假设最后一层GAT输出形状为 [num_nodes, heads * out_dim]
        num_heads = args.n_head
        head_dim = last_gat_output.size(1) // num_heads
        heads = []

        for i in range(num_heads):
            # 提取每个头的特征
            head_features = last_gat_output[:, i * head_dim: (i + 1) * head_dim]
            heads.append(head_features)

        return heads

    def reset_parameters(self):
        self.model.reset_parameters()
