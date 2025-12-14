"""
Code Reference: https://github.com/yixinliu233/D2PT
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F


from src.utils import edge_index_to_sparse_mx, process_adj, feature_propagation, edge_index_to_pyg_sparse


class Diff(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, is_prop, T, alpha):
        super(Diff, self).__init__()
        self.linear1 = nn.Linear(nfeat, nhid)
        self.linear2 = nn.Linear(nhid, nhid)
        self.dropout = dropout
        self.is_prop = is_prop
        self.T = T
        self.alpha = alpha

        self.reg_params = self.linear1.parameters()
        self.non_reg_params = self.linear2.parameters()

    def get_prop_feature(self, x, edge_index,T):
        adj = edge_index_to_pyg_sparse(edge_index, x.shape[0])
        adj = process_adj(adj)
        x_prop = feature_propagation(adj, x.cpu(), T, self.alpha)
        return x_prop

    def forward(self, x, adj,T):
        if self.is_prop:
            x = self.get_prop_feature(x,adj,T)
       # x = F.relu(self.linear1(x))
      #  x = F.dropout(x, p=self.dropout, training=self.training)
        return x,x


def create_diff(nfeat, nhid, nclass, dropout, is_prop=True, T=4, alpha=0):
    model = Diff(nfeat, nhid, nclass, dropout, is_prop, T, alpha)
    return model

