import math

import numpy as np
import torch
from scipy.sparse import csc_matrix
from torch.nn import Module, Parameter
from torch_geometric.nn import BatchNorm, GCNConv, LayerNorm, SAGEConv, Sequential, APPNP, GATConv, SAGEConv, SGConv, \
  ChebConv, MessagePassing
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, degree
from torch_sparse import SparseTensor

from src.args import parse_args


# Borrowed from BGRL
# class GCN(nn.Module):
#     def __init__(self, layer_sizes, batchnorm_mm=0.99):
#         super().__init__()
#
#         self.input_size, self.representation_size = layer_sizes[0], layer_sizes[-1]
#
#         layers = []
#         for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:]):
#             #layers.append( (nn.Dropout(drop_rate), 'x -> x'), )
#             layers.append((GCNConv(in_dim, out_dim), 'x, edge_index -> x'),)
#             layers.append(BatchNorm(out_dim, momentum=batchnorm_mm))
#             layers.append(nn.PReLU())
#
#         self.model = Sequential('x, edge_index', layers)
#
#     def forward(self, data):
#         return self.model(data.x, data.edge_index)
#
#     def reset_parameters(self):
#         self.model.reset_parameters()

#SAGE
args = parse_args()


class H2GCNConv(MessagePassing):
  def __init__(self, in_channels, out_channels):
    super().__init__(aggr='add')  # H2GCN aggregation

    self.half_dim = out_channels // 2
    self.rem_dim = out_channels - self.half_dim

    self.lin = torch.nn.Linear(in_channels, self.half_dim)

    # 处理奇数维度
    if self.rem_dim != self.half_dim:
      self.lin_rem = torch.nn.Linear(in_channels, self.rem_dim)
    else:
      self.lin_rem = None

  def forward(self, x, edge_index):
    # 1. 准备归一化系数 (norm)
    norm = None

    # 情况 A: 输入是普通的 edge_index (Tensor)
    if isinstance(edge_index, torch.Tensor):
      num_nodes = x.size(0)
      edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
      row, col = edge_index
      deg = degree(col, num_nodes, dtype=x.dtype)
      deg_inv_sqrt = deg.pow(-0.5)
      deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
      norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

    # 情况 B: 输入是 SparseTensor (data.adj_t)
    elif isinstance(edge_index, SparseTensor):
      # 对于 SparseTensor，通常假设已经在数据预处理阶段做了 GCNNorm
      # 或者我们在这里做一个简单的 fallback，不传 norm (即只做聚合)
      # 如果需要严格的一致性，确保 transform 中使用了 T.GCNNorm()
      edge_index = edge_index.set_diag()  # 确保有自环
      norm = None  # MessagePassing 会自动处理 SparseTensor 的加权传播

    # 2. 初始特征投影
    x_base = self.lin(x)

    # 3. 1-hop 聚合
    # propagate 会自动处理 edge_index 是 Tensor 还是 SparseTensor 的情况
    x1 = self.propagate(edge_index, x=x_base, norm=norm)

    # 4. 2-hop 聚合 (基于 x1 再次传播)
    x2 = self.propagate(edge_index, x=x1, norm=norm)

    # 处理奇数维度补齐
    if self.lin_rem is not None:
      x_rem = self.lin_rem(x)
      x1_rem = self.propagate(edge_index, x=x_rem, norm=norm)
      x2 = torch.cat([x2, x1_rem], dim=1)

    # 5. 拼接
    out = torch.cat([x1, x2], dim=1)

    # ★★★ 关键点：确保无论走哪个 if 分支，最后都有 return ★★★
    return out

  def message(self, x_j, norm):
    # 仅当 edge_index 是 Tensor 时会调用此方法
    # SparseTensor 会走 message_and_aggregate (如果实现了) 或者底层优化路径
    return norm.view(-1, 1) * x_j if norm is not None else x_j


class GNN(nn.Module):
    def __init__(self, layer_sizes, batchnorm_mm=0.99):
        super().__init__()

        self.input_size, self.representation_size = layer_sizes[0], layer_sizes[-1]
        self.dropout = 0.5
        layers = []
        if args.net == 'SGC':
            in_dim, out_dim = self.input_size, self.representation_size
            layers.append((SGConv(in_dim, out_dim, K=int(len(layer_sizes) - 1), cached=True), 'x, edge_index -> x'), )
            layers.append(BatchNorm(out_dim, momentum=batchnorm_mm))
            layers.append(nn.PReLU())
        else:
            for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:]):
                # layers.append( (nn.Dropout(drop_rate), 'x -> x'), )
                if args.net == 'GCN' :
                    layers.append((GCNConv(in_dim, out_dim), 'x, edge_index -> x'), )
                elif args.net == 'GAT' :
                    layers.append((GATConv(in_dim, out_dim // args.n_head, heads=args.n_head), 'x, edge_index -> x'), )
                elif args.net == 'SAGE':
                    layers.append((SAGEConv(in_dim, out_dim), 'x, edge_index -> x'), )
                elif args.net == 'CHEB':
                    layers.append((ChebConv(in_dim, out_dim,args.chebgcn_para), 'x, edge_index -> x'), )
                elif args.net == 'H2GCN':
                    layers.append((H2GCNConv(in_dim, out_dim), 'x, edge_index -> x'), )
                layers.append(nn.PReLU())

        self.model = Sequential('x, edge_index', layers)


    def forward(self, data):
        return self.model(data.x, data.adj_t)

    def reset_parameters(self):
        self.model.reset_parameters()



# class GNN_2(nn.Module):
#     def __init__(self, layer_sizes, batchnorm_mm=0.99):
#         super().__init__()
#
#         self.input_size, self.representation_size = layer_sizes[0], layer_sizes[-1]
#         in_dim, out_dim = self.input_size, self.representation_size
#         layers = []
#         if args.net == 'SGC':
#             layers.append((SGConv(in_dim, out_dim,K=int(len(layer_sizes)-1),cached=True), 'x, edge_index -> x'), )
#             layers.append(BatchNorm(out_dim, momentum=batchnorm_mm))
#             layers.append(nn.PReLU())
#
#         self.model = Sequential('x, edge_index', layers)
#
#
#     def forward(self, data):
#         return self.model(data.x, data.edge_index)
#
#
#     def reset_parameters(self):
#         self.model.reset_parameters()

class GraphConvolution(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, edge_index):

        adj = edge_index_to_sparse_mx(edge_index.cpu(),3327)
        adj = sparse_mx_to_torch_sparse_tensor(adj)
        support = torch.mm(input, self.weight)
        adj = adj.to(input.device)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

def edge_index_to_sparse_mx(edge_index, num_nodes):
    edge_weight = np.array([1] * len(edge_index[0]))
    adj = csc_matrix((edge_weight, (edge_index[0], edge_index[1])),
                     shape=(num_nodes, num_nodes)).tolil()
    return adj
def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

class GCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GCN, self).__init__()

        self.gc1 = GraphConvolution(nfeat, nhid, bias=True)
        self.gc2 = GraphConvolution(nhid, nclass, bias=True)
        self.dropout = dropout

    def forward(self, x, adj, flag):
        x_d = F.dropout(x, self.dropout, training=self.training)

        x = F.relu(self.gc1(x_d, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        if flag == 0:
            output = F.log_softmax(x, dim=1)
        elif flag == 1:
            output = F.softmax(x, dim=1)
        elif flag == 2:
            output = x

        return output











