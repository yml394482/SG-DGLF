import copy
import torch
from torch_geometric.utils.dropout import dropout_adj
from torch_geometric.transforms import Compose
from torch_sparse import SparseTensor

import torch
from torch_geometric.utils import dropout_adj
from torch_sparse import SparseTensor

import torch
from torch_geometric.utils import dropout_adj
from torch_sparse import SparseTensor


class DropEdges2:
    r"""Drops edges with probability p, except for nodes with out-degree less than or equal to 1."""

    def __init__(self, p, force_undirected=False):

        assert 0. < p < 1., 'Dropout probability has to be between 0 and 1, but got %.2f' % p
        self.p = p
        self.force_undirected = force_undirected
        self.graph_cache = {}  # 缓存图结构信息

    def _get_graph_hash(self, data):
        """生成图的唯一哈希值，用于缓存"""
        if hasattr(data, '__graph_hash__'):
            return data.__graph_hash__

        # 使用节点数和边索引的内容生成哈希
        edge_tuple = tuple(map(tuple, data.edge_index.cpu().numpy().T))
        graph_hash = hash((data.num_nodes, edge_tuple))
        data.__graph_hash__ = graph_hash  # 缓存到数据对象
        return graph_hash

    def __call__(self, data):
        # 检查是否已有缓存的统计信息
        graph_hash = self._get_graph_hash(data)
        if graph_hash in self.graph_cache:
            out_degrees = self.graph_cache[graph_hash]
        else:
            # 计算每个节点的出度
            edge_index = data.edge_index
            row = edge_index[0]
            out_degrees = torch.bincount(row, minlength=data.num_nodes)

            # 缓存结果
            self.graph_cache[graph_hash] = out_degrees

        edge_index = data.edge_index
        edge_attr = data.edge_attr if 'edge_attr' in data else None

        # 创建边的掩码（向量化操作，避免循环）
        # 关键修改：保留出度 <=1 的节点的所有边，其他节点按概率丢边
        src_degrees = out_degrees[edge_index[0]]
        keep_prob = torch.where(
            src_degrees <= 1,  # 修改判断条件为 <=1
            torch.ones_like(src_degrees, dtype=torch.float),
            torch.full_like(src_degrees, 1.0 - self.p, dtype=torch.float)
        )
        edge_mask = torch.rand(edge_index.size(1), device=edge_index.device) < keep_prob

        # 应用边掩码
        edge_index = edge_index[:, edge_mask]
        if edge_attr is not None:
            edge_attr = edge_attr[edge_mask]

        # 如果需要强制无向图，确保边的对称性
        if self.force_undirected:
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            if edge_attr is not None:
                edge_attr = torch.cat([edge_attr, edge_attr], dim=0)

        data.edge_index = edge_index
        if edge_attr is not None:
            data.edge_attr = edge_attr

        # 更新稀疏邻接矩阵
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=None,
                           sparse_sizes=(data.num_nodes, data.num_nodes))
        data.adj_t = adj

        return data

    def __repr__(self):
        return '{}(p={}, force_undirected={})'.format(self.__class__.__name__, self.p, self.force_undirected)
class DropFeatures:
    r"""Drops node features with probability p."""
    def __init__(self, p=None, precomputed_weights=True):
        #
        assert 0. < p < 1., 'Dropout probability has to be between 0 and 1, but got %.2f' % p

        self.p = p

    def __call__(self, data):


        drop_mask = torch.empty((data.x.size(1),), dtype=torch.float32, device=data.x.device).uniform_(0, 1) < self.p


        data.x[:, drop_mask] = 0


        return data


    def __repr__(self):

        #
        return '{}(p={})'.format(self.__class__.__name__, self.p)









class DropEdges:
    r"""Drops edges with probability p."""
    def __init__(self, p, force_undirected=False):

        assert 0. < p < 1., 'Dropout probability has to be between 0 and 1, but got %.2f' % p

        self.p = p

        self.force_undirected = force_undirected

    def __call__(self, data):



        edge_index = data.edge_index
        edge_attr = data.edge_attr if 'edge_attr' in data else None


        edge_index, edge_attr = dropout_adj(edge_index, edge_attr, p=self.p, force_undirected=self.force_undirected)

        data.edge_index = edge_index
        #
        if edge_attr is not None:

            data.edge_attr = edge_attr
        adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=None,
                           sparse_sizes=(data.num_nodes, data.num_nodes))

        data.adj_t =adj
        data.edge_index =edge_index
        return data

    def __repr__(self):

        return '{}(p={}, force_undirected={})'.format(self.__class__.__name__, self.p, self.force_undirected)










def get_graph_drop_transform(drop_edge_p, drop_feat_p):
    #
    transforms = list()

    # make copy of graph，
    transforms.append(copy.deepcopy)

    # drop edges
    if drop_edge_p > 0.:
        transforms.append(DropEdges2(drop_edge_p))

    # drop features
    if drop_feat_p > 0.:
        #
        transforms.append(DropFeatures(drop_feat_p))

    return Compose(transforms)



