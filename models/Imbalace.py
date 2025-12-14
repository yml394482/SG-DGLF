import os.path as osp
from typing import Callable, List, Optional

import numpy as np
import torch

from torch_geometric.data import InMemoryDataset, download_url
from torch_geometric.io import read_planetoid_data
import torch
import torch_geometric.utils as pygutils
from torch_scatter import scatter_add
from torch import Tensor
from typing import Optional, Tuple

class Imbalance:
    def __init__(self, name,data, ratio):
        self.name = name
        self.data = data
        self.total_node = len(data.x)
        self.label = data.y
        self.ratio = int(ratio)
        self.data_train_mask = data.train_mask.clone()
        self.n_cls = data.y.max().item() + 1
        self._class_num_list = self.class_num_list()
        self._idx_info = self.get_idx_info()
        self._n_data = self.n_data()

    def n_data(self):
        n_data = []
        stats = self.data.y[self.data_train_mask]
        for i in range(self.n_cls):
            data_num = (stats == i).sum()
            n_data.append(int(data_num.item()))
        return n_data


    def class_num_list(self):
        class_num_list = []
        if self.ratio == 20 or self.ratio == 10:
            if self.name == 'Cora':
                class_sample_num = 20
                imb_class_num = 3
            elif self.name == 'CiteSeer':
                class_sample_num = 20
                imb_class_num = 3
            elif self.name == 'PubMed':
                class_sample_num = 20
                imb_class_num = 1
            elif self.name == 'Computers':
                class_sample_num = 20
                imb_class_num = 5
            elif self.name == 'Photo':
                class_sample_num = 20
                imb_class_num = 4
            elif self.name == 'CS':
                class_sample_num = 20
                imb_class_num = 7
            elif self.name == 'Physics':
                class_sample_num = 20
                imb_class_num = 2
            elif self.name == 'arxiv':
                class_sample_num = 20
                imb_class_num = 20
            elif self.name == 'penn94':
                class_sample_num = 20
                imb_class_num = 1

            else:
                print("no this dataset: {args.dataset}")

        if  self.ratio == 50 :
            if self.name == 'Cora':
                class_sample_num = 50
                imb_class_num = 3
            elif self.name == 'CiteSeer':
                class_sample_num = 50
                imb_class_num = 3
            elif self.name == 'PubMed':
                class_sample_num = 50
                imb_class_num = 1
            elif self.name == 'Computers':
                class_sample_num = 50
                imb_class_num = 5
            elif self.name == 'Photo':
                class_sample_num = 50
                imb_class_num = 4
            elif self.name == 'CS':
                class_sample_num = 50
                imb_class_num = 7
            else:
                print("no this dataset: {args.dataset}")


        if  self.ratio == 100 :
            if self.name == 'Cora':
                class_sample_num = 100
                imb_class_num = 3
            elif self.name == 'CiteSeer':
                class_sample_num = 100
                imb_class_num = 3
            elif self.name == 'PubMed':
                class_sample_num = 100
                imb_class_num = 1
            elif self.name == 'Computers':
                class_sample_num = 100
                imb_class_num = 5
            elif self.name == 'Photo':
                class_sample_num = 100
                imb_class_num = 4
            elif self.name == 'CS':
                class_sample_num = 100
                imb_class_num = 7
            else:
                print("no this dataset: {args.dataset}")

        for i in range(self.n_cls):
            if self.ratio > 1 and i > self.n_cls - 1 - imb_class_num:  # only imbalance the last classes
                class_num_list.append(int(class_sample_num * (1. / self.ratio)))
            else:
                class_num_list.append(class_sample_num)

        return class_num_list

    def get_idx_info(self):
        index_list = torch.arange(len(self.label))
        idx_info = []
        for i in range(self.n_cls):
            cls_indices = index_list[((self.label == i) & self.data_train_mask)]
            idx_info.append(cls_indices)
        return idx_info

    def split_semi_dataset(self):
        n_data = self._n_data
        class_num_list = self._class_num_list
        idx_info = self._idx_info

        new_idx_info = []
        _train_mask = idx_info[0].new_zeros(self.total_node, dtype=torch.bool)
        for i in range(self.n_cls):
            if n_data[i] > class_num_list[i]:
                cls_idx = torch.randperm(len(idx_info[i]))
                cls_idx = idx_info[i][cls_idx]
                cls_idx = cls_idx[:class_num_list[i]]
                new_idx_info.append(cls_idx)
            else:
                new_idx_info.append(idx_info[i])
            _train_mask[new_idx_info[i]] = True
        assert _train_mask.sum().long() == sum(class_num_list)
        assert sum([len(idx) for idx in new_idx_info]) == sum(class_num_list)

        return _train_mask


def init_data_few(self, val_per_class=30):
    indices = []
    y = self.data.y

    for i in range(self.num_cls):
        index = (y == i).nonzero().view(-1)
        index = index[torch.randperm(index.size(0))]
        indices.append(index)

    train_index = torch.cat([i[:self.args.label_per_class] for i in indices], dim=0)
    val_index = torch.cat([i[self.args.label_per_class:self.args.label_per_class + val_per_class] for i in indices],
                          dim=0)
    test_index = torch.cat([i[self.args.label_per_class + val_per_class:] for i in indices], dim=0)

    self.data_train_mask = pygutils.index_to_mask(train_index, size=self.num_nodes)
    self.data_val_mask = pygutils.index_to_mask(val_index, size=self.num_nodes)
    self.data_test_mask = pygutils.index_to_mask(test_index, size=self.num_nodes)
    self.data_unlabel_mask = ~self.data_train_mask

    self.class_num_list = torch.tensor([self.args.label_per_class for _ in range(self.num_cls)])


def data_mask(data):
    if data.imb_ratio == 50:
        data.train_mask, data.val_mask, data.test_mask = gen_masks(
        data.y,50, 30, 1)
    elif data.imb_ratio == 100:
        data.train_mask, data.val_mask, data.test_mask = gen_masks(
        data.y,100, 30, 1)
    elif data.imb_ratio == 10 or  data.imb_ratio == 20 or data.imb_ratio == 1:
        data.train_mask, data.val_mask, data.test_mask = gen_masks(
        data.y,20, 50, 1)
    return data.train_mask, data.val_mask, data.test_mask
def gen_masks(y: Tensor, train_per_class: int = 20, val_per_class: int = 30,
              num_splits: int = 20) -> Tuple[Tensor, Tensor, Tensor]:
    num_classes = int(y.max()) + 1
    train_mask = torch.zeros(y.size(0), num_splits, dtype=torch.bool)
    val_mask = torch.zeros(y.size(0), num_splits, dtype=torch.bool)
    test_mask = torch.zeros(y.size(0), num_splits, dtype=torch.bool)
    for c in range(num_classes):
        idx = (y == c).nonzero(as_tuple=False).view(-1)
        perm = torch.stack(
            [torch.randperm(idx.size(0)) for _ in range(num_splits)], dim=1)
        idx = idx[perm]

        train_idx = idx[:train_per_class]
        train_mask.scatter_(0, train_idx, True)
        val_idx = idx[train_per_class:train_per_class + val_per_class]
        val_mask.scatter_(0, val_idx, True)
        test_idx = idx[train_per_class + val_per_class : ]
        test_mask.scatter_(0, test_idx, True)
    return train_mask, val_mask, test_mask
