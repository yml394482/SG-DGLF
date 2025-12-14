import statistics
import sys
import time
from operator import index
import random
import heapq
from typing import Union, List
import pickle

import torch
import torch_geometric.utils as pygutils
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.datasets import LINKXDataset, CoraFull
from torch_geometric.nn import LINKX
from torch_sparse import SparseTensor
import torch.nn as nn
from matplotlib import pyplot as plt
from scipy.special.cython_special import logit
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from torch.nn.functional import threshold
from websockets.legacy.framing import prepare_ctrl
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

from models.gat import GAT
from models.Imbalace import Imbalance
from models.Imbalace import data_mask
from models.transform import get_graph_drop_transform
from src.utils import EarlyStopping, edge_index_to_sparse_mx, process_adj, feature_propagation, edge_index_to_pyg_sparse
from collections import defaultdict, deque
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch.optim import Adam
import torch.nn.functional as F
import numpy as np
from copy import deepcopy
from src.utils import reset, set_random_seeds
from embedder import embedder
from src.data import Planetoid
import torch_geometric.transforms as T
from layers import GNN, Classifier
from src.loss_function import GCELoss
from models.diff import create_diff
from models.balanced_softmax import BalancedSoftmax, balanced_softmax_loss
import warnings
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
class Summer_Trainer(embedder):
    def __init__(self, args):
        embedder.__init__(self, args)
        self.args = args

    def _init_model(self,de):
        self.model = Summer(self.encoder, self.classifier).to(self.device)
    #    self.model = H2GNN(self.data,self.input_size,self.args.hidden,self.num_classes,0,2,self.device)
      #  self.model =self.model1
        self.transform1 = get_graph_drop_transform(drop_edge_p=de, drop_feat_p=self.args.dropf)
        self.optimizer = Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.decay)
     #   self.GAT = self.GAT_model.to(self.device)
        self.bsloss =BalancedSoftmax()
        self.gceloss = GCELoss(0.7)
        self.earlystop = EarlyStopping(200)


    def _init_dataset(self,r):
        if self.args.dataset == 'Cora' or self.args.dataset == 'CiteSeer' or self.args.dataset == 'PubMed':
            self.data = \
                Planetoid(self.path, self.args.dataset, transform=T.ToSparseTensor() , split='public',
                          ratio=self.args.imb_ratio)[0].to(
                    self.device)

        elif self.args.dataset in ['CS', 'Physics','roman-empire','arxiv','penn94','corafull']:
            if self.args.dataset in ['CS', 'Physics']:
                from torch_geometric.datasets import Coauthor
                transform = None
                self.dataset= Coauthor(self.path, self.args.dataset, transform=transform)
            elif self.args.dataset in ('roman-empire'):
                from torch_geometric.datasets import HeterophilousGraphDataset
                self.dataset = HeterophilousGraphDataset(name=self.args.dataset.capitalize(), root=self.path)
            elif self.args.dataset == 'arxiv':
                self.dataset = PygNodePropPredDataset(name="ogbn-arxiv", transform=None, root=self.path)
            elif self.args.dataset == 'penn94':
                self.dataset = LINKXDataset(root=self.path, name=self.args.dataset, transform=None)
            elif self.args.dataset == 'corafull':
                self.dataset = CoraFull(root=self.path, transform=T.NormalizeFeatures())

            self.data = self.dataset[0]

            if self.args.dataset == 'arxiv':
               self.data.y = self.data.y.reshape(1, -1)[0]

            edge_index = self.data.edge_index
            adj = SparseTensor(row=edge_index[0], col=edge_index[1], value=None,
                               sparse_sizes=( self.data.x.shape[0],  self.data.x.shape[0]))

            self.data.adj_t = adj
            self.data.imb_ratio = self.args.imb_ratio
            if self.args.dataset in ['CS', 'Physics','arxiv']:
                self.data.train_mask, self.data.val_mask, self.data.test_mask = data_mask(self.data)
            elif self.args.dataset in ['penn94','roman-empire']:
                self.data.train_mask = torch.as_tensor(self.data.train_mask[:, r % 5], dtype=torch.bool).clone()
                self.data.val_mask = torch.as_tensor(self.data.val_mask[:, r % 5], dtype=torch.bool).clone()
                self.data.test_mask = torch.as_tensor(self.data.test_mask[:, r % 5], dtype=torch.bool).clone()
                self.data.train_mask = Imbalance(self.args.dataset, self.data, self.args.imb_ratio).split_semi_dataset()
            elif self.args.dataset in ['corafull']:
                train_ratio = 0.1
                val_ratio = 0.4
                y_len = self.data.y.size(0)
                indices = torch.randperm(y_len)

                train_index = indices[:int(y_len * train_ratio)]
                val_index = indices[int(y_len * train_ratio):int(y_len * (train_ratio + val_ratio))]
                test_index = indices[int(y_len * (train_ratio + val_ratio)):]

                self.data.train_mask = pygutils.index_to_mask(train_index, size=self.data.num_nodes)
                self.data.val_mask = pygutils.index_to_mask(val_index, size=self.data.num_nodes)
                self.data.test_mask = pygutils.index_to_mask(test_index, size=self.data.num_nodes)
                self.class_num_list = torch.tensor(
                    [(self.data.y[self.data.train_mask] == i).sum().item() for i in range(70)])
                max_num, n_cls = max(self.class_num_list), len(self.class_num_list)

                self.sampling_list = max_num * torch.ones(n_cls) - self.class_num_list.clone().detach()

            if self.args.dataset in ['CS', 'Physics', 'arxiv']:
                self.data.train_mask, self.data.val_mask, self.data.test_mask = torch.squeeze(self.data.train_mask, 1), \
                        torch.squeeze(self.data.val_mask, 1), \
                        torch.squeeze(self.data.test_mask, 1)
                self.data.train_mask = Imbalance(self.args.dataset, self.data, self.args.imb_ratio).split_semi_dataset()

            self.data = self.data.to(self.device)
            self.data.train_mask, self.data.val_mask, self.data.test_mask = self.data.train_mask.to(self.device), \
                            self.data.val_mask.to(self.device), \
                            self.data.test_mask.to(self.device)

        self.train_mask, self.val_mask, self.test_mask = self.data.train_mask, self.data.val_mask, self.data.test_mask
        self.labels = deepcopy(self.data.y)
        self.running_train_mask = deepcopy(self.train_mask)
        # 找到每个少数类的节点
        n = len(self.running_train_mask)  # 假设所有掩码的长度相同
        # 初始化 unlabelmask 为全 True


        if self.args.dataset in ['CS', 'Physics','arxiv','corafull','penn94','roman-empire']:
            self.unlabelmask = ~(self.running_train_mask| self.val_mask)
        else:
            self.unlabelmask = np.ones(n, dtype=bool)
            # 更新 unlabelmask，选择那些不在训练集、验证集或测试集的数据
            self.unlabelmask = ~(self.running_train_mask | self.test_mask | self.val_mask)
        if self.args.dataset == 'Cora' or self.args.dataset == 'CiteSeer' or self.args.dataset == 'PubMed':
            row, col, edge_attr =self.data.adj_t.t().coo()
            edge_index = torch.stack([row, col], dim=0)
            self.data.edge_index =edge_index
        print("train_mask_num",self.running_train_mask.sum().item())


    import torch
    import torch.nn.functional as F
    import numpy as np

    # 假设 self.model, self.data, self.labels, self.running_train_mask,
    # self.unlabelmask, self.args, self.sampling_list 已经定义好了

    import torch
    import torch.nn.functional as F
    import numpy as np

    # 假设 self.model, self.data, self.labels, self.running_train_mask,
    # self.unlabelmask, self.args, self.sampling_list 已经在类的其他地方定义好了

    def generalize_function1(self, dataset, Tw, nodes_ever_labeled):
      """
      生成伪标签并计算相应的损失权重。
      修改后的版本：选择每个少数类中相似度最高的K个节点作为伪标签。
      """
      # 获取节点表示并归一化
      rep = self.model.encoder(self.data).detach()
      rep = F.normalize(rep, p=2, dim=1)
      device = rep.device

      labeled_centroid_list = []

      # 根据数据集名称动态设置类别相关的参数
      if dataset == 'PubMed':
        num_classes = 3
        minority_classes = [2]
      elif dataset == 'Cora':
        num_classes = 7
        minority_classes = [4, 5, 6]
      elif dataset == 'CiteSeer':
        num_classes = 6
        minority_classes = [3, 4, 5]
      elif dataset == 'Computers':
        num_classes = 10
        minority_classes = list(range(5, 10))
      elif dataset == 'CS':
        num_classes = 15
        minority_classes = list(range(8, 15))
      elif dataset == 'Physics':
        num_classes = 5
        minority_classes = [3, 4]
      elif dataset == 'arxiv':
        num_classes = 40
        minority_classes = list(range(19, 40))
      elif dataset == 'penn94':
        num_classes = 2
        minority_classes = [1]
      elif dataset == 'corafull':
        num_classes = 70
        sampling_list = self.sampling_list
        minority_classes = np.arange(70)
      else:
        raise ValueError(f"Dataset {dataset} not supported!")

      # 计算每个已标记类的质心
      for m in range(num_classes):
        m_mask = (self.labels == m) & self.running_train_mask
        m_rep = rep[m_mask]
        # 处理某个类在初始训练集中可能没有样本的情况
        if m_rep.shape[0] == 0:
          m_centroid = torch.zeros(rep.shape[1], device=device)
        else:
          m_centroid = m_rep.mean(dim=0)
        labeled_centroid_list.append(m_centroid)
      labeled_centroids = torch.stack(labeled_centroid_list).to(device)

      # 计算所有节点与各类质心的相似度
      similarity = F.softmax(torch.matmul(rep, labeled_centroids.T) / Tw, dim=1)
      values, hard_labels = similarity.max(dim=1)

      # 初始化伪标签，并用真实标签覆盖训练集部分
      y_train = hard_labels.clone()
      y_train[self.running_train_mask] = self.labels[self.running_train_mask]

      # 确定相似度阈值
      if self.args.threshold:
        threshold = self.args.threshold
      else:
        threshold = torch.mean(values[self.unlabelmask])

      true_indices = []
      for minority_class in minority_classes:
        # 1. 筛选出所有高置信度的候选节点
        high_confidence_mask = (y_train == minority_class) & self.unlabelmask & (values > threshold)
        high_confidence_indices = torch.nonzero(high_confidence_mask).squeeze()

        # 如果没有候选节点，则跳过
        if high_confidence_indices.numel() == 0:
          continue

        # 2. 关键修正：确保 high_confidence_indices 至少是一维的，以处理只有一个候选的情况
        if high_confidence_indices.dim() == 0:
          high_confidence_indices = high_confidence_indices.unsqueeze(0)

        # 3. 获取这些候选节点的相似度分数并排序，选择Top-K
        high_confidence_values = values[high_confidence_indices]
        _, sorted_indices_relative = torch.sort(high_confidence_values, descending=True)

        # 确定要选择的数量K
        num_to_select = 18
        if dataset == 'corafull':
          num_to_select = int(sampling_list[minority_class].item())

        # 从排序后的索引中选择前K个
        top_k_indices_relative = sorted_indices_relative[:num_to_select]

        # 获取最终的全局节点ID
        class_true_indices = high_confidence_indices[top_k_indices_relative]

        true_indices.append(class_true_indices)

      # 将所有少数类选出的节点ID合并
      if true_indices:
        true_indices = torch.cat(true_indices)
      else:
        true_indices = torch.tensor([], dtype=torch.long, device=device)

      # ---- 后续的掩码生成、权重计算、指标统计 ----

      # 生成新的训练掩码
      modified_boolean = torch.zeros_like(self.unlabelmask, dtype=torch.bool)
      if true_indices.numel() > 0:
        modified_boolean[true_indices] = True
      train_mask = modified_boolean | self.running_train_mask

      # 初始化损失权重张量，默认权重为1
      values_for_loss = torch.ones_like(values)

      num_right = 0
      num_worse = 0

      # 仅在有伪标签被选中的情况下，才进行统计和权重计算
      if true_indices.numel() > 0:
        # 统计伪标签正确率，并更新已标记节点集合
        for i in true_indices:
          nodes_ever_labeled.add(i.item())
          if self.labels[i].item() == y_train[i].item():
            num_right += 1
          else:
            num_worse += 1

        # 计算高斯衰减权重
        mean_prob = values[true_indices].mean()
        var_prob = values[true_indices].var()
        # 防止 var_prob 为0导致除零错误
        if var_prob < 1e-6:
          var_prob = 1e-6

        selected_values = values[true_indices]
        under_mask = selected_values < mean_prob

        under_indices = true_indices[under_mask]
        under_values = selected_values[under_mask]

        # 计算衰减系数并赋值
        if under_indices.numel() > 0:
          adjust_coeff = torch.exp(- (under_values - mean_prob).pow(2) / (2 * var_prob))
          values_for_loss[under_indices] = adjust_coeff


      cls = (values > threshold) & self.unlabelmask
      return train_mask, y_train, values_for_loss, threshold, cls, nodes_ever_labeled, num_right, num_worse
    def generalize_function(self, dataset, Tw):

        rep = self.model.encoder(self.data).detach()
        rep = F.normalize(rep, p=2, dim=1)
        device = rep.device
        labeled_centroid_list = []

        if dataset == 'PubMed':
            num_classes = 3
            minority_classes = [2]  # Pubmed的少数类是类2
            num_per_class = [20, 20, 2]  # 类0和1有20个节点，类2只有2个节点
        elif dataset == 'Cora':
            num_classes = 7
            minority_classes = [4, 5, 6]  # Cora的少数类是类4,5,6
            num_per_class = [20, 20, 20, 20, 2, 2, 2]  # 前四类有20个节点，后三类有2个节点
        elif dataset == 'CiteSeer':
            num_classes = 6
            minority_classes = [3, 4, 5]  # Citeseer的少数类是类3,4,5
            num_per_class = [20, 20, 20, 2, 2, 2]  # 前三类有20个节点，后三类有2个节点
        elif dataset == 'Computers':
            num_classes = 10
            minority_classes = [5, 6, 7, 8, 9]  # Citeseer的少数类是类3,4,5
            num_per_class = [20, 20, 20, 20, 20, 2, 2, 2, 2, 2]  # 前类有20个节点，后三类有2个节点
        elif dataset == 'CS':
            num_classes = 15
            minority_classes = [8, 9, 10, 11, 12, 13, 14]
            num_per_class = [20, 20, 20, 20, 20, 20, 20, 20, 2, 2, 2, 2, 2, 2, 2]
        elif dataset == 'Physics':
            num_classes = 5
            minority_classes = [3, 4]
            num_per_class = [20, 20, 20, 2, 2]
        elif dataset == 'arxiv':
            num_classes = 40
            minority_classes = [19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
            num_per_class = [20, 20, 20, 20, 20, 20, 20, 20,20, 20, 20, 20, 20, 20, 20, 20,
                             20, 20, 20, 20, 20, 20, 20, 20,20, 20, 20, 20, 20, 20, 20, 20,
                             2, 2, 2, 2, 2,2, 2, 2, 2, 2,2, 2, 2, 2, 2,2, 2, 2, 2, 2]
        elif dataset == 'penn94':
            num_classes = 2
            minority_classes = [1]
            num_per_class = [20, 2]
        elif dataset == 'corafull':
            num_classes = 70
            sampling_list =self.sampling_list
            minority_classes = np.arange(70)

        else:
            raise ValueError(f"Dataset {dataset} not supported!")

        # 计算每个类的质心
        for m in range(num_classes):
            m_mask = (self.labels == m) & self.running_train_mask  # 类 m 和训练数据的掩码
            m_rep = rep[m_mask]  # 获取该类的所有表示
            m_centroid = m_rep.mean(dim=0)  # 计算该类的均值
            labeled_centroid_list.append(m_centroid)
        labeled_centroids = torch.stack(labeled_centroid_list).to(device)

        # 计算每个节点的相似度
        similarity = F.softmax(torch.matmul(rep, labeled_centroids.T) / Tw, dim=1)
        values, hard_labels = similarity.max(dim=1)

        y_train = hard_labels
        y_train[self.running_train_mask] = self.labels[self.running_train_mask]

        if self.args.threshold :
            threshold = self.args.threshold
        else:
            threshold = torch.mean(values[self.unlabelmask])
        true_indices = []
        for minority_class in minority_classes:
            cls = (values > threshold)& self.unlabelmask
            boolean = (values >threshold) & (y_train == minority_class)& self.unlabelmask
            class_true_indices = torch.nonzero(boolean).squeeze()
            if class_true_indices.dim() == 0:
                continue
            # 确保每个少数类选择足够数量的节点
            if self.args.dataset not in ['corafull']:
                if class_true_indices.numel()  > 18:
                    random_indices = torch.randint(0, len(class_true_indices), (18,))
                    class_true_indices = class_true_indices[random_indices]
            else :

                if class_true_indices.numel() > int(sampling_list[minority_class].item()):
                    random_indices = torch.randint(0, len(class_true_indices), (int(sampling_list[minority_class].item()),))
                    class_true_indices = class_true_indices[random_indices]

            true_indices.append(class_true_indices)


        if true_indices:  # 如果 true_indices 列表非空
            true_indices = torch.cat(true_indices)
            # 2. 使用转换后的整数列表来更新集合

        # 生成修改后的训练掩码
        modified_boolean = torch.zeros_like(boolean, dtype=torch.bool)
        modified_boolean[true_indices] = True
        train_mask = modified_boolean | self.running_train_mask
        minority_mask = torch.zeros(modified_boolean.sum(), dtype=torch.bool, device=self.labels.device)
        values[~modified_boolean] = 1




        if(true_indices!=[]):
            mean_prob = values[true_indices].mean()
            var_prob = values[true_indices].var()
            # 提取选中的子张量
            selected_values = values[true_indices]
            # 计算子张量中大于/小于均值的掩码（形状：(N,)）
            above_mask = selected_values >= mean_prob  # 子张量中大于均值的位置
            under_mask = selected_values < mean_prob  # 子张量中小于均值的位置
            # 定位原始values中需要修改的位置（用true_indices筛选）
            above_indices = true_indices[above_mask]  # 原始索引中，对应子张量大于均值的位置
            under_indices = true_indices[under_mask]
            under_values = selected_values[under_mask] # 原始索引中，对应子张量小于均值的位置
            #adjust_coeff = under_values * torch.exp(- (under_values  - mean_prob) ** 2 / (2  * var_prob))
            adjust_coeff = 1 * torch.exp(- (under_values - mean_prob) ** 2 / (2 * var_prob))
           # values[above_indices] = selected_values[above_mask]#等价于保持原值（可省略）
            values[above_indices] = 1  # 等价于保持原值（可省略）
            values[under_indices] =  adjust_coeff  # 小于均值的元素减半


        return train_mask, y_train, values,threshold, cls


    def plot_comparison(self,experiments_data):
      if not experiments_data:
        print("No experiment data to plot.")
        return

      fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

      # --- 图1：对比累计利用率 ---
      ax1.set_title(' Utilization Rate', fontsize=16)
      ax1.set_xlabel('Training Epochs', fontsize=14)
      ax1.grid(True, which='both', linestyle='--', linewidth=0.5)


      for name, data in experiments_data.items():
        utilization = data.get('utilization', [])
        if utilization:
          epochs = list(range(1, len(utilization) + 1))
          ax1.plot(epochs, utilization, marker='', linestyle='-', label=name)

      ax1.legend(fontsize=12)

      ax2.set_title('Pseudo Accuracy', fontsize=16)
      ax2.set_xlabel('Epochs', fontsize=14)
      ax2.grid(True, which='both', linestyle='--', linewidth=0.5)


      for name, data in experiments_data.items():
        accuracy = data.get('accuracy', [])
        if accuracy:
          epochs = list(range(1, len(accuracy) + 1))

          accuracy_percent = [x for x in accuracy]
          ax2.plot(epochs, accuracy_percent, marker='', linestyle='-', label=name)

      ax2.legend(fontsize=12)

      fig.tight_layout(pad=3.0)
      plt.show()
    def get_prop_feature(self, x, edge_index, T,alpha):
        adj = edge_index_to_pyg_sparse(edge_index, x.shape[0])
        adj = process_adj(adj)

        x_prop = feature_propagation(adj,x, T, alpha)
        return x_prop

    def begintrain(self, r,TT,aa,a,Tw):
        pt = 0
        best_val_acc = 0.0
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        prop_data = self.data.clone()
        for epoch in range(self.args.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            T = random.uniform(0,TT)
            T = int(T)
            grapharugment=self.transform1(self.data)
            prop_data.adj_t=grapharugment.adj_t
            prop_data.edge_index=grapharugment.edge_index
            x_prop = self.get_prop_feature(prop_data.x, prop_data.edge_index.to(device), T, aa).detach()
            prop_data.x = x_prop
            train_mask, y_train,w, filter,cls= self.generalize_function(self.args.dataset,Tw)
            logits, hard_labels = self.model.cls(self.data)
            #logits = self.model(self.data.x.to(device), self.data.edge_index.to(device))
            logits2,hard_labels2 = self.model.cls(prop_data)
           # loss1 = F.cross_entropy(logits[train_mask], y_train[train_mask])
            loss1 = F.cross_entropy(logits[train_mask], y_train[train_mask],reduction='none')
            weight_loss = w[train_mask] * loss1;
            loss1 = weight_loss.mean();
            #loss1 = F.cross_entropy(logits[self.running_train_mask],self.labels[self.running_train_mask])  # +5*enloss

            loss2 = self.gceloss(logits2[train_mask], y_train[train_mask],w[train_mask])  # +5*enloss
           # loss2 = F.cross_entropy(logits2[train_mask], y_train[train_mask], reduction='none')
           # weight_loss = w[train_mask] * loss2;
           # loss2 = weight_loss.mean();
           # loss =loss1
            loss =  (1-a)*loss2+a*loss1
            loss.backward()
            self.optimizer.step()
            self.model.eval()
            with torch.no_grad():
                logits = self.model.cls(self.data)[0]  # 获取logits
                valid_pred = logits[self.data.val_mask].max(1)[1]
                valid_acc = valid_pred.eq(
                    self.data.y[self.data.val_mask]).sum().item() / self.data.val_mask.sum().item()
                valid_pred = valid_pred.clone().cpu().numpy()
                y_true = self.data.y.cpu().numpy()

                valid_f1_macro = f1_score( y_true[self.data.val_mask.cpu().numpy()] , valid_pred, average='macro')

            if (valid_acc+valid_f1_macro)/2 >= best_val_acc:
                best_val_acc = (valid_acc+valid_f1_macro)/2
                torch.save(self.model.state_dict(),self.args.dataset+'model')
                test_pred = logits[self.data.test_mask].max(1)[1]
                test_acc = test_pred.eq(
                  self.data.y[self.data.test_mask]).sum().item() / self.data.test_mask.sum().item()
                y_pred = logits[self.data.test_mask].max(1)[1].cpu().numpy()
                bacc = balanced_accuracy_score(y_true[self.data.test_mask.cpu().numpy()], y_pred)

                print(f'Epoch: {epoch:03d}, Valid Acc: {valid_acc:.4f}, Test Acc: {test_acc:.4f} ,Test bacc: {bacc:.4f}(Best)')
                pt+=0
               # self.huatu(epoch)
            else:
                pt+=1
           # if pt == 5000:
            #    print("early stopping!")
              #  break


    def huatu(self,epoch):
        # ----------------- 数据准备部分 (保持不变) -----------------
        # 加载模型
        self.model.load_state_dict(torch.load(self.args.dataset + 'model', map_location='cpu'))
        # 获取编码特征
        re1 = self.model.encoder(self.data).detach()
        # 转换为numpy数组
        re1 = re1.cpu().numpy()
        y_true = self.data.y.cpu().numpy()

        # TSNE降维 (保持不变)
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        reduced_emb = tsne.fit_transform(re1)

        # ----------------- 绘图部分 (核心修改) -----------------

        # 1. 设置画布
        # 图片看起来是宽屏的，设置一个合适的比例
        plt.figure(figsize=(10, 8))

        # 2. 获取颜色
        # tab20 颜色板非常接近你提供的图片风格
        colors = plt.cm.tab20.colors
        unique_classes = np.unique(y_true)

        # 3. 循环绘制散点
        for i, cls in enumerate(unique_classes):
          mask = (y_true == cls)
          color_idx = i % len(colors)

          plt.scatter(
            reduced_emb[mask, 0],
            reduced_emb[mask, 1],
            c=[colors[color_idx]],  # 颜色
            s=60,  # 点的大小：根据图片调整，比之前稍大一点
            alpha=0.7,  # 透明度：让重叠部分看起来更柔和
            marker='o',  # 关键：统一使用圆形，图片中没有方块或三角
            edgecolors='none',  # 关键：去掉黑色边框，实现"扁平化"风格
            label=f'Class {cls}'  # 标签保留，但默认不显示图例以匹配图片
          )

        # 4. 关键样式调整：移除所有坐标轴、边框和刻度
        plt.axis('off')

        # (可选) 如果你需要完全去掉图片边缘的留白，可以使用下面的设置
        plt.gca().xaxis.set_major_locator(plt.NullLocator())
        plt.gca().yaxis.set_major_locator(plt.NullLocator())

        # 5. 保存设置
        # 使用 bbox_inches='tight' 和 pad_inches=0 来去除所有白边
        save_path = f'_tsne_clean_{epoch}.pdf'  # 建议保存为png或pdf
        plt.savefig(
          save_path,
          dpi=300,
          bbox_inches='tight',
          pad_inches=0,  # 去除边缘留白
          transparent=True  # 背景透明 (如果希望背景是白色，设为False)
        )

        print(f"Clean t-SNE plot saved to: {save_path}")

        # 显示图像
        plt.show()
        plt.close()


    def plot_metrics_vs_epoch(self,
            epochs: Union[List[int], np.ndarray],
            similarity_list: Union[List[float], np.ndarray],
            bacc_list: Union[List[float], np.ndarray],
            title: str = "Metrics vs Epoch",
            xlabel: str = "Epoch",
            similarity_label: str = "Average Similarity",
            bacc_label: str = "BACC",
            save_path: str = None,
            show_plot: bool = True,
            smooth: bool = False,
            window_size: int = 5
    ) -> None:
        """
        绘制相似度和BACC随训练轮次的变化曲线

        参数:
            epochs: 训练轮次列表
            similarity_list: 相似度值列表
            bacc_list: BACC值列表
            title: 图表标题
            xlabel: x轴标签
            similarity_label: 相似度曲线标签
            bacc_label: BACC曲线标签
            save_path: 图片保存路径，若为None则不保存
            show_plot: 是否显示图表
            smooth: 是否对曲线进行平滑处理
            window_size: 平滑窗口大小
        """
        # 确保输入数据格式一致
        epochs = np.array(epochs)
        similarity_list = np.array(similarity_list)
        bacc_list = np.array(bacc_list)

        # 创建图表
        plt.figure(figsize=(12, 7))

        # 绘制相似度曲线 (蓝色)
        if smooth and len(similarity_list) > window_size:
            weights = np.ones(window_size) / window_size
            smoothed_similarity = np.convolve(similarity_list, weights, mode='valid')
            epochs_smoothed = epochs[window_size // 2: len(epochs) - window_size // 2 + 1]
            plt.plot(epochs_smoothed, smoothed_similarity, 'b-', linewidth=2, label=similarity_label)
            # 绘制原始数据点
            plt.scatter(epochs, similarity_list, color='blue', alpha=0.3, s=20)
        else:
            plt.plot(epochs, similarity_list, 'b-', linewidth=2, label=similarity_label)
            plt.scatter(epochs, similarity_list, color='blue', alpha=0.5, s=30)

        # 绘制BACC曲线 (红色)
        if smooth and len(bacc_list) > window_size:
            weights = np.ones(window_size) / window_size
            smoothed_bacc = np.convolve(bacc_list, weights, mode='valid')
            epochs_smoothed = epochs[window_size // 2: len(epochs) - window_size // 2 + 1]
            plt.plot(epochs_smoothed, smoothed_bacc, 'r-', linewidth=2, label=bacc_label)
            # 绘制原始数据点
            plt.scatter(epochs, bacc_list, color='red', alpha=0.3, s=20)
        else:
            plt.plot(epochs, bacc_list, 'r-', linewidth=2, label=bacc_label)
            plt.scatter(epochs, bacc_list, color='red', alpha=0.5, s=30)

        # 添加装饰元素
        plt.title(title, fontsize=16)
        plt.xlabel(xlabel, fontsize=14)
        plt.ylabel("Metric Value", fontsize=14)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend(fontsize=12)

        # 添加趋势指示
        if len(similarity_list) > 1:
            last_10_sim = similarity_list[-10:] if len(similarity_list) >= 10 else similarity_list
            sim_trend = "上升" if np.mean(last_10_sim) > np.mean(similarity_list[:len(last_10_sim)]) else "下降"

            last_10_bacc = bacc_list[-10:] if len(bacc_list) >= 10 else bacc_list
            bacc_trend = "上升" if np.mean(last_10_bacc) > np.mean(bacc_list[:len(last_10_bacc)]) else "下降"

            plt.figtext(0.7, 0.01, f"最近趋势: Similarity {sim_trend}, BACC {bacc_trend}",
                        ha="right", bbox=dict(facecolor='lightgray', alpha=0.5), fontsize=12)

        # 优化图表显示
        plt.tight_layout()

        # 保存图片
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        # 显示图表
        if show_plot:
            plt.show()
        else:
            plt.close()
    def seed_everything(self,seed):
        torch.cuda.empty_cache()
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        random.seed(seed)
        np.random.seed(seed)



    def train(self):
                            avg_test_acc, avg_test_bacc, avg_test_f1,avg_test_auc_roc = [], [], [], []
                            a_list = []
                            #for repetition in range(self.args.repetitions):
                            for repetition in range(10):
                                self.seed =0
                                self.seed_everything((self.seed+repetition))
                                self._init_dataset(repetition)
                                input_size = self.data.x.size(1)
                                rep_size = self.hidden_layers[-1]
                                self.unique_labels = self.data.y.unique()
                                self.num_classes = len(self.unique_labels)
                                self.encoder = GNN([input_size] + self.hidden_layers)
                                self.classifier = Classifier(rep_size, self.num_classes)
                                self.diff = create_diff(self.data.x.size(1), self.args.dim, self.num_classes, dropout=0)
                                self._init_model(self.args.drope)
                                ms = self.begintrain(repetition,self.args.T,self.args.aa,self.args.a,self.args.Tw)
                                n = repetition
                                acc , bacc , f1, auc_roc = self.test()
                                avg_test_acc.append(acc)
                                avg_test_bacc.append(bacc)
                                avg_test_f1.append(f1)
                                avg_test_auc_roc.append(auc_roc)
                                a_list .append(ms)
                            acc_CI = statistics.stdev(avg_test_acc)  # 计算准确率的标准差
                            bacc_CI = statistics.stdev(avg_test_bacc)  # 计算平衡准确率的标准差
                            f1_CI = statistics.stdev(avg_test_f1)
                         #   auc_roc_CI = statistics.stdev(avg_test_f1)
                            auc_roc_CI = 0.0
                            # 计算F1分数的标准差
                            avg_acc = statistics.mean(avg_test_acc)
                            avg_bacc = statistics.mean(avg_test_bacc)
                            avg_f1 = statistics.mean(avg_test_f1)
                          #  avg_auc_roc = statistics.mean(avg_test_auc_roc)
                            avg_auc_roc = 0.0
                           # print(avg_test_acc, avg_test_bacc,avg_test_f1,a_list)
                           # print( 'avg_acc', avg_acc, acc_CI, 'avg_bacc', avg_bacc, bacc_CI, 'avg_f1', avg_f1, f1_CI, 'avg_auc_roc', avg_auc_roc, auc_roc_CI)

                            print('avg_acc',avg_acc, acc_CI,'avg_bacc' ,avg_bacc, bacc_CI,'avg_f1' ,avg_f1, f1_CI)

                            self.save_results_to_file(f'test.txt',
                                                      f'avg_acc {avg_acc} {acc_CI}',
                                                      f'avg_bacc {avg_bacc} {bacc_CI}',
                                                      f'avg_f1 {avg_f1} {f1_CI}',
                                                      f'avg_auc_roc {avg_auc_roc} {auc_roc_CI}')


    def save_results_to_file(self,file_path, *args):
        """将多个对象保存到指定文件中，支持换行符分隔不同内容"""
        try:
            with open(file_path, 'a') as f:
                for arg in args:
                    if isinstance(arg, str) and arg.strip() == '\n':
                        f.write('\n')  # 处理单独的换行符
                    else:
                        f.write(str(arg))
                        f.write('\n')  # 每行结束添加换行符
            print(f"结果已保存到 {file_path}")
        except Exception as e:
            print(f"保存文件时出错: {e}")
    def test(self):

        self.model.load_state_dict(torch.load(  self.args.dataset+'model', map_location='cpu'))
        with torch.no_grad():
            self.model.eval()
            logits, _ = self.model.cls(self.data)
           # logits = self.model(self.data.x.to(), self.data.edge_index.to())


        for _, mask in enumerate([self.data.train_mask, self.data.val_mask, self.data.test_mask]):
            pred = logits[mask].max(1)[1]
            y_pred = pred.cpu().numpy()
            y_true = self.data.y[mask].cpu().numpy()
            acc = pred.eq(self.data.y[mask]).sum().item() / mask.sum().item()
            bacc = balanced_accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='macro')
            y_true = self.data.y[mask].cpu().numpy()  # 真实标签
            y_prob = torch.softmax(logits[mask], dim=1).cpu().numpy()  # 获取每个类别的预测概率
            # 对于多分类问题，使用一对多方式计算AUC
           # auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')

            auc = 0.0
        return acc ,bacc ,f1,auc

        print("acc", accs, "baccs", baccs, "f1s", f1s)




class Summer(nn.Module):
    def __init__(self, encoder, classifier):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier

        self.reset_parameters()

    def forward(self, x):
        out = self.encoder(x)
        logits, predictions = self.classifier(out)
        return logits, predictions

    def cls(self, x):
        return self.forward(x)

    def reset_parameters(self):
        reset(self.encoder)
        reset(self.classifier)




def sample_mask(idx, l):
    """Create mask."""
    mask = torch.zeros(l)
    mask[idx] = 1
    return torch.as_tensor(mask, dtype=torch.bool)

