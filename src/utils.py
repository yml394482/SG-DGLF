import os
import os.path as osp
import random
import numpy as np
import scipy as sp
import torch
from scipy.sparse import csc_matrix
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch_geometric.utils import add_self_loops
from torch_sparse import SparseTensor

from src.args import parse_args
args = parse_args()

def set_random_seeds(random_seed=0):
    r"""Sets the seed for generating random numbers."""
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)



def reset(value):
    if hasattr(value, 'reset_parameters'):
        value.reset_parameters()
    else:
        for child in value.children() if hasattr(value, 'children') else []:
            reset(child)


def create_dirs(dirs):
    for dir_tree in dirs:
        sub_dirs = dir_tree.split("/")
        path = ""
        for sub_dir in sub_dirs:
            path = osp.join(path, sub_dir)
            os.makedirs(path, exist_ok=True)



def config2string(args):
    args_names, args_vals = enumerateConfig(args)
    st = ''
    for name, val in zip(args_names, args_vals):
        if val == False:
            continue
        st_ = "{}_{}_".format(name, val)
        st += st_

    return st[:-1]



def enumerateConfig(args):
    args_names = []
    args_vals = []
    for arg in vars(args):
        args_names.append(arg)
        args_vals.append(getattr(args, arg))

    return args_names, args_vals



def compute_accuracy(preds, labels, train_mask, val_mask, test_mask):

    train_preds = preds[train_mask]
    val_preds = preds[val_mask]
    test_preds = preds[test_mask]
    train_pred_list = train_preds.cpu().numpy()
    val_preds_list = val_preds.cpu().numpy()
    test_preds_list = test_preds.cpu().numpy()
    y_train_true = labels[train_mask].cpu().numpy()
    y_val_true = labels[val_mask].cpu().numpy()
    y_test_true = labels[test_mask].cpu().numpy()


    train_acc = (torch.sum(train_preds == labels[train_mask])).float() / ((labels[train_mask].shape[0]))
    val_acc = (torch.sum(val_preds == labels[val_mask])).float() / ((labels[val_mask].shape[0]))
    test_acc = (torch.sum(test_preds == labels[test_mask])).float() / ((labels[test_mask].shape[0]))


    train_bacc = balanced_accuracy_score(y_train_true,train_pred_list)
    val_bacc = balanced_accuracy_score(y_val_true,val_preds_list)
    test_bacc = balanced_accuracy_score(y_test_true,test_preds_list)

    train_f1 = f1_score(y_train_true,train_pred_list, average='macro')
    val_f1 =  f1_score(y_val_true,val_preds_list, average='macro')
    test_f1 = f1_score(y_test_true,test_preds_list, average='macro')

    train_acc = train_acc * 100
    val_acc = val_acc * 100
    test_acc = test_acc * 100

    train_bacc = train_bacc *100
    val_bacc = val_bacc * 100
    test_bacc = test_bacc * 100

    train_f1 = train_f1 * 100
    val_f1 = val_f1 * 100
    test_f1 = test_f1 * 100

    return train_acc, val_acc, test_acc,train_bacc,val_bacc,test_bacc,train_f1,val_f1,test_f1




# def masking(fold, data):
#
#         return train_mask = data.train_mask ; val_mask = data.val_mask ; test_mask = data.test_mask





def compute_representation(net, data, device):

    net.eval()
    reps = []

    data = data.to(device)
    with torch.no_grad():
        reps.append(net(data))

    reps = torch.cat(reps, dim=0)

    return reps
def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def process_adj(adj):
  """
  GPU版：解决权重叠加，不加自环，默认精度
  """
  # 1. 对称化
  # 此时如果原图有双向边 (i,j) 和 (j,i)，权重可能会叠加变成 2
  adj = adj.to_symmetric()

  # === 关键修改：解决权重叠加问题 ===
  # 强制将所有非零元素的值设为 1.0
  # 这相当于把图变回“无权图” (Binary Graph)，对齐旧代码逻辑
  adj = adj.fill_value(1.)

  # 注意：这里没有加 adj.fill_diag(1.)，严格遵守“不加自环”的要求
  # 2. 归一化 (D^-1/2 * A * D^-1/2)
  row, col, val = adj.coo()
  deg = adj.sum(dim=1)  # [N]

  deg_inv_sqrt = deg.pow(-0.5)
  deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)

  # 广播乘法
  val = val * deg_inv_sqrt[row] * deg_inv_sqrt[col]

  # 更新数值
  adj = adj.set_value(val, layout='coo')

  # 3. 转回 PyTorch 原生格式 (为了兼容 torch.sparse.mm)
  #adj = adj.to_torch_sparse_coo_tensor()

  return adj


def edge_index_to_pyg_sparse(edge_index, num_nodes):
  # 确保 edge_index 在 GPU
  if not edge_index.is_cuda:
    edge_index = edge_index.cuda()

  # 直接从 edge_index 创建，默认是 Float32
  adj = SparseTensor(row=edge_index[0], col=edge_index[1],
                     value=torch.ones(edge_index.size(1), device=edge_index.device),
                     sparse_sizes=(num_nodes, num_nodes))
  return adj
def edge_index_to_sparse_mx(edge_index, num_nodes):
    edge_weight = np.array([1] * len(edge_index[0]))
    adj = csc_matrix((edge_weight, (edge_index[0], edge_index[1])),
                     shape=(num_nodes, num_nodes)).tolil()
    return adj
def edge_index_to_torch_sparse(edge_index, num_nodes, device):
    """edge_index → PyTorch GPU 稀疏张量（COO 格式）"""
    # 可选：添加自环（如果原 process_adj 有此逻辑，保持一致）
    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32, device=device)
    # 构建稀疏张量（仅存储非零边，内存 O(E)）
    adj_sparse = torch.sparse_coo_tensor(
        edge_index, edge_weight,
        size=(num_nodes, num_nodes),
        device=device
    )
    return adj_sparse


def feature_propagation(adj, features,  K, alpha):

  features_prop = features.clone()

  for _ in range(K):
    features_prop = adj @ features_prop
    if alpha > 0:
      features_prop.mul_(1 - alpha)
      features_prop.add_(features, alpha=alpha)
  return features_prop

def normalize_adj(mx):
    """Row-column-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1/2).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.sparse.diags(r_inv)
    mx = r_mat_inv.dot(mx).dot(r_mat_inv)
    return mx
class EarlyStopping:
    def __init__(self, patience=10, min=0):
        """
        初始化早停机制
        :param patience: 容忍的无提升轮数
        :param min: 最小的变化值，只有当验证准确率变化超过此值时，才认为有提升
        """
        self.patience = patience
        self.min = min
        self.best_acc = -float('inf')  # 最佳验证准确率，初始值为负无穷
        self.counter = 0  # 当前未提升的周期数
        self.early_stop = False  # 是否启用早停机制

    def __call__(self, vaild_acc):
        """
        在每个 epoch 调用此函数，更新早停机制
        :param vaild_acc: 当前epoch的验证准确率
        :return: 是否需要停止训练
        """
        # 如果当前准确率比最佳准确率高，且变化大于min，则更新最佳准确率
        if vaild_acc > self.best_acc + self.min:
            self.best_acc = vaild_acc  # 更新最佳准确率
            self.counter = 0  # 重置计数器
        else:
            self.counter += 1  # 未提升，计数器加一
            if self.counter >= self.patience:
                self.early_stop = True  # 达到耐心限制，启用早停
        return self.early_stop
