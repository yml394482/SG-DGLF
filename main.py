import random

import numpy as np

from src.args import parse_args
from src.utils import set_random_seeds
from models import Summer_Trainer
import torch
import warnings
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="dropout_adj",
    module="torch_geometric"
)
warnings.simplefilter("ignore")



def main():
    args = parse_args()
    set_random_seeds(2)
    torch.set_num_threads(2)
    embedder = Summer_Trainer(args)
    embedder.train()


if __name__ == "__main__":
    main()


















