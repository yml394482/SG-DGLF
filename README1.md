
Cora
python main.py --dataset Cora --repetitions 10 --imb_ratio 10 --net GCN --epochs 700 --drope 0.2 --aa 0.3 --T 5 --Tw 0.06 --lr 0.01 --a 0.9
CiteSeer
python main.py --dataset CiteSeer --repetitions 10 --imb_ratio 10 --net GCN --epochs 1000 --drope 0.2 --aa 0.3 --T 5 --Tw 0.2 --lr 0.01 --a 0.9
PubMed
python main.py --dataset PubMed --repetitions 10 --imb_ratio 10 --net GCN --epochs 500 --drope 0.3 --aa 0.2 --T 5 --Tw 0.15  --lr 0.01 --a 0.95
CS
python main.py --dataset CS --repetitions 10 --imb_ratio 10 --net GCN --epochs 300 --drope 0.7 --aa 0.9 --Tw 0.04 --dim 256 --lr 0.01 --a 0.9
Physics
python main.py --dataset Physics --repetitions 10 --imb_ratio 10 --net GCN --epochs 300 --drope 0.8 --aa 0.9 --Tw 0.05 --dim 128 --lr 0.001 --a 0.9
arxiv
python main.py --dataset arxiv --repetitions 10 --imb_ratio 10 --net GCN --epochs 300 --drope 0.3 --aa 0.4 --Tw 0.05 --dim 256 --lr 0.01 --a 0.9

