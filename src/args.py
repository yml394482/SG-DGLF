import argparse
from email.policy import default


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Cora", help="Cora, CiteSeer, PubMed")
    # masking
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument('--imb_ratio', type=float, default=10,help='Imbalance Ratio')
    parser.add_argument('--drope', type=float, default=0.35, help='drop egde %')
    parser.add_argument('--dropf', type=float, default=0.35, help='drop feature %')
    parser.add_argument('--Tw', type=float, default=0.13, help=' warm soft')
    # Encoder
    parser.add_argument("--dim", type=int, default=128, help="64,128,256")
    parser.add_argument("--layers", type=int, default=2, help="1,2,3")
    parser.add_argument('--n_head', type=int, default=8,help='the number of heads in GAT')
    parser.add_argument('--net', type=str, default='GCN',help='GCN,GAT,SAGE,SGC,PPNP,CHEB')
    parser.add_argument("--a", type=float, default=0.9,help="loss")
    parser.add_argument("--aa", type=float, default=0.2,help="featrue restart")
    parser.add_argument("--T", type=float, default=5,help="featrue prop")

    # optimization
    parser.add_argument("--epochs", '-e', type=int, default=2000, help="The number of epochs")
    parser.add_argument("--lr", '-lr', type=float, default=0.1, help="Learning rate. Default is 0.005.")
    parser.add_argument("--decay", type=float, default=5e-4, help="Learning rate. Default is 0.0001.")

    parser.add_argument("--threshold", type=float, default=None, help="Threshold value (optional)")
    parser.add_argument("--in-drop", type=float, default=0.6,
                        help="input feature dropout")
    parser.add_argument("--attn-drop", type=float, default=0.5,
                        help="attention dropout")


    return parser.parse_known_args()[0]
