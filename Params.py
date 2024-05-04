import argparse

# PPO的参数：arguements：参数
parser = argparse.ArgumentParser(description='Arguments for ppo_jssp')
# args for device  设备参数
parser.add_argument('--device', type=str, default="cuda", help='Number of jobs of instances')
# args for env 环境参数--工况
parser.add_argument('--n_j', type=int, default=10, help='Number of jobs of instance')#实例中工件数量
parser.add_argument('--n_m', type=int, default=5, help='Number of machines instance')#没有并行机的情况下实例中机器数量，也就是阶段的数量
# n_p = random.sample([i for i in range(1, 10)], n_m)
parser.add_argument('--n_p', type=int, default=[4,4,4,4,2], help='Number of process machines')#每个阶段并行机的数量（**）
# parser.add_argument('--n_p', type=int, default=[4]*10, help='Number of process machines')#每个阶段并行机的数量（**）
parser.add_argument('--rewardscale', type=float, default=0., help='Reward scale for positive rewards')
parser.add_argument('--init_quality_flag', type=bool, default=False, help='Flag of whether init state quality is 0, True for 0') #初始状态值标志
parser.add_argument('--low', type=int, default=40, help='LB of duration')   #每个工序随机时间的低限
parser.add_argument('--high', type=int, default=45, help='UB of duration')   #duration:工期  每个工序随机时间的高限
parser.add_argument('--np_seed_train', type=int, default=200, help='Seed for numpy for training')  #用于训练的seed   （训练集）
parser.add_argument('--np_seed_validation', type=int, default=200, help='Seed for numpy for validation')  #用于验证的seed
parser.add_argument('--torch_seed', type=int, default=600, help='Seed for torch')
parser.add_argument('--et_normalize_coef', type=int, default=1000, help='Normalizing constant for feature LBs (end time), normalization way: fea/constant')  #特征LBs（结束时间）的归一化常数，归一化方式：FEA/常数
parser.add_argument('--wkr_normalize_coef', type=int, default=100, help='Normalizing constant for wkr, normalization way: fea/constant')
# args for network  网络参数
parser.add_argument('--num_layers', type=int, default=3, help='No. of layers of feature extraction GNN including input layer')  #GNN特征提取层第*层 ，包括输入层
parser.add_argument('--neighbor_pooling_type', type=str, default='sum', help='neighbour pooling type')   #邻居池类型
parser.add_argument('--graph_pool_type', type=str, default='average', help='graph pooling type')  #图形池化类型
parser.add_argument('--input_dim', type=int, default=2, help='number of dimension of raw node features')   #原始节点特征的维数
parser.add_argument('--hidden_dim', type=int, default=64, help='hidden dim of MLP in fea extract GNN')  #在GNN有限元提取的mlp（多层感知机）中隐藏维度
parser.add_argument('--num_mlp_layers_feature_extract', type=int, default=2, help='No. of layers of MLP in fea extract GNN')#在GNN有限元提取的mlp的第*层
parser.add_argument('--num_mlp_layers_actor', type=int, default=2, help='No. of layers in actor MLP') #演员mlp的第*层
parser.add_argument('--hidden_dim_actor', type=int, default=32, help='hidden dim of MLP in actor')#演员mlp的隐藏维度
parser.add_argument('--num_mlp_layers_critic', type=int, default=2, help='No. of layers in critic MLP')#评论家mlp的第*层
parser.add_argument('--hidden_dim_critic', type=int, default=32, help='hidden dim of MLP in critic')#评论家mlp的隐藏维度
# args for PPO  PPO参数
parser.add_argument('--num_envs', type=int, default=16, help='No. of envs for training') #第*个训练环境,batch_size
parser.add_argument('--max_updates', type=int, default=3000, help='No. of episodes of each env for training')  #每个环境的训练次
parser.add_argument('--lr', type=float, default=2e-5, help='lr')  #学习率
parser.add_argument('--decayflag', type=bool, default=False, help='lr decayflag')
parser.add_argument('--decay_step_size', type=int, default=2000, help='decay_step_size')
parser.add_argument('--decay_ratio', type=float, default=0.9, help='decay_ratio, e.g. 0.9, 0.95')
parser.add_argument('--gamma', type=float, default=1, help='discount factor') #折扣因子
parser.add_argument('--k_epochs', type=int, default=1, help='update policy for K epochs') #周期K的更新策略
parser.add_argument('--eps_clip', type=float, default=0.2, help='clip parameter for PPO')#新旧策略相似程度处理办法用clip表示 ，这里就是PPO的clip参数
parser.add_argument('--vloss_coef', type=float, default=1, help='critic loss coefficient') #评论家损失系数
parser.add_argument('--ploss_coef', type=float, default=2, help='policy loss coefficient')  #策略损失系数
parser.add_argument('--entloss_coef', type=float, default=0.01, help='entropy loss coefficient')  #熵损失系数

configs = parser.parse_args()
