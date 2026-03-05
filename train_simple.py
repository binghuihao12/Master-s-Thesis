"""
================================================================================
简化训练启动文件 - train_simple.py
================================================================================

功能说明：
    本文件是一个简化的PPO强化学习训练脚本，用于解决作业车间调度问题(JSSP)。
    只需修改 main() 函数中的参数配置即可开始训练，无需手动修改配置文件。
    
主要特性：
    1. 自动生成验证集数据
    2. 参数集中配置，一目了然
    3. 自动保存模型和训练日志
    4. 训练过程可视化（生成loss、Vloss、reward、vali_reward曲线图）

使用方法：
    1. 修改 main() 函数中的 TrainConfig 参数
    2. 运行命令: python train_simple.py

输出文件：
    - 模型文件: ./MyNetwork/{n_j}_{n_m}_{low}_{high}.pth
    - 训练日志: ./Genfile/log_{n_j}_{n_m}_{时间}.txt
    - 验证日志: ./Genfile/vali_{n_j}_{n_m}_{时间}.txt
    - 训练曲线: ./Genfile/fig_{n_j}_{n_m}__{时间}.png

作者：基于L2D项目简化
================================================================================
"""

import os
import sys
import numpy as np
import torch
import random
from datetime import datetime
from copy import deepcopy
import matplotlib.pyplot as plt

from JSSP_Env import SJSSP
from uniform_instance_gen import uni_instance_gen
from models.actor_critic import ActorCritic
from mb_agg import g_pool_cal, aggr_obs
from agent_utils import eval_actions, select_action
from validation import validate


#验证完毕，正确
class TrainConfig:
    """
    训练配置类
    
    该类封装了所有训练相关的参数，包括：
    - 问题规模参数（工件数、机器数等）
    - PPO算法参数（学习率、折扣因子等）
    - 神经网络结构参数（隐藏层维度、层数等）
    - 训练流程参数（验证间隔、输出路径等）
    
    使用示例：
        config = TrainConfig(
            n_j=20,      # 20个工件
            n_m=5,       # 5台机器
            low=40,      # 工序时间下限
            high=45,     # 工序时间上限
        )
    """
    
    def __init__(
        self,
        # ==================== 问题规模参数 ====================
        n_j=20,                    # 工件数量 (Number of Jobs)
                                   # 表示调度问题中有多少个工件需要加工
        
        n_m=5,                     # 机器数量/工序数 (Number of Machines)
                                   # 每个工件需要经过多少道工序（每道工序对应一台机器）
        
        n_p=None,                  # 每阶段并行机数量 (Number of Parallel machines)
                                   # 例如 [4,4,4,4,2] 表示5个阶段分别有4,4,4,4,2台并行机
                                   # 如果为None，默认每个阶段有4台并行机
        
        low=40,                    # 工序加工时间下限 (Lower bound of duration)
                                   # 每个工序的最短加工时间
        
        high=45,                   # 工序加工时间上限 (Upper bound of duration)
                                   # 每个工序的最长加工时间
                                   # 实际加工时间在[low, high]范围内随机生成
        
        # ==================== 训练参数 ====================
        num_envs=8,                # 并行环境数量 (Number of parallel environments)
                                   # 同时运行多少个独立的调度环境
                                   # 类似于batch_size，越大训练越稳定但内存消耗越大
        
        max_updates=3000,          # 最大更新次数 (Maximum number of updates)
                                   # 训练的总轮数，每轮会完成一个完整的调度方案
        
        lr=2e-5,                   # 学习率 (Learning Rate)
                                   # 控制神经网络参数更新的步长
                                   # 太大可能不收敛，太小训练太慢
        
        gamma=1,                   # 折扣因子 (Discount Factor)
                                   # 用于计算累积奖励，γ=1表示未来奖励不打折
                                   # 范围[0,1]，越大越重视长期奖励
        
        k_epochs=1,                # PPO更新轮数 (K epochs for PPO update)
                                   # 每次收集数据后，用这些数据更新网络的次数
        
        eps_clip=0.2,              # PPO裁剪参数 (Clip parameter for PPO)
                                   # 限制策略更新的幅度，防止更新过大导致不稳定
                                   # 典型值0.1~0.3
        
        # ==================== 神经网络结构参数 ====================
        num_layers=3,              # GNN层数 (Number of GNN layers)
                                   # 图神经网络特征提取的层数
                                   # 包括输入层，所以实际隐藏层是num_layers-1层
        
        hidden_dim=64,             # 隐藏层维度 (Hidden dimension)
                                   # GNN中间层的特征维度
        
        hidden_dim_actor=32,       # Actor网络隐藏维度
                                   # 策略网络(演员)的隐藏层大小
        
        hidden_dim_critic=32,      # Critic网络隐藏维度
                                   # 价值网络(评论家)的隐藏层大小
        
        num_mlp_layers_feature_extract=2,  # 特征提取MLP层数
                                            # GNN中多层感知机的层数
        
        num_mlp_layers_actor=2,    # Actor的MLP层数
        
        num_mlp_layers_critic=2,   # Critic的MLP层数
        
        input_dim=2,               # 输入特征维度
                                   # 节点特征的维度，通常包含加工时间等信息
        
        neighbor_pooling_type='sum',  # 邻居聚合方式
                                       # 可选: 'sum', 'average', 'max'
                                       # 决定如何聚合邻居节点的信息
        
        graph_pool_type='average',    # 图池化方式
                                       # 可选: 'average', 'sum', 'max'
                                       # 决定如何将整个图的信息聚合成一个向量
        
        # ==================== 损失函数权重 ====================
        vloss_coef=1,              # 价值损失系数 (Value loss coefficient)
                                   # 价值网络损失在总损失中的权重
        
        ploss_coef=2,              # 策略损失系数 (Policy loss coefficient)
                                   # 策略网络损失在总损失中的权重
        
        entloss_coef=0.01,         # 熵损失系数 (Entropy loss coefficient)
                                   # 熵正则化项的权重，鼓励探索
        
        # ==================== 验证参数 ====================
        vali_interval=20,          # 验证间隔 (Validation interval)
                                   # 每训练多少轮进行一次验证
        
        vali_size=100,             # 验证集大小 (Validation set size)
                                   # 验证集中包含多少个调度实例
        
        # ==================== 设备和随机种子 ====================
        device='cuda',             # 计算设备
                                   # 'cuda' 使用GPU加速
                                   # 'cpu' 使用CPU
        
        torch_seed=600,            # PyTorch随机种子
                                   # 固定随机性，保证实验可复现
        
        np_seed_train=200,         # NumPy训练随机种子
        
        np_seed_validation=200,    # NumPy验证随机种子
        
        # ==================== 输出路径 ====================
        output_dir='./Genfile',    # 日志输出目录
                                   # 训练日志和图像保存位置
        
        model_dir='./MyNetwork',   # 模型保存目录
                                   # 训练好的模型参数保存位置
    ):
        """
        初始化训练配置
        将所有参数保存为实例属性，方便后续访问
        """
        # 问题规模参数
        self.n_j = n_j
        self.n_m = n_m
        # 如果没有指定n_p，默认每个阶段有4台并行机
        self.n_p = n_p if n_p is not None else [4] * n_m
        self.low = low
        self.high = high
        
        # 训练参数
        self.num_envs = num_envs
        self.max_updates = max_updates
        self.lr = lr
        self.gamma = gamma
        self.k_epochs = k_epochs
        self.eps_clip = eps_clip
        
        # 网络结构参数
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.hidden_dim_actor = hidden_dim_actor
        self.hidden_dim_critic = hidden_dim_critic
        self.num_mlp_layers_feature_extract = num_mlp_layers_feature_extract
        self.num_mlp_layers_actor = num_mlp_layers_actor
        self.num_mlp_layers_critic = num_mlp_layers_critic
        self.input_dim = input_dim
        self.neighbor_pooling_type = neighbor_pooling_type
        self.graph_pool_type = graph_pool_type
        
        # 损失权重
        self.vloss_coef = vloss_coef
        self.ploss_coef = ploss_coef
        self.entloss_coef = entloss_coef
        
        # 验证参数
        self.vali_interval = vali_interval
        self.vali_size = vali_size
        
        # 设备和种子
        self.device = device
        self.torch_seed = torch_seed
        self.np_seed_train = np_seed_train
        self.np_seed_validation = np_seed_validation
        
        # 输出路径
        self.output_dir = output_dir
        self.model_dir = model_dir

#与原代码一致
class Memory:
    """
    经验回放缓冲区 (Experience Replay Buffer)
    
    用于存储训练过程中的经验数据，包括：
    - 状态信息：邻接矩阵(adj)、节点特征(fea)、候选动作(candidate)、掩码(mask)
    - 动作信息：选择的动作(a_mb)、动作的对数概率(logprobs)
    - 奖励信息：即时奖励(r_mb)、是否终止(done_mb)
    
    这些数据将用于PPO算法的策略更新。
    
    工作原理：
    1. 在环境交互过程中，将每一步的数据存入Memory
    2. 一个episode结束后，用Memory中的数据更新策略网络
    3. 更新完成后，清空Memory，准备下一个episode
    """
    
    def __init__(self):
        """初始化所有存储列表"""
        # 状态相关
        self.adj_mb = []        # 邻接矩阵批次 (Adjacency matrix batch)
                                # 表示调度问题的图结构
        
        self.fea_mb = []        # 节点特征批次 (Feature matrix batch)
                                # 每个工序的特征（如加工时间、剩余工序数等）
        
        self.candidate_mb = []  # 候选动作批次 (Candidate actions batch)
                                # 当前可选的工序
        
        self.mask_mb = []       # 掩码批次 (Mask batch)
                                # 标记哪些工序已被调度
        
        # 动作相关
        self.a_mb = []          # 动作批次 (Action batch)
                                # 实际选择的动作（工序索引）
        
        self.logprobs = []      # 动作对数概率批次
                                # 选择该动作的概率的对数值
        
        # 奖励相关
        self.r_mb = []          # 奖励批次 (Reward batch)
                                # 每步获得的即时奖励
        
        self.done_mb = []       # 终止标志批次 (Done flag batch)
                                # 标记episode是否结束
    
    def clear_memory(self):
        """
        清空所有存储的数据
        
        在每次策略更新后调用，为新的一轮数据收集做准备
        """
        del self.adj_mb[:]
        del self.fea_mb[:]
        del self.candidate_mb[:]
        del self.mask_mb[:]
        del self.a_mb[:]
        del self.r_mb[:]
        del self.done_mb[:]
        del self.logprobs[:]


class SimplePPO:
    """
    简化的PPO算法实现 (Proximal Policy Optimization)
    
    PPO是一种策略梯度强化学习算法，主要特点：
    1. 使用"裁剪"技术限制策略更新幅度，保证训练稳定性
    2. 采用Actor-Critic架构，同时学习策略和价值函数
    3. 支持多次小批量更新，提高样本利用效率
    
    核心组件：
    - policy: 当前策略网络（Actor-Critic）
    - policy_old: 旧策略网络，用于计算重要性采样比率
    - optimizer: Adam优化器
    
    主要方法：
    - update(): 使用收集的经验更新策略网络
    """
    
    def __init__(self, config: TrainConfig):
        """
        初始化PPO算法
        
        参数：
            config: TrainConfig实例，包含所有训练配置
        """
        self.config = config
        self.device = torch.device(config.device)  # 计算设备
        self.gamma = config.gamma                    # 折扣因子
        self.eps_clip = config.eps_clip              # PPO裁剪参数
        self.k_epochs = config.k_epochs              # 更新轮数
        
        # 创建Actor-Critic策略网络
        # Actor: 输出动作概率分布
        # Critic: 估计状态价值
        self.policy = ActorCritic(
            n_j=config.n_j,
            n_m=config.n_m,
            num_layers=config.num_layers,
            learn_eps=False,
            neighbor_pooling_type=config.neighbor_pooling_type,
            input_dim=config.input_dim,
            hidden_dim=config.hidden_dim,
            num_mlp_layers_feature_extract=config.num_mlp_layers_feature_extract,
            num_mlp_layers_actor=config.num_mlp_layers_actor,
            hidden_dim_actor=config.hidden_dim_actor,
            num_mlp_layers_critic=config.num_mlp_layers_critic,
            hidden_dim_critic=config.hidden_dim_critic,
            device=self.device,
        )
        
        # 复制一份作为"旧策略"
        # PPO需要计算新旧策略的比率，所以需要保存旧策略
        self.policy_old = deepcopy(self.policy)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Adam优化器，用于更新网络参数
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.lr)
        #学习率调度器
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,  # 关联的Adam优化器
            step_size=2000,  # 每训练2000轮（更新步），学习率衰减一次
            gamma=0.9  # 衰减系数：每次衰减为当前学习率的90%
        )
        # 均方误差损失，用于价值网络的训练
        self.V_loss_2 = torch.nn.MSELoss()
    
    def update(self, memories, n_tasks, g_pool):
        """
        使用收集的经验更新策略网络
        
        这是PPO算法的核心，主要步骤：
        1. 计算折扣累积奖励（回报）
        2. 标准化奖励
        3. 多轮更新：
           - 计算优势函数
           - 计算PPO损失（裁剪的目标函数）
           - 计算价值损失
           - 计算熵损失
           - 反向传播更新参数
        
        参数：
            memories: 经验列表，每个环境一个Memory对象
            n_tasks: 任务总数（工件数×工序数）
            g_pool: 图池化类型
        
        返回：
            loss: 总损失
            v_loss: 价值损失
        """
        # 获取损失函数权重
        vloss_coef = self.config.vloss_coef    # 价值损失权重
        ploss_coef = self.config.ploss_coef    # 策略损失权重
        entloss_coef = self.config.entloss_coef  # 熵损失权重
        
        # 存储所有环境的数据
        rewards_all_env = []           # 所有环境的奖励
        adj_mb_t_all_env = []          # 所有环境的邻接矩阵
        fea_mb_t_all_env = []          # 所有环境的特征
        candidate_mb_t_all_env = []    # 所有环境的候选动作
        mask_mb_t_all_env = []         # 所有环境的掩码
        a_mb_t_all_env = []            # 所有环境的动作
        old_logprobs_mb_t_all_env = [] # 所有环境的旧策略对数概率
        
        # 处理每个环境的数据
        for i in range(len(memories)):
            # ========== 步骤1：计算折扣累积奖励 ==========
            rewards = []
            discounted_reward = 0
            
            # 从后向前遍历，计算GAE（广义优势估计）
            for reward, is_terminal in zip(reversed(memories[i].r_mb), reversed(memories[i].done_mb)):
                if is_terminal:
                    discounted_reward = 0  # 终止状态重置
                # 累积奖励 = 即时奖励 + 折扣因子 × 下一时刻累积奖励
                discounted_reward = reward + (self.gamma * discounted_reward)
                rewards.insert(0, discounted_reward)  # 插入到列表开头
            
            # 标准化奖励，使训练更稳定
            rewards = torch.tensor(rewards, dtype=torch.float).to(self.device)
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
            rewards_all_env.append(rewards)
            
            # ========== 步骤2：准备训练数据 ==========
            # 将列表数据转换为张量
            # 邻接矩阵：聚合观察结果
            adj_mb_t_all_env.append(aggr_obs(torch.stack(memories[i].adj_mb).to(self.device), n_tasks))
            
            # 节点特征：展平处理
            fea_mb_t = torch.stack(memories[i].fea_mb).to(self.device)
            fea_mb_t = fea_mb_t.reshape(-1, fea_mb_t.size(-1))
            fea_mb_t_all_env.append(fea_mb_t)
            
            # 候选动作、掩码、动作、旧策略概率
            candidate_mb_t_all_env.append(torch.stack(memories[i].candidate_mb).to(self.device).squeeze())
            mask_mb_t_all_env.append(torch.stack(memories[i].mask_mb).to(self.device).squeeze())
            a_mb_t_all_env.append(torch.stack(memories[i].a_mb).to(self.device).squeeze())
            old_logprobs_mb_t_all_env.append(torch.stack(memories[i].logprobs).to(self.device).squeeze().detach())
        
        # 计算图池化
        mb_g_pool = g_pool_cal(g_pool, torch.stack(memories[0].adj_mb).to(self.device).shape, n_tasks, self.device)
        
        # ========== 步骤3：多轮更新 ==========
        for _ in range(self.k_epochs):
            loss_sum = 0
            vloss_sum = 0
            
            for i in range(len(memories)):
                # 前向传播：获取策略和价值估计
                pis, vals = self.policy(
                    x=fea_mb_t_all_env[i],
                    graph_pool=mb_g_pool,
                    adj=adj_mb_t_all_env[i],
                    candidate=candidate_mb_t_all_env[i],
                    mask=mask_mb_t_all_env[i],
                    padded_nei=None,
                )
                
                # 计算新策略下的动作对数概率和熵
                logprobs, ent_loss = eval_actions(pis.squeeze(), a_mb_t_all_env[i])
                
                # 计算重要性采样比率 = 新策略概率 / 旧策略概率
                # 使用对数相减再取指数，数值更稳定
                ratios = torch.exp(logprobs - old_logprobs_mb_t_all_env[i].detach())
                
                # 计算优势函数 = 实际回报 - 价值估计
                # 表示这个动作比平均好多少
                advantages = rewards_all_env[i] - vals.view(-1).detach()
                
                # PPO核心：裁剪的目标函数
                # surr1: 不裁剪的目标
                # surr2: 裁剪后的目标，限制ratio在[1-eps, 1+eps]范围内
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
                
                # 价值损失：预测值与实际回报的MSE
                v_loss = self.V_loss_2(vals.squeeze(), rewards_all_env[i])
                
                # 策略损失：取两个目标中较小的（更保守）
                p_loss = -torch.min(surr1, surr2).mean()
                
                # 熵损失：鼓励探索，防止过早收敛
                ent_loss = -ent_loss.clone()
                
                # 总损失 = 价值损失 + 策略损失 + 熵损失
                loss = vloss_coef * v_loss + ploss_coef * p_loss + entloss_coef * ent_loss
                loss_sum += loss
                vloss_sum += v_loss
            
            # 反向传播和参数更新
            self.optimizer.zero_grad()      # 清空梯度
            loss_sum.mean().backward()       # 计算梯度
            self.optimizer.step()            # 更新参数
        
        # 将新策略复制到旧策略
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        return loss_sum.mean().item(), vloss_sum.mean().item()


def generate_validation_data(n_j, n_m, low, high, size, seed):
    """
    生成验证集数据
    验证集用于评估训练过程中模型的性能。
    使用固定的随机种子生成，保证每次运行结果一致。
    参数：
        n_j: 工件数
        n_m: 机器数
        low: 加工时间下限
        high: 加工时间上限
        size: 验证集大小（实例数量）
        seed: 随机种子
    返回：
        vali_data: 验证集列表，每个元素是(times, machines)元组
    """
    # 设置随机种子，保证可复现
    np.random.seed(seed)
    
    # 生成size个调度实例
    # 每个实例包含：times(加工时间矩阵) 和 machines(机器分配矩阵)
    data = np.array([uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high) for _ in range(size)])
    
    # 转换为列表格式
    vali_data = [(data[i][0], data[i][1]) for i in range(data.shape[0])]
    
    return vali_data


def train(config: TrainConfig):
    """
    主训练函数
    
    完整的训练流程：
    1. 初始化环境和模型
    2. 生成验证集
    3. 训练循环：
       - 环境交互收集经验
       - 策略更新
       - 定期验证和保存模型
    4. 绘制训练曲线
    
    参数：
        config: TrainConfig实例，包含所有训练配置
    """
    # ========== 初始化：创建输出目录 ==========
    os.makedirs(config.output_dir, exist_ok=True)  # 日志目录
    os.makedirs(config.model_dir, exist_ok=True)   # 模型目录
    
    # ========== 初始化：设置随机种子 ==========
    torch.manual_seed(config.torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.torch_seed)
    np.random.seed(config.np_seed_train)
    
    # ========== 打印训练配置 ==========
    print("=" * 60)
    print("训练配置:")
    print(f"  工件数 (n_j): {config.n_j}")
    print(f"  机器数 (n_m): {config.n_m}")
    print(f"  每阶段并行机数 (n_p): {config.n_p}")
    print(f"  工序时间范围: [{config.low}, {config.high}]")
    print(f"  并行环境数: {config.num_envs}")
    print(f"  最大更新次数: {config.max_updates}")
    print(f"  学习率: {config.lr}")
    print(f"  验证集大小: {config.vali_size}")
    print(f"  设备: {config.device}")
    print("=" * 60)
    
    # ========== 步骤1：生成验证集 ==========
    print("\n正在生成验证集...")
    vali_data = generate_validation_data(
        n_j=config.n_j,
        n_m=config.n_m,
        low=config.low,
        high=config.high,
        size=config.vali_size,
        seed=config.np_seed_validation,
    )
    print(f"验证集生成完成，共 {len(vali_data)} 个实例")
    
    # ========== 步骤2：创建环境和模型 ==========
    # 创建多个并行环境，提高训练效率
    envs = [SJSSP(n_j=config.n_j, n_m=config.n_m, n_p=config.n_p) for _ in range(config.num_envs)]
    
    # 为每个环境创建经验缓冲区
    memories = [Memory() for _ in range(config.num_envs)]
    
    # 创建PPO算法实例
    ppo = SimplePPO(config)
    # 计算图池化矩阵，用于聚合图级别信息
    g_pool_step = g_pool_cal(
        graph_pool_type=config.graph_pool_type,
        batch_size=torch.Size([1, config.n_j * config.n_m, config.n_j * config.n_m]),
        n_nodes=config.n_j * config.n_m,
        device=torch.device(config.device),
    )
    
    # ========== 初始化日志变量 ==========
    mylog = []              # 详细日志：[更新次数, 奖励, Vloss, loss]
    log = []                # 简单日志：[更新次数, 奖励]
    vali_log_plot = []      # 验证日志：[验证次数, 验证结果]
    record = 100000         # 最佳验证结果记录（初始化为大值）
    formatted_time = datetime.now().strftime("%d_%H_%M")  # 时间戳
    vali_index = 0          # 验证次数计数器
    
    print("\n开始训练...")
    print("-" * 60)
    
    # ========== 步骤3：主训练循环 ==========
    for i_update in range(config.max_updates):
        # 每轮开始时初始化
        ep_rewards = [0 for _ in range(config.num_envs)]  # 每个环境的累积奖励
        adj_envs = []       # 邻接矩阵
        fea_envs = []       # 节点特征
        candidate_envs = [] # 候选动作
        mask_envs = []      # 掩码
        
        # 重置所有环境，获取初始状态（每次都随机生成一次数据在配置的参数下 ）
        for i, env in enumerate(envs):
            adj, fea, candidate, mask = env.reset(
                uni_instance_gen(n_j=config.n_j, n_m=config.n_m, low=config.low, high=config.high)
            )
            adj_envs.append(adj)
            fea_envs.append(fea)
            candidate_envs.append(candidate)
            mask_envs.append(mask)
            ep_rewards[i] = - env.initQuality#代码改成了0  待验证用哪个，印象中这里的意思是把整个加工时间的和为复数 最后的奖励为加工时间-最理想的加工时间，这样就需要最大化reward了
        
        # ========== 环境交互循环：收集一个完整episode的经验 ==========
        while True:
            # 将numpy数组转换为PyTorch张量
            fea_tensor_envs = [torch.from_numpy(np.copy(fea)).to(ppo.device) for fea in fea_envs]
            adj_tensor_envs = [torch.from_numpy(np.copy(adj)).to(ppo.device).to_sparse() for adj in adj_envs]
            candidate_tensor_envs = [torch.from_numpy(np.copy(candidate)).to(ppo.device) for candidate in candidate_envs]
            mask_tensor_envs = [torch.from_numpy(np.copy(mask)).to(ppo.device) for mask in mask_envs]
            
            # 使用旧策略选择动作（不计算梯度，仅用于收集数据）
            with torch.no_grad():
                action_envs = []
                a_idx_envs = []
                for i in range(config.num_envs):
                    # 获取策略输出的动作概率分布
                    pi, _ = ppo.policy_old(
                        x=fea_tensor_envs[i],
                        graph_pool=g_pool_step,
                        padded_nei=None,
                        adj=adj_tensor_envs[i],
                        candidate=candidate_tensor_envs[i].unsqueeze(0),
                        mask=mask_tensor_envs[i].unsqueeze(0),
                    )
                    # 根据概率分布选择动作
                    action, a_idx = select_action(pi, candidate_envs[i], memories[i])
                    action_envs.append(action)
                    a_idx_envs.append(a_idx)
            
            # 清空环境状态列表，准备接收新状态
            adj_envs = []
            fea_envs = []
            candidate_envs = []
            mask_envs = []
            
            # 执行动作并存储经验
            for i in range(config.num_envs):
                # 存储当前状态到经验缓冲区
                memories[i].adj_mb.append(adj_tensor_envs[i])
                memories[i].fea_mb.append(fea_tensor_envs[i])
                memories[i].candidate_mb.append(candidate_tensor_envs[i])
                memories[i].mask_mb.append(mask_tensor_envs[i])
                memories[i].a_mb.append(a_idx_envs[i])
                
                # 执行动作，获取新状态和奖励
                adj, fea, reward, done, candidate, mask = envs[i].step(action_envs[i].item())
                adj_envs.append(adj)
                fea_envs.append(fea)
                candidate_envs.append(candidate)
                mask_envs.append(mask)
                ep_rewards[i] += reward
                
                # 存储奖励和终止标志
                memories[i].r_mb.append(reward)
                memories[i].done_mb.append(done)
            
            # 检查是否所有环境都完成
            if envs[0].done():
                break
        
        # 计算最终奖励（减去正向奖励偏移）
        for j in range(config.num_envs):
            ep_rewards[j] -= envs[j].posRewards
        
        # ========== 策略更新 ==========
        loss, v_loss = ppo.update(memories, config.n_j * config.n_m, config.graph_pool_type)
        
        # 清空经验缓冲区，准备下一轮
        for memory in memories:
            memory.clear_memory()
        
        # 计算平均奖励
        mean_rewards_all_env = sum(ep_rewards) / len(ep_rewards)
        
        # 记录日志
        mylog.append([i_update, mean_rewards_all_env, v_loss, loss])
        log.append([i_update, -mean_rewards_all_env])
        
        # 定期打印训练进度
        if (i_update + 1) % 10 == 0:
            print(
                f"数据批次 {i_update + 1}\t 总环境奖励均值: {mean_rewards_all_env:.2f}\t PPO中Vloss均值: {v_loss:.8f}\t PPO中loss均值:{loss:.8f}"
            )
        
        # ========== 定期验证和保存模型 ==========
        if (i_update + 1) % config.vali_interval == 0:
            # 在验证集上评估当前模型
            vali_result = -validate(vali_data, ppo.policy).mean()
            vali_index += 1
            vali_log_plot.append([vali_index, vali_result])
            
            # 如果结果更好，保存模型
            if vali_result < record:
                model_name = f"{config.n_j}_{config.n_m}_{config.low}_{config.high}.pth"
                torch.save(ppo.policy.state_dict(), os.path.join(config.model_dir, model_name))
                record = vali_result
                print(f"  -> 新最佳模型已保存! 验证结果: {vali_result:.2f}")
            
            # 保存训练日志
            log_file = os.path.join(config.output_dir, f"log_{config.n_j}_{config.n_m}_{formatted_time}.txt")
            with open(log_file, "w") as f:
                f.write(str(log))
            
            # 保存验证日志
            vali_file = os.path.join(config.output_dir, f"vali_{config.n_j}_{config.n_m}_{formatted_time}.txt")
            with open(vali_file, "w") as f:
                f.write(str([item[1] for item in vali_log_plot]))
    
    # ========== 训练完成 ==========
    print("-" * 60)
    print("训练完成!")
    print(f"最佳验证结果: {record:.2f}")
    print(f"模型保存路径: {os.path.join(config.model_dir, f'{config.n_j}_{config.n_m}_{config.low}_{config.high}.pth')}")
    
    # 绘制训练曲线
    _plot_results(mylog, vali_log_plot, config, formatted_time)


def _plot_results(mylog, vali_log_plot, config, formatted_time):
    """
    绘制训练结果曲线图
    
    生成包含4个子图的训练曲线：
    - loss: PPO策略损失曲线
    - Vloss: 价值网络损失曲线
    - reward: 训练奖励曲线
    - vali_reward: 验证集奖励曲线
    
    参数：
        mylog: 训练日志数据
        vali_log_plot: 验证日志数据
        config: 训练配置
        formatted_time: 时间戳字符串
    """
    # 将日志转换为numpy数组
    mylog = np.array(mylog)
    
    # 平滑处理：每10个数据点取平均
    stride = 10
    Iternum = mylog[:, 0].reshape(-1, stride).mean(axis=-1)      # 迭代次数
    reward = mylog[:, 1].reshape(-1, stride).mean(axis=-1)       # 奖励
    Vloss = mylog[:, 2].reshape(-1, stride).mean(axis=-1)        # 价值损失
    loss = mylog[:, 3].reshape(-1, stride).mean(axis=-1)         # 策略损失
    
    # 创建2x2的子图布局
    fig, axes = plt.subplots(nrows=2, ncols=2)
    
    # 绘制训练曲线
    axes[0, 0].plot(Iternum, loss)      # 左上：策略损失
    axes[0, 1].plot(Iternum, Vloss)     # 右上：价值损失
    axes[1, 0].plot(Iternum, reward)    # 左下：训练奖励
    
    # 设置子图标题
    axes[0, 0].set_title('loss')
    axes[0, 1].set_title('Vloss')
    axes[1, 0].set_title('reward')
    axes[1, 1].set_title('vali_reward')
    
    # 绘制验证曲线
    vali_log_plot = np.array(vali_log_plot)
    index = vali_log_plot[:, 0]         # 验证次数
    val_reward = vali_log_plot[:, 1]    # 验证结果
    axes[1, 1].plot(index, val_reward)  # 右下：验证奖励
    
    # 自动调整子图间距
    plt.tight_layout()
    
    # 保存图像
    fig_path = os.path.join(config.output_dir, f"fig_{config.n_j}_{config.n_m}__{formatted_time}.png")
    plt.savefig(fig_path)
    print(f"训练曲线已保存: {fig_path}")


def main():
    """
    主函数 - 程序入口
    
    在这里配置训练参数，然后启动训练。
    修改 TrainConfig 的参数即可自定义训练配置。
    
    常用参数说明：
    - n_j: 工件数量，影响问题规模
    - n_m: 机器数量/工序数，影响问题规模
    - n_p: 每阶段并行机数量，如[4,4,4,4,2]表示5个阶段
    - low/high: 工序加工时间范围
    - max_updates: 训练轮数，越多训练越充分
    - lr: 学习率，影响收敛速度
    - device: 'cuda'使用GPU，'cpu'使用CPU
    """
    # 创建训练配置
    config = TrainConfig(
        # 问题规模参数 核心每次必须改
        n_j=20,                    # 20个工件
        n_m=5,                     # 5个工序（5道工序）
        n_p=[4, 4, 4, 4, 1],       # 每阶段并行机数量
        # 时间参数
        low=40,                    # 工序时间下限
        high=45,                   # 工序时间上限
#-------------------------------------------------------------------
        # 训练参数
        num_envs=8,                # 8个并行环境
        max_updates=3000,          # 训练3000轮
        lr=2e-5,                   # 学习率
        # 验证参数
        vali_interval=20,          # 每20轮验证一次
        vali_size=100,             # 验证集100个实例
        # 设备和种子
        device='cuda',             # 使用GPU
        torch_seed=600,
        np_seed_train=200,
        np_seed_validation=200,
        
        # 输出路径
        output_dir='./Genfile_hbh',    # 日志输出目录
        model_dir='./MyNetwork_hbh',   # 模型保存目录
    )
    
    # 开始训练
    train(config)


if __name__ == "__main__":
    main()
