# -*- coding: utf-8 -*-
# @Time : 2024/02
# @Author : Based on L2D Framework
# @File : train_failure.py
# @Objective : 机器故障动态调度策略训练脚本

"""
机器故障动态调度模型训练脚本

本脚本用于训练处理机器故障的深度强化学习调度策略。
训练过程包括：
1. 随机生成初始调度问题
2. 随机注入机器故障
3. 使用PPO算法学习故障处理策略
4. 验证和保存最优模型

使用方法:
    python train_failure.py --n_j 10 --n_m 5 --max_updates 3000
"""

import os
import sys
import time
import copy
import argparse
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Params import configs
from PPO_jssp_multiInstances import PPO, Memory
from agent_utils import select_action, eval_actions
from mb_agg import g_pool_cal, aggr_obs
from validation import validate

from FailureEnv import FailureEnv, FailureEnvFactory
from FailureSituation import FailureSituation, FailureGenerator, MachineFailure

# 设备配置
device = torch.device(configs.device if torch.cuda.is_available() else "cpu")


class FailureTrainer:
    """
    机器故障调度策略训练器
    
    封装了完整的训练流程，包括：
    - 环境创建和数据生成
    - PPO模型训练
    - 验证和模型保存
    """
    
    def __init__(self, args):
        """
        初始化训练器
        
        参数:
            args: 命令行参数
        """
        self.args = args
        self.n_j = args.n_j
        self.n_m = args.n_m
        self.n_p = args.n_p if hasattr(args, 'n_p') else [2] * args.n_m
        self.low = args.low
        self.high = args.high
        self.num_envs = args.num_envs
        self.max_updates = args.max_updates
        
        # 故障相关参数
        self.failure_prob = args.failure_prob  # 每次训练生成故障的概率
        self.failure_time_range = (args.failure_time_min, args.failure_time_max)
        self.repair_duration_range = (args.repair_duration_min, args.repair_duration_max)
        
        # 创建保存目录
        self.save_dir = os.path.join(os.path.dirname(__file__), 'networks')
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.log_dir = os.path.join(os.path.dirname(__file__), 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 初始化故障生成器
        self.failure_generator = FailureGenerator(
            n_m=self.n_m, 
            n_p=self.n_p,
            seed=args.seed
        )
        
        # 初始化PPO
        self.ppo = self._create_ppo()
        
        # 训练记录
        self.training_log = []
        self.validation_log = []
        
    def _create_ppo(self):
        """创建PPO模型"""
        return PPO(
            lr=configs.lr,
            gamma=configs.gamma,
            k_epochs=configs.k_epochs,
            eps_clip=configs.eps_clip,
            n_j=self.n_j,
            n_m=self.n_m,
            num_layers=configs.num_layers,
            neighbor_pooling_type=configs.neighbor_pooling_type,
            input_dim=configs.input_dim,
            hidden_dim=configs.hidden_dim,
            num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
            num_mlp_layers_actor=configs.num_mlp_layers_actor,
            hidden_dim_actor=configs.hidden_dim_actor,
            num_mlp_layers_critic=configs.num_mlp_layers_critic,
            hidden_dim_critic=configs.hidden_dim_critic
        )
    
    def _generate_instance(self):
        """生成调度问题实例"""
        times = np.random.randint(low=self.low, high=self.high, size=(self.n_j, self.n_m))
        machines = np.tile(np.arange(1, self.n_m + 1), (self.n_j, 1))
        return times, machines
    
    def _create_failure_env(self, with_failure=True):
        """
        创建带故障的调度环境
        
        参数:
            with_failure: 是否注入故障
            
        返回:
            tuple: (环境, 故障信息)
        """
        if with_failure and np.random.random() < self.failure_prob:
            # 生成随机故障
            failure = self.failure_generator.generate_single_failure(
                time_range=self.failure_time_range,
                duration_range=self.repair_duration_range,
                exclude_stages=[self.n_m - 1]  # 排除连铸阶段
            )
            
            failure_info = {
                'failures': [failure],
                'failure_time': failure.failure_time
            }
            
            env = FailureEnv(
                n_j=self.n_j, 
                n_m=self.n_m, 
                n_p=self.n_p,
                failure_info=failure_info
            )
            return env, failure
        else:
            env = FailureEnv(n_j=self.n_j, n_m=self.n_m, n_p=self.n_p)
            return env, None
    
    def _collect_experience(self, envs, memories, failures_list):
        """
        收集训练经验
        
        参数:
            envs: 环境列表
            memories: 记忆列表
            failures_list: 故障列表
            
        返回:
            list: 每个环境的累计奖励
        """
        ep_rewards = [0 for _ in range(len(envs))]
        
        # 生成数据并重置环境
        adj_envs = []
        fea_envs = []
        candidate_envs = []
        mask_envs = []
        
        for i, env in enumerate(envs):
            data = self._generate_instance()
            adj, fea, candidate, mask = env.reset(data)
            adj_envs.append(adj)
            fea_envs.append(fea)
            candidate_envs.append(candidate)
            mask_envs.append(mask)
        
        # 图池化设置
        g_pool_step = g_pool_cal(
            graph_pool_type=configs.graph_pool_type,
            batch_size=torch.Size([1, self.n_j * self.n_m, self.n_j * self.n_m]),
            n_nodes=self.n_j * self.n_m,
            device=device
        )
        
        # 收集经验
        while True:
            fea_tensor_envs = [torch.from_numpy(np.copy(fea)).to(device) for fea in fea_envs]
            adj_tensor_envs = [torch.from_numpy(np.copy(adj)).to(device).to_sparse() for adj in adj_envs]
            candidate_tensor_envs = [torch.from_numpy(np.copy(candidate)).to(device) for candidate in candidate_envs]
            mask_tensor_envs = [torch.from_numpy(np.copy(mask)).to(device) for mask in mask_envs]
            
            with torch.no_grad():
                action_envs = []
                a_idx_envs = []
                
                for i in range(len(envs)):
                    pi, _ = self.ppo.policy_old(
                        x=fea_tensor_envs[i],
                        graph_pool=g_pool_step,
                        padded_nei=None,
                        adj=adj_tensor_envs[i],
                        candidate=candidate_tensor_envs[i].unsqueeze(0),
                        mask=mask_tensor_envs[i].unsqueeze(0)
                    )
                    action, a_idx = select_action(pi, candidate_envs[i], memories[i])
                    action_envs.append(action)
                    a_idx_envs.append(a_idx)
            
            # 保存经验
            adj_envs_new = []
            fea_envs_new = []
            candidate_envs_new = []
            mask_envs_new = []
            
            for i in range(len(envs)):
                memories[i].adj_mb.append(adj_tensor_envs[i])
                memories[i].fea_mb.append(fea_tensor_envs[i])
                memories[i].candidate_mb.append(candidate_tensor_envs[i])
                memories[i].mask_mb.append(mask_tensor_envs[i])
                memories[i].a_mb.append(a_idx_envs[i])
                
                adj, fea, reward, done, candidate, mask = envs[i].step(action_envs[i].item())
                adj_envs_new.append(adj)
                fea_envs_new.append(fea)
                candidate_envs_new.append(candidate)
                mask_envs_new.append(mask)
                
                ep_rewards[i] += reward
                memories[i].r_mb.append(reward)
                memories[i].done_mb.append(done)
            
            adj_envs = adj_envs_new
            fea_envs = fea_envs_new
            candidate_envs = candidate_envs_new
            mask_envs = mask_envs_new
            
            if envs[0].done():
                break
        
        # 减去正奖励
        for i in range(len(envs)):
            ep_rewards[i] -= envs[i].posRewards
        
        return ep_rewards
    
    def train(self):
        """
        执行训练
        
        返回:
            dict: 训练结果统计
        """
        print("=" * 60)
        print("开始训练机器故障处理策略")
        print("=" * 60)
        print(f"配置:")
        print(f"  - 炉次数 (n_j): {self.n_j}")
        print(f"  - 阶段数 (n_m): {self.n_m}")
        print(f"  - 并行机: {self.n_p}")
        print(f"  - 加工时间范围: [{self.low}, {self.high}]")
        print(f"  - 故障概率: {self.failure_prob}")
        print(f"  - 最大更新次数: {self.max_updates}")
        print(f"  - 设备: {device}")
        print("=" * 60)
        
        # 设置随机种子
        torch.manual_seed(configs.torch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(configs.torch_seed)
        np.random.seed(configs.np_seed_train)
        
        # 加载验证数据（如果存在）
        vali_data = self._load_validation_data()
        
        # 训练记录
        best_vali_result = float('inf')
        formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 训练循环
        for i_update in range(self.max_updates):
            t_start = time.time()
            
            # 创建环境和记忆
            envs = []
            memories = []
            failures_list = []
            
            for _ in range(self.num_envs):
                env, failure = self._create_failure_env(with_failure=True)
                envs.append(env)
                memories.append(Memory())
                failures_list.append(failure)
            
            # 收集经验
            ep_rewards = self._collect_experience(envs, memories, failures_list)
            
            # PPO更新
            loss, v_loss = self.ppo.update(
                memories, 
                self.n_j * self.n_m, 
                configs.graph_pool_type
            )
            
            # 清空记忆
            for memory in memories:
                memory.clear_memory()
            
            # 计算统计量
            mean_reward = sum(ep_rewards) / len(ep_rewards)
            num_failures = sum(1 for f in failures_list if f is not None)
            
            # 记录
            self.training_log.append({
                'update': i_update + 1,
                'reward': mean_reward,
                'loss': loss,
                'v_loss': v_loss,
                'num_failures': num_failures,
                'time': time.time() - t_start
            })
            
            # 打印进度
            if (i_update + 1) % 10 == 0:
                print(f"更新 {i_update + 1}/{self.max_updates} | "
                      f"奖励: {mean_reward:.2f} | "
                      f"损失: {loss:.6f} | "
                      f"故障数: {num_failures}/{self.num_envs} | "
                      f"用时: {time.time() - t_start:.2f}s")
            
            # 验证和保存
            if (i_update + 1) % 20 == 0:
                if vali_data is not None:
                    vali_result = -validate(vali_data, self.ppo.policy).mean()
                    self.validation_log.append({
                        'update': i_update + 1,
                        'result': vali_result
                    })
                    
                    if vali_result < best_vali_result:
                        best_vali_result = vali_result
                        self._save_model(formatted_time, is_best=True)
                    
                    print(f"  验证结果: {vali_result:.2f} (最佳: {best_vali_result:.2f})")
                else:
                    # 无验证数据时，保存最新模型
                    self._save_model(formatted_time, is_best=False)
            
            # 保存训练日志
            if (i_update + 1) % 100 == 0:
                self._save_logs(formatted_time)
        
        # 训练完成
        print("\n" + "=" * 60)
        print("训练完成!")
        print(f"  - 最佳验证结果: {best_vali_result:.2f}")
        print(f"  - 模型保存位置: {self.save_dir}")
        print("=" * 60)
        
        # 绘制训练曲线
        self._plot_training_curves(formatted_time)
        
        return {
            'best_vali_result': best_vali_result,
            'training_log': self.training_log,
            'validation_log': self.validation_log
        }
    
    def _load_validation_data(self):
        """
        加载验证数据
        
        验证数据可以复用原有的调度问题数据，因为机器故障是在运行时动态注入的。
        会尝试多个可能的路径来查找验证数据文件。
        """
        # 获取项目根目录（machine_failure的父目录）
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 验证数据文件名
        vali_filename = f'generatedData{self.n_j}_{self.n_m}_Seed{configs.np_seed_validation}.npy'
        
        # 尝试多个可能的路径
        possible_paths = [
            # 标准路径：项目根目录/DataGen/
            os.path.join(project_root, 'DataGen', vali_filename),
            # 备选路径1：当前工作目录/DataGen/
            os.path.join(os.getcwd(), 'DataGen', vali_filename),
            # 备选路径2：项目根目录/DataGen/Vali/
            os.path.join(project_root, 'DataGen', 'Vali', vali_filename),
        ]
        
        print(f"\n正在查找验证数据文件: {vali_filename}")
        print(f"项目根目录: {project_root}")
        
        for vali_path in possible_paths:
            print(f"  尝试路径: {vali_path}")
            if os.path.exists(vali_path):
                try:
                    dataLoaded = np.load(vali_path)
                    vali_data = [(dataLoaded[i][0], dataLoaded[i][1]) 
                                for i in range(dataLoaded.shape[0])]
                    print(f"  ✓ 成功加载验证数据: {vali_path}")
                    print(f"  验证数据数量: {len(vali_data)} 个实例")
                    return vali_data
                except Exception as e:
                    print(f"  ✗ 加载失败: {e}")
                    continue
        
        # 如果都找不到，列出DataGen目录中可用的文件
        datagen_dir = os.path.join(project_root, 'DataGen')
        if os.path.exists(datagen_dir):
            print(f"\n提示: 未找到 {vali_filename}")
            print(f"DataGen目录中可用的数据文件:")
            available_files = [f for f in os.listdir(datagen_dir) if f.endswith('.npy')]
            for f in sorted(available_files)[:10]:  # 只显示前10个
                print(f"  - {f}")
            if len(available_files) > 10:
                print(f"  ... 共 {len(available_files)} 个文件")
            print(f"\n解决方案:")
            print(f"  1. 修改 --n_j 和 --n_m 参数以匹配现有数据")
            print(f"  2. 或运行 DataGen/generate_data.py 生成新数据")
        else:
            print(f"警告: DataGen目录不存在: {datagen_dir}")
        
        print(f"\n注意: 没有验证数据，训练仍会继续，但无法评估模型性能")
        return None
    
    def _save_model(self, timestamp, is_best=False):
        """保存模型"""
        if is_best:
            filename = f'{self.n_j}_{self.n_m}_{self.low}_{self.high}_failure_best.pth'
        else:
            filename = f'{self.n_j}_{self.n_m}_{self.low}_{self.high}_failure_{timestamp}.pth'
        
        filepath = os.path.join(self.save_dir, filename)
        torch.save(self.ppo.policy.state_dict(), filepath)
    
    def _save_logs(self, timestamp):
        """保存训练日志"""
        log_file = os.path.join(self.log_dir, f'training_log_{timestamp}.txt')
        with open(log_file, 'w') as f:
            f.write(str(self.training_log))
    
    def _plot_training_curves(self, timestamp):
        """绘制训练曲线"""
        if len(self.training_log) < 2:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        updates = [log['update'] for log in self.training_log]
        rewards = [log['reward'] for log in self.training_log]
        losses = [log['loss'] for log in self.training_log]
        v_losses = [log['v_loss'] for log in self.training_log]
        
        # 奖励曲线
        axes[0, 0].plot(updates, rewards, 'b-', alpha=0.7)
        axes[0, 0].set_xlabel('更新次数')
        axes[0, 0].set_ylabel('奖励')
        axes[0, 0].set_title('训练奖励')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 损失曲线
        axes[0, 1].plot(updates, losses, 'r-', alpha=0.7)
        axes[0, 1].set_xlabel('更新次数')
        axes[0, 1].set_ylabel('损失')
        axes[0, 1].set_title('策略损失')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 价值损失曲线
        axes[1, 0].plot(updates, v_losses, 'g-', alpha=0.7)
        axes[1, 0].set_xlabel('更新次数')
        axes[1, 0].set_ylabel('损失')
        axes[1, 0].set_title('价值损失')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 验证曲线
        if self.validation_log:
            vali_updates = [log['update'] for log in self.validation_log]
            vali_results = [log['result'] for log in self.validation_log]
            axes[1, 1].plot(vali_updates, vali_results, 'm-o', alpha=0.7)
            axes[1, 1].set_xlabel('更新次数')
            axes[1, 1].set_ylabel('验证结果')
            axes[1, 1].set_title('验证性能')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        fig_path = os.path.join(self.log_dir, f'training_curves_{timestamp}.png')
        plt.savefig(fig_path, dpi=150)
        plt.close()
        print(f"训练曲线已保存: {fig_path}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='机器故障动态调度策略训练')
    
    # 问题规模
    parser.add_argument('--n_j', type=int, default=10, help='炉次数量')
    parser.add_argument('--n_m', type=int, default=5, help='加工阶段数')
    parser.add_argument('--low', type=int, default=40, help='加工时间下限')
    parser.add_argument('--high', type=int, default=45, help='加工时间上限')
    
    # 训练参数
    parser.add_argument('--num_envs', type=int, default=8, help='并行环境数')
    parser.add_argument('--max_updates', type=int, default=3000, help='最大更新次数')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    # 故障参数
    parser.add_argument('--failure_prob', type=float, default=0.5, help='故障发生概率')
    parser.add_argument('--failure_time_min', type=int, default=50, help='故障时间下限')
    parser.add_argument('--failure_time_max', type=int, default=200, help='故障时间上限')
    parser.add_argument('--repair_duration_min', type=int, default=20, help='修复时长下限')
    parser.add_argument('--repair_duration_max', type=int, default=60, help='修复时长上限')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 设置并行机数量
    args.n_p = [2] * args.n_m
    
    # 创建训练器
    trainer = FailureTrainer(args)
    
    # 开始训练
    results = trainer.train()
    
    return results


if __name__ == '__main__':
    main()
