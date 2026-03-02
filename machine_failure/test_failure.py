# -*- coding: utf-8 -*-
# @Time : 2024/02
# @Author : Based on L2D Framework
# @File : test_failure.py
# @Objective : 机器故障动态调度策略测试/推理脚本

"""
机器故障动态调度模型测试脚本

本脚本用于测试和评估训练好的机器故障处理策略。
功能包括：
1. 加载预训练模型
2. 生成测试场景
3. 执行故障调度
4. 性能评估和可视化

使用方法:
    # 单次测试
    python test_failure.py --n_j 10 --n_m 5 --failure_time 100 --failure_machine 0
    
    # 批量测试
    python test_failure.py --batch_test --num_instances 100
"""

import os
import sys
import time
import copy
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Params import configs
from PPO_jssp_multiInstances import PPO, Memory
from agent_utils import select_action, greedy_select_action
from mb_agg import g_pool_cal

from FailureEnv import FailureEnv, FailureEnvFactory
from FailureSituation import FailureSituation, FailureGenerator, MachineFailure

# 设备配置
device = torch.device(configs.device if torch.cuda.is_available() else "cpu")


class FailureTester:
    """
    机器故障调度策略测试器
    
    用于评估训练好的模型在各种故障场景下的性能
    """
    
    def __init__(self, args):
        """
        初始化测试器
        
        参数:
            args: 命令行参数或配置对象
        """
        self.args = args
        self.n_j = args.n_j
        self.n_m = args.n_m
        self.n_p = args.n_p if hasattr(args, 'n_p') else [2] * args.n_m
        self.low = args.low
        self.high = args.high
        
        # 加载模型
        self.ppo = self._load_model()
        
        # 故障生成器
        self.failure_generator = FailureGenerator(
            n_m=self.n_m,
            n_p=self.n_p,
            seed=args.seed if hasattr(args, 'seed') else 42
        )
        
        # 结果存储
        self.results_dir = os.path.join(os.path.dirname(__file__), 'results')
        os.makedirs(self.results_dir, exist_ok=True)
        
    def _load_model(self):
        """加载预训练模型"""
        ppo = PPO(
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
        
        # 尝试加载模型
        model_paths = [
            # 机器故障专用模型
            os.path.join(os.path.dirname(__file__), 'networks',
                        f'{self.n_j}_{self.n_m}_{self.low}_{self.high}_failure_best.pth'),
            # 通用模型
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'MyNetwork',
                        f'{self.n_j}_{self.n_m}_{self.low}_{self.high}.pth'),
        ]
        
        model_loaded = False
        for path in model_paths:
            if os.path.exists(path):
                ppo.policy.load_state_dict(torch.load(path, map_location=device))
                print(f"加载模型: {path}")
                model_loaded = True
                break
        
        if not model_loaded:
            print("警告: 未找到预训练模型，使用随机初始化的网络")
        
        return ppo
    
    def _generate_instance(self, seed=None):
        """生成调度问题实例"""
        if seed is not None:
            np.random.seed(seed)
        times = np.random.randint(low=self.low, high=self.high, size=(self.n_j, self.n_m))
        machines = np.tile(np.arange(1, self.n_m + 1), (self.n_j, 1))
        return times, machines
    
    def run_without_failure(self, data, use_greedy=True):
        """
        无故障情况下运行调度
        
        参数:
            data: 问题数据
            use_greedy: 是否使用贪婪策略
            
        返回:
            dict: 调度结果
        """
        env = FailureEnv(n_j=self.n_j, n_m=self.n_m, n_p=self.n_p)
        adj, fea, candidate, mask = env.reset(data)
        
        g_pool_step = g_pool_cal(
            graph_pool_type=configs.graph_pool_type,
            batch_size=torch.Size([1, self.n_j * self.n_m, self.n_j * self.n_m]),
            n_nodes=self.n_j * self.n_m,
            device=device
        )
        
        t_start = time.time()
        memory = Memory()
        
        while not env.done():
            fea_torch = torch.from_numpy(np.copy(fea)).to(device)
            adj_torch = torch.from_numpy(np.copy(adj)).to(device).to_sparse()
            candidate_torch = torch.from_numpy(np.copy(candidate)).to(device)
            mask_torch = torch.from_numpy(np.copy(mask)).to(device)
            
            with torch.no_grad():
                pi, _ = self.ppo.policy(
                    x=fea_torch,
                    graph_pool=g_pool_step,
                    padded_nei=None,
                    adj=adj_torch,
                    candidate=candidate_torch.unsqueeze(0),
                    mask=mask_torch.unsqueeze(0)
                )
            
            if use_greedy:
                action = greedy_select_action(pi, candidate_torch)
            else:
                action, _ = select_action(pi, candidate_torch, memory)
            
            adj, fea, reward, done, candidate, mask = env.step(action.item())
        
        t_end = time.time()
        schedule = env.get_current_schedule()
        
        return {
            'opIDsOnMchs': schedule['opIDsOnMchs'],
            'mchsStartTimes': schedule['mchsStartTimes'],
            'mchsEndTimes': schedule['mchsEndTimes'],
            'opIDsOn_para': schedule['opIDsOn_para'],
            'Cmax': schedule['Cmax'],
            'time': t_end - t_start
        }
    
    def run_with_failure(self, data, failure, original_schedule=None, use_greedy=True):
        """
        带故障情况下运行调度（重调度）
        
        参数:
            data: 问题数据
            failure: 故障信息
            original_schedule: 原始调度方案（可选）
            use_greedy: 是否使用贪婪策略
            
        返回:
            dict: 调度结果
        """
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
        
        adj, fea, candidate, mask = env.reset(data)
        
        g_pool_step = g_pool_cal(
            graph_pool_type=configs.graph_pool_type,
            batch_size=torch.Size([1, self.n_j * self.n_m, self.n_j * self.n_m]),
            n_nodes=self.n_j * self.n_m,
            device=device
        )
        
        t_start = time.time()
        memory = Memory()
        
        while not env.done():
            fea_torch = torch.from_numpy(np.copy(fea)).to(device)
            adj_torch = torch.from_numpy(np.copy(adj)).to(device).to_sparse()
            candidate_torch = torch.from_numpy(np.copy(candidate)).to(device)
            mask_torch = torch.from_numpy(np.copy(mask)).to(device)
            
            with torch.no_grad():
                pi, _ = self.ppo.policy(
                    x=fea_torch,
                    graph_pool=g_pool_step,
                    padded_nei=None,
                    adj=adj_torch,
                    candidate=candidate_torch.unsqueeze(0),
                    mask=mask_torch.unsqueeze(0)
                )
            
            if use_greedy:
                action = greedy_select_action(pi, candidate_torch)
            else:
                action, _ = select_action(pi, candidate_torch, memory)
            
            adj, fea, reward, done, candidate, mask = env.step(action.item())
        
        t_end = time.time()
        schedule = env.get_current_schedule()
        
        return {
            'opIDsOnMchs': schedule['opIDsOnMchs'],
            'mchsStartTimes': schedule['mchsStartTimes'],
            'mchsEndTimes': schedule['mchsEndTimes'],
            'opIDsOn_para': schedule['opIDsOn_para'],
            'Cmax': schedule['Cmax'],
            'time': t_end - t_start,
            'failure_info': failure
        }
    
    def test_single_scenario(self, failure_time=None, failure_stage=None, 
                             failure_machine=None, repair_duration=None,
                             seed=42, verbose=True):
        """
        测试单个故障场景
        
        参数:
            failure_time: 故障时间
            failure_stage: 故障阶段
            failure_machine: 故障机器ID
            repair_duration: 修复时长
            seed: 随机种子
            verbose: 是否打印详细信息
            
        返回:
            dict: 测试结果
        """
        np.random.seed(seed)
        
        # 生成问题实例
        data = self._generate_instance(seed)
        
        # 无故障调度
        result_no_failure = self.run_without_failure(data)
        Cmax_original = result_no_failure['Cmax']
        
        if verbose:
            print(f"\n原始调度 (无故障):")
            print(f"  - Cmax: {Cmax_original}")
            print(f"  - 调度时间: {result_no_failure['time']:.4f}s")
        
        # 生成或使用指定的故障
        if failure_time is None:
            # 自动生成故障
            failure = self.failure_generator.generate_single_failure(
                time_range=(50, int(Cmax_original * 0.7)),
                duration_range=(20, 60),
                exclude_stages=[self.n_m - 1]
            )
        else:
            failure = MachineFailure(
                failure_time=failure_time,
                failure_stage=failure_stage if failure_stage is not None else 1,
                failure_machine_id=failure_machine if failure_machine is not None else 0,
                repair_duration=repair_duration if repair_duration is not None else 40
            )
        
        if verbose:
            print(f"\n故障信息:")
            print(f"  - 故障时间: {failure.failure_time}")
            print(f"  - 故障阶段: {failure.failure_stage}")
            print(f"  - 故障机器: {failure.failure_machine_id}")
            print(f"  - 修复时长: {failure.repair_duration}")
            print(f"  - 恢复时间: {failure.recovery_time}")
        
        # 带故障调度
        result_with_failure = self.run_with_failure(data, failure, result_no_failure)
        Cmax_failure = result_with_failure['Cmax']
        
        if verbose:
            print(f"\n故障后调度:")
            print(f"  - Cmax: {Cmax_failure}")
            print(f"  - 调度时间: {result_with_failure['time']:.4f}s")
            print(f"\n性能评估:")
            print(f"  - Cmax增量: {Cmax_failure - Cmax_original}")
            print(f"  - Cmax比率: {Cmax_failure / Cmax_original:.4f}")
        
        return {
            'Cmax_original': Cmax_original,
            'Cmax_failure': Cmax_failure,
            'Cmax_increase': Cmax_failure - Cmax_original,
            'Cmax_ratio': Cmax_failure / Cmax_original,
            'time_original': result_no_failure['time'],
            'time_failure': result_with_failure['time'],
            'failure': failure,
            'schedule_original': result_no_failure,
            'schedule_failure': result_with_failure
        }
    
    def test_batch(self, num_instances=100, verbose=True):
        """
        批量测试
        
        参数:
            num_instances: 测试实例数
            verbose: 是否打印进度
            
        返回:
            dict: 批量测试结果统计
        """
        results = []
        
        if verbose:
            print(f"\n开始批量测试: {num_instances} 个实例")
            print("=" * 60)
        
        for i in range(num_instances):
            result = self.test_single_scenario(seed=i, verbose=False)
            results.append(result)
            
            if verbose and (i + 1) % 10 == 0:
                avg_ratio = np.mean([r['Cmax_ratio'] for r in results])
                print(f"进度: {i+1}/{num_instances} | 平均Cmax比率: {avg_ratio:.4f}")
        
        # 统计分析
        Cmax_ratios = [r['Cmax_ratio'] for r in results]
        Cmax_increases = [r['Cmax_increase'] for r in results]
        times = [r['time_failure'] for r in results]
        
        stats = {
            'num_instances': num_instances,
            'Cmax_ratio_mean': np.mean(Cmax_ratios),
            'Cmax_ratio_std': np.std(Cmax_ratios),
            'Cmax_ratio_min': np.min(Cmax_ratios),
            'Cmax_ratio_max': np.max(Cmax_ratios),
            'Cmax_increase_mean': np.mean(Cmax_increases),
            'Cmax_increase_std': np.std(Cmax_increases),
            'time_mean': np.mean(times),
            'time_std': np.std(times),
            'results': results
        }
        
        if verbose:
            print("\n" + "=" * 60)
            print("批量测试结果统计:")
            print(f"  - 测试实例数: {num_instances}")
            print(f"  - Cmax比率 (均值±标准差): {stats['Cmax_ratio_mean']:.4f} ± {stats['Cmax_ratio_std']:.4f}")
            print(f"  - Cmax比率范围: [{stats['Cmax_ratio_min']:.4f}, {stats['Cmax_ratio_max']:.4f}]")
            print(f"  - Cmax增量 (均值±标准差): {stats['Cmax_increase_mean']:.2f} ± {stats['Cmax_increase_std']:.2f}")
            print(f"  - 调度时间 (均值): {stats['time_mean']:.4f}s")
        
        return stats
    
    def compare_strategies(self, num_instances=50, verbose=True):
        """
        比较不同策略的性能
        
        比较: 贪婪策略 vs 采样策略 vs 随机策略
        
        参数:
            num_instances: 测试实例数
            verbose: 是否打印详细信息
            
        返回:
            dict: 比较结果
        """
        results = {'greedy': [], 'sample': [], 'random': []}
        
        if verbose:
            print(f"\n策略比较测试: {num_instances} 个实例")
            print("=" * 60)
        
        for i in range(num_instances):
            np.random.seed(i)
            data = self._generate_instance(i)
            
            # 生成故障
            failure = self.failure_generator.generate_single_failure(
                time_range=(50, 200),
                duration_range=(20, 60),
                exclude_stages=[self.n_m - 1]
            )
            
            # 贪婪策略
            result_greedy = self.run_with_failure(data, failure, use_greedy=True)
            results['greedy'].append(result_greedy['Cmax'])
            
            # 采样策略
            result_sample = self.run_with_failure(data, failure, use_greedy=False)
            results['sample'].append(result_sample['Cmax'])
            
            # 随机策略
            result_random = self._run_random_policy(data, failure)
            results['random'].append(result_random['Cmax'])
            
            if verbose and (i + 1) % 10 == 0:
                print(f"进度: {i+1}/{num_instances}")
        
        # 统计
        comparison = {
            'greedy': {
                'mean': np.mean(results['greedy']),
                'std': np.std(results['greedy'])
            },
            'sample': {
                'mean': np.mean(results['sample']),
                'std': np.std(results['sample'])
            },
            'random': {
                'mean': np.mean(results['random']),
                'std': np.std(results['random'])
            }
        }
        
        if verbose:
            print("\n策略比较结果:")
            print(f"  - 贪婪策略: {comparison['greedy']['mean']:.2f} ± {comparison['greedy']['std']:.2f}")
            print(f"  - 采样策略: {comparison['sample']['mean']:.2f} ± {comparison['sample']['std']:.2f}")
            print(f"  - 随机策略: {comparison['random']['mean']:.2f} ± {comparison['random']['std']:.2f}")
        
        return comparison
    
    def _run_random_policy(self, data, failure):
        """使用随机策略运行调度"""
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
        
        adj, fea, candidate, mask = env.reset(data)
        
        while not env.done():
            valid_actions = candidate[np.where(mask == 0)]
            if len(valid_actions) == 0:
                break
            action = np.random.choice(valid_actions)
            adj, fea, reward, done, candidate, mask = env.step(action)
        
        return env.get_current_schedule()
    
    def plot_gantt_chart(self, schedule, title="调度甘特图", failure=None, save_path=None):
        """
        绘制甘特图
        
        参数:
            schedule: 调度方案
            title: 图表标题
            failure: 故障信息
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=(14, 8))
        
        opIDsOnMchs = schedule['opIDsOnMchs']
        mchsStartTimes = schedule['mchsStartTimes']
        mchsEndTimes = schedule['mchsEndTimes']
        opIDsOn_para = schedule['opIDsOn_para']
        
        colors = plt.cm.tab20(np.linspace(0, 1, self.n_j))
        
        y_labels = []
        y_ticks = []
        y_pos = 0
        
        for stage in range(self.n_m):
            for para in range(self.n_p[stage]):
                y_labels.append(f"阶段{stage+1}-机器{para+1}")
                y_ticks.append(y_pos)
                
                for col in range(self.n_j):
                    op_id = opIDsOnMchs[stage][col]
                    if op_id >= 0 and opIDsOn_para[stage][col] == para:
                        start = mchsStartTimes[stage][col]
                        end = mchsEndTimes[stage][col]
                        duration = end - start
                        heat_id = op_id // self.n_m
                        
                        rect = plt.Rectangle(
                            (start, y_pos - 0.4),
                            duration, 0.8,
                            facecolor=colors[heat_id],
                            edgecolor='black',
                            linewidth=0.5
                        )
                        ax.add_patch(rect)
                        
                        # 添加工序标签
                        ax.text(
                            start + duration / 2, y_pos,
                            f"H{heat_id+1}",
                            ha='center', va='center',
                            fontsize=8, fontweight='bold'
                        )
                
                y_pos += 1
        
        # 绘制故障时间窗口
        if failure is not None:
            failure_y = 0
            for s in range(failure.failure_stage):
                failure_y += self.n_p[s]
            failure_y += failure.failure_machine_id
            
            ax.axvspan(
                failure.failure_time, failure.recovery_time,
                ymin=(failure_y - 0.5) / y_pos,
                ymax=(failure_y + 0.5) / y_pos,
                facecolor='red', alpha=0.3,
                label=f'故障时间窗口 ({failure.failure_time}-{failure.recovery_time})'
            )
            
            ax.axvline(failure.failure_time, color='red', linestyle='--', linewidth=2)
        
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels)
        ax.set_xlabel('时间', fontsize=12)
        ax.set_ylabel('机器', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(0, schedule['Cmax'] * 1.1)
        ax.set_ylim(-0.5, y_pos - 0.5)
        ax.grid(True, axis='x', alpha=0.3)
        
        # 图例
        legend_patches = [mpatches.Patch(color=colors[i], label=f'炉次{i+1}') 
                         for i in range(min(self.n_j, 10))]
        if failure is not None:
            legend_patches.append(mpatches.Patch(color='red', alpha=0.3, label='故障时间窗口'))
        ax.legend(handles=legend_patches, loc='upper right', fontsize=8)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"甘特图已保存: {save_path}")
        
        plt.show()
        plt.close()


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='机器故障动态调度策略测试')
    
    # 问题规模
    parser.add_argument('--n_j', type=int, default=10, help='炉次数量')
    parser.add_argument('--n_m', type=int, default=5, help='加工阶段数')
    parser.add_argument('--low', type=int, default=40, help='加工时间下限')
    parser.add_argument('--high', type=int, default=45, help='加工时间上限')
    
    # 故障参数
    parser.add_argument('--failure_time', type=int, default=None, help='故障时间')
    parser.add_argument('--failure_stage', type=int, default=1, help='故障阶段')
    parser.add_argument('--failure_machine', type=int, default=0, help='故障机器ID')
    parser.add_argument('--repair_duration', type=int, default=40, help='修复时长')
    
    # 测试模式
    parser.add_argument('--batch_test', action='store_true', help='批量测试模式')
    parser.add_argument('--num_instances', type=int, default=100, help='测试实例数')
    parser.add_argument('--compare', action='store_true', help='策略比较模式')
    parser.add_argument('--plot_gantt', action='store_true', help='绘制甘特图')
    
    # 其他
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 设置并行机数量
    args.n_p = [2] * args.n_m
    
    # 创建测试器
    tester = FailureTester(args)
    
    if args.batch_test:
        # 批量测试
        stats = tester.test_batch(num_instances=args.num_instances)
    elif args.compare:
        # 策略比较
        comparison = tester.compare_strategies(num_instances=args.num_instances)
    else:
        # 单次测试
        result = tester.test_single_scenario(
            failure_time=args.failure_time,
            failure_stage=args.failure_stage,
            failure_machine=args.failure_machine,
            repair_duration=args.repair_duration,
            seed=args.seed
        )
        
        if args.plot_gantt:
            # 绘制原始调度甘特图
            tester.plot_gantt_chart(
                result['schedule_original'],
                title="原始调度方案 (无故障)"
            )
            
            # 绘制故障后调度甘特图
            tester.plot_gantt_chart(
                result['schedule_failure'],
                title="故障后调度方案",
                failure=result['failure']
            )


if __name__ == '__main__':
    main()
