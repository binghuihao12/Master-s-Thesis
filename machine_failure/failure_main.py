# -*- coding: utf-8 -*-
# @Time : 2024/02
# @Author : Based on L2D Framework
# @File : failure_main.py
# @Objective : 机器故障动态调度主程序 - 完整的故障处理流程演示

"""
机器故障动态调度主程序

本程序演示了完整的机器故障处理流程：
1. 生成初始调度方案
2. 模拟机器故障发生
3. 分析故障影响
4. 执行重调度
5. 评估和可视化结果

这是一个类似于 paper_main/dynamic_steel_main.py 的扩展版本，
专门用于处理机器故障场景。

使用方法:
    python failure_main.py --n_j 10 --n_m 5 --failure_time 100 --repair_duration 50
"""

import os
import sys
import copy
import time
import argparse
import numpy as np
import torch
from datetime import datetime

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Params import configs
from PPO_jssp_multiInstances import PPO, Memory
from agent_utils import select_action, greedy_select_action
from mb_agg import g_pool_cal
from JSSP_Env import SJSSP

from FailureEnv import FailureEnv
from FailureSituation import FailureSituation, MachineFailure, FailureGenerator

# 设备配置
device = torch.device(configs.device if torch.cuda.is_available() else "cpu")


class SimpleSituation:
    """简化的工况类，用于初始调度"""
    
    def __init__(self, n_j, n_m, n_p, Protime, Proseq, Pouridseqs, Mchids_Cc, low, high):
        self.Num_heat = n_j
        self.Num_process = n_m
        self.Mchslist = n_p.copy()
        self.Protime = Protime.copy()
        self.Proseq = Proseq.copy()
        self.Cct = Protime[:, -1].copy()
        self.Pouridseqs = Pouridseqs
        self.Mchids_Cc = Mchids_Cc
        self.Num_pour = len(Pouridseqs)
        self.startTs_Cc = [0] * self.Num_pour
        self.Pournumseqs = [len(Pouridseqs[k]) for k in range(self.Num_pour)]
        self.low = low
        self.high = high


class Solution:
    """调度方案类"""
    
    def __init__(self, n_j, n_m, n_p, Ptij, opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para):
        self.n_j = n_j
        self.n_m = n_m
        self.n_p = n_p
        self.Ptij = Ptij
        self.opIDsOnMchs = opIDsOnMchs
        self.mchsStartTimes = mchsStartTimes
        self.mchsEndTimes = mchsEndTimes
        self.opIDsOn_para = opIDsOn_para
        self.Cmax = mchsEndTimes.max()


class FailureScheduler:
    """
    机器故障调度器
    
    整合了完整的故障处理流程
    """
    
    def __init__(self, n_j, n_m, n_p, low=40, high=45):
        """
        初始化故障调度器
        
        参数:
            n_j: 炉次数量
            n_m: 加工阶段数
            n_p: 各阶段并行机数量列表
            low: 加工时间下限
            high: 加工时间上限
        """
        self.n_j = n_j
        self.n_m = n_m
        self.n_p = n_p
        self.low = low
        self.high = high
        
        # 加载PPO模型
        self.ppo = self._load_ppo()
        
        # 故障生成器
        self.failure_generator = FailureGenerator(n_m=n_m, n_p=n_p)
        
    def _load_ppo(self):
        """加载PPO模型"""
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
            os.path.join(os.path.dirname(__file__), 'networks',
                        f'{self.n_j}_{self.n_m}_{self.low}_{self.high}_failure_best.pth'),
            os.path.join(os.path.dirname(os.path.dirname(__file__)), 'MyNetwork',
                        f'{self.n_j}_{self.n_m}_{self.low}_{self.high}.pth'),
        ]
        
        for path in model_paths:
            if os.path.exists(path):
                ppo.policy.load_state_dict(torch.load(path, map_location=device))
                print(f"加载模型: {path}")
                break
        else:
            print("警告: 未找到预训练模型，使用随机初始化的网络")
        
        return ppo
    
    def generate_initial_schedule(self, data, use_greedy=True):
        """
        生成初始调度方案
        
        参数:
            data: 问题数据 (Protime, Proseq)
            use_greedy: 是否使用贪婪策略
            
        返回:
            Solution: 调度方案对象
        """
        env = SJSSP(n_j=self.n_j, n_m=self.n_m, n_p=self.n_p)
        
        mchsStartTimes = -configs.high * np.ones_like(data[0].transpose(), dtype=np.int32)
        opIDsOnMchs = -self.n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
        opIDsOn_para = -max(self.n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)
        
        g_pool_step = g_pool_cal(
            graph_pool_type=configs.graph_pool_type,
            batch_size=torch.Size([1, self.n_j * self.n_m, self.n_j * self.n_m]),
            n_nodes=self.n_j * self.n_m,
            device=device
        )
        
        adj, fea, candidate, mask = env.reset(data)
        memory = Memory()
        
        while True:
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
            
            action_np = action.cpu().numpy()
            adj, fea, reward, done, candidate, mask = env.step(action_np)
            
            if env.done():
                break
        
        durAlongMchs = np.take(data[0], env.opIDsOnMchs)
        mchsEndTimes = env.mchsStartTimes + durAlongMchs
        
        return Solution(
            n_j=self.n_j,
            n_m=self.n_m,
            n_p=self.n_p,
            Ptij=data[0],
            opIDsOnMchs=env.opIDsOnMchs.copy(),
            mchsStartTimes=env.mchsStartTimes.copy(),
            mchsEndTimes=mchsEndTimes,
            opIDsOn_para=env.opIDsOn_para.copy()
        )
    
    def analyze_failure_impact(self, solution, failure):
        """
        分析故障对调度方案的影响
        
        参数:
            solution: 当前调度方案
            failure: 故障信息
            
        返回:
            dict: 影响分析结果
        """
        failure_time = failure.failure_time
        failure_stage = failure.failure_stage
        failure_machine = failure.failure_machine_id
        
        # 分类工序状态
        completed_ops = []
        in_progress_ops = []
        affected_ops = []
        pending_ops = []
        
        for stage in range(self.n_m):
            for col in range(self.n_j):
                op_id = solution.opIDsOnMchs[stage][col]
                if op_id < 0:
                    continue
                
                start_time = solution.mchsStartTimes[stage][col]
                end_time = solution.mchsEndTimes[stage][col]
                para_id = solution.opIDsOn_para[stage][col]
                
                if end_time <= failure_time:
                    # 已完成
                    completed_ops.append({
                        'op_id': op_id,
                        'stage': stage,
                        'start': start_time,
                        'end': end_time
                    })
                elif start_time < failure_time < end_time:
                    # 正在加工
                    op_info = {
                        'op_id': op_id,
                        'stage': stage,
                        'para_id': para_id,
                        'start': start_time,
                        'end': end_time,
                        'remaining': end_time - failure_time
                    }
                    in_progress_ops.append(op_info)
                    
                    # 检查是否在故障机器上
                    if stage == failure_stage and para_id == failure_machine:
                        affected_ops.append(op_info)
                else:
                    # 待调度
                    op_info = {
                        'op_id': op_id,
                        'stage': stage,
                        'para_id': para_id,
                        'start': start_time,
                        'end': end_time
                    }
                    pending_ops.append(op_info)
                    
                    # 检查是否原计划在故障机器上
                    if stage == failure_stage and para_id == failure_machine:
                        affected_ops.append(op_info)
        
        return {
            'completed_count': len(completed_ops),
            'in_progress_count': len(in_progress_ops),
            'affected_count': len(affected_ops),
            'pending_count': len(pending_ops),
            'completed_ops': completed_ops,
            'in_progress_ops': in_progress_ops,
            'affected_ops': affected_ops,
            'pending_ops': pending_ops
        }
    
    def reschedule(self, data, old_solution, failure, use_greedy=True):
        """
        执行重调度
        
        参数:
            data: 问题数据
            old_solution: 原始调度方案
            failure: 故障信息
            use_greedy: 是否使用贪婪策略
            
        返回:
            Solution: 新的调度方案
        """
        failure_time = failure.failure_time
        
        # 构建修改后的加工时间和状态标记
        modified_protime = copy.deepcopy(data[0]).astype(np.float32)
        flag_nochange = np.zeros_like(modified_protime, dtype=np.int32)
        
        for stage in range(self.n_m):
            for col in range(self.n_j):
                op_id = old_solution.opIDsOnMchs[stage][col]
                if op_id < 0:
                    continue
                
                start_time = old_solution.mchsStartTimes[stage][col]
                end_time = old_solution.mchsEndTimes[stage][col]
                para_id = old_solution.opIDsOn_para[stage][col]
                
                heat_id = op_id // self.n_m
                process_id = op_id % self.n_m
                
                # 检查是否在故障机器上且受影响
                is_on_failure_machine = (
                    stage == failure.failure_stage and 
                    para_id == failure.failure_machine_id
                )
                
                if start_time <= failure_time:
                    if end_time <= failure_time:
                        # 已完成
                        modified_protime[heat_id][process_id] = 0
                        flag_nochange[heat_id][process_id] = 1
                    else:
                        # 正在加工
                        if is_on_failure_machine:
                            # 在故障机器上，需要重新调度
                            # 保留剩余加工时间
                            modified_protime[heat_id][process_id] = data[0][heat_id][process_id]
                            flag_nochange[heat_id][process_id] = 0
                        else:
                            # 不在故障机器上，继续加工
                            modified_protime[heat_id][process_id] = end_time - failure_time
                            flag_nochange[heat_id][process_id] = 2
        
        # 创建带故障的环境
        failure_info = {
            'failures': [failure],
            'failure_time': failure_time
        }
        
        env = FailureEnv(
            n_j=self.n_j,
            n_m=self.n_m,
            n_p=self.n_p,
            failure_info=failure_info
        )
        
        g_pool_step = g_pool_cal(
            graph_pool_type=configs.graph_pool_type,
            batch_size=torch.Size([1, self.n_j * self.n_m, self.n_j * self.n_m]),
            n_nodes=self.n_j * self.n_m,
            device=device
        )
        
        adj, fea, candidate, mask = env.reset([modified_protime, data[1]])
        memory = Memory()
        
        # 恢复已固定的工序
        for stage in range(self.n_m):
            for col in range(self.n_j):
                op_id = old_solution.opIDsOnMchs[stage][col]
                if op_id < 0:
                    continue
                
                heat_id = op_id // self.n_m
                process_id = op_id % self.n_m
                
                if flag_nochange[heat_id][process_id] in [1, 2]:
                    # 找到在新环境中的位置
                    if op_id not in env.partial_sol_sequeence:
                        # 执行该工序
                        if mask[heat_id] == 0 and candidate[heat_id] == op_id:
                            adj, fea, _, _, candidate, mask = env.step(op_id)
        
        # 继续调度剩余工序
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
        
        schedule = env.get_current_schedule()
        
        # 调整时间：加上故障时间偏移
        adjusted_start_times = schedule['mchsStartTimes'].copy()
        adjusted_end_times = schedule['mchsEndTimes'].copy()
        
        for stage in range(self.n_m):
            for col in range(self.n_j):
                op_id = schedule['opIDsOnMchs'][stage][col]
                if op_id < 0:
                    continue
                
                heat_id = op_id // self.n_m
                process_id = op_id % self.n_m
                
                if flag_nochange[heat_id][process_id] == 1:
                    # 已完成的工序，使用原始时间
                    old_stage, old_col = np.where(old_solution.opIDsOnMchs == op_id)
                    if len(old_stage) > 0:
                        adjusted_start_times[stage][col] = old_solution.mchsStartTimes[old_stage[0]][old_col[0]]
                        adjusted_end_times[stage][col] = old_solution.mchsEndTimes[old_stage[0]][old_col[0]]
                elif flag_nochange[heat_id][process_id] == 2:
                    # 正在加工的工序
                    old_stage, old_col = np.where(old_solution.opIDsOnMchs == op_id)
                    if len(old_stage) > 0:
                        adjusted_start_times[stage][col] = old_solution.mchsStartTimes[old_stage[0]][old_col[0]]
                        adjusted_end_times[stage][col] = old_solution.mchsEndTimes[old_stage[0]][old_col[0]]
                else:
                    # 重新调度的工序
                    adjusted_start_times[stage][col] += failure_time
                    adjusted_end_times[stage][col] += failure_time
        
        return Solution(
            n_j=self.n_j,
            n_m=self.n_m,
            n_p=self.n_p,
            Ptij=data[0],
            opIDsOnMchs=schedule['opIDsOnMchs'].copy(),
            mchsStartTimes=adjusted_start_times,
            mchsEndTimes=adjusted_end_times,
            opIDsOn_para=schedule['opIDsOn_para'].copy()
        )
    
    def run_complete_workflow(self, failure_time=100, failure_stage=1, 
                              failure_machine=0, repair_duration=50, seed=42):
        """
        运行完整的故障处理流程
        
        参数:
            failure_time: 故障发生时间
            failure_stage: 故障发生阶段
            failure_machine: 故障机器ID
            repair_duration: 修复时长
            seed: 随机种子
            
        返回:
            dict: 完整的处理结果
        """
        np.random.seed(seed)
        
        print("=" * 70)
        print("机器故障动态调度演示")
        print("=" * 70)
        print(f"\n问题配置:")
        print(f"  - 炉次数: {self.n_j}")
        print(f"  - 阶段数: {self.n_m}")
        print(f"  - 并行机: {self.n_p}")
        print(f"  - 加工时间范围: [{self.low}, {self.high}]")
        
        # 1. 生成问题数据
        print("\n" + "-" * 70)
        print("步骤1: 生成问题数据")
        Protime = np.random.randint(low=self.low, high=self.high, size=(self.n_j, self.n_m))
        Proseq = np.tile(np.arange(1, self.n_m + 1), (self.n_j, 1))
        data = (Protime, Proseq)
        print(f"  - 生成 {self.n_j} 个炉次的加工时间数据")
        
        # 2. 生成初始调度方案
        print("\n" + "-" * 70)
        print("步骤2: 生成初始调度方案")
        t1 = time.time()
        initial_solution = self.generate_initial_schedule(data)
        t2 = time.time()
        print(f"  - 初始调度完成")
        print(f"  - Cmax (原始): {initial_solution.Cmax}")
        print(f"  - 调度耗时: {t2-t1:.4f}s")
        
        # 3. 模拟机器故障
        print("\n" + "-" * 70)
        print("步骤3: 模拟机器故障")
        failure = MachineFailure(
            failure_time=failure_time,
            failure_stage=failure_stage,
            failure_machine_id=failure_machine,
            repair_duration=repair_duration,
            failure_type='sudden'
        )
        print(f"  - 故障时间: {failure.failure_time}")
        print(f"  - 故障阶段: 阶段{failure.failure_stage + 1}")
        print(f"  - 故障机器: 机器{failure.failure_machine_id + 1}")
        print(f"  - 修复时长: {failure.repair_duration}")
        print(f"  - 恢复时间: {failure.recovery_time}")
        
        # 4. 分析故障影响
        print("\n" + "-" * 70)
        print("步骤4: 分析故障影响")
        impact = self.analyze_failure_impact(initial_solution, failure)
        print(f"  - 已完成工序: {impact['completed_count']}")
        print(f"  - 正在加工工序: {impact['in_progress_count']}")
        print(f"  - 受影响工序: {impact['affected_count']}")
        print(f"  - 待调度工序: {impact['pending_count']}")
        
        if impact['affected_ops']:
            print(f"  - 受影响工序详情:")
            for op in impact['affected_ops'][:5]:  # 最多显示5个
                print(f"      工序{op['op_id']}: 阶段{op['stage']+1}, "
                      f"时间[{op['start']}, {op['end']}]")
        
        # 5. 执行重调度
        print("\n" + "-" * 70)
        print("步骤5: 执行重调度")
        t3 = time.time()
        new_solution = self.reschedule(data, initial_solution, failure)
        t4 = time.time()
        print(f"  - 重调度完成")
        print(f"  - Cmax (新): {new_solution.Cmax}")
        print(f"  - 重调度耗时: {t4-t3:.4f}s")
        
        # 6. 评估结果
        print("\n" + "-" * 70)
        print("步骤6: 结果评估")
        cmax_increase = new_solution.Cmax - initial_solution.Cmax
        cmax_ratio = new_solution.Cmax / initial_solution.Cmax
        print(f"  - Cmax增量: {cmax_increase}")
        print(f"  - Cmax比率: {cmax_ratio:.4f}")
        print(f"  - 总调度时间: {(t2-t1) + (t4-t3):.4f}s")
        
        print("\n" + "=" * 70)
        print("故障处理完成!")
        print("=" * 70)
        
        return {
            'data': data,
            'initial_solution': initial_solution,
            'failure': failure,
            'impact': impact,
            'new_solution': new_solution,
            'cmax_increase': cmax_increase,
            'cmax_ratio': cmax_ratio,
            'time_initial': t2 - t1,
            'time_reschedule': t4 - t3
        }


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='机器故障动态调度主程序')
    
    # 问题规模
    parser.add_argument('--n_j', type=int, default=10, help='炉次数量')
    parser.add_argument('--n_m', type=int, default=5, help='加工阶段数')
    parser.add_argument('--low', type=int, default=40, help='加工时间下限')
    parser.add_argument('--high', type=int, default=45, help='加工时间上限')
    
    # 故障参数
    parser.add_argument('--failure_time', type=int, default=100, help='故障时间')
    parser.add_argument('--failure_stage', type=int, default=1, help='故障阶段 (0-indexed)')
    parser.add_argument('--failure_machine', type=int, default=0, help='故障机器ID (0-indexed)')
    parser.add_argument('--repair_duration', type=int, default=50, help='修复时长')
    
    # 其他
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--demo', action='store_true', help='运行演示模式')
    
    return parser.parse_args()


def demo():
    """演示模式：展示多种故障场景"""
    print("\n" + "=" * 70)
    print("机器故障动态调度 - 多场景演示")
    print("=" * 70)
    
    # 基本配置
    n_j, n_m = 10, 5
    n_p = [2] * n_m
    low, high = 40, 45
    
    scheduler = FailureScheduler(n_j=n_j, n_m=n_m, n_p=n_p, low=low, high=high)
    
    # 场景1: 早期故障
    print("\n" + "=" * 70)
    print("场景1: 早期故障 (t=50)")
    print("=" * 70)
    result1 = scheduler.run_complete_workflow(
        failure_time=50, 
        failure_stage=1, 
        failure_machine=0,
        repair_duration=40,
        seed=1
    )
    
    # 场景2: 中期故障
    print("\n" + "=" * 70)
    print("场景2: 中期故障 (t=120)")
    print("=" * 70)
    result2 = scheduler.run_complete_workflow(
        failure_time=120, 
        failure_stage=2, 
        failure_machine=1,
        repair_duration=50,
        seed=2
    )
    
    # 场景3: 短期故障
    print("\n" + "=" * 70)
    print("场景3: 短期故障 (修复时长=20)")
    print("=" * 70)
    result3 = scheduler.run_complete_workflow(
        failure_time=100, 
        failure_stage=1, 
        failure_machine=0,
        repair_duration=20,
        seed=3
    )
    
    # 场景比较
    print("\n" + "=" * 70)
    print("场景比较汇总")
    print("=" * 70)
    print(f"\n{'场景':<15} {'Cmax原始':<12} {'Cmax新':<12} {'增量':<10} {'比率':<10}")
    print("-" * 60)
    for i, result in enumerate([result1, result2, result3], 1):
        print(f"场景{i:<13} {result['initial_solution'].Cmax:<12} "
              f"{result['new_solution'].Cmax:<12} {result['cmax_increase']:<10} "
              f"{result['cmax_ratio']:.4f}")


def main():
    """主函数"""
    args = parse_args()
    
    if args.demo:
        demo()
    else:
        # 设置并行机数量
        n_p = [2] * args.n_m
        
        # 创建调度器
        scheduler = FailureScheduler(
            n_j=args.n_j,
            n_m=args.n_m,
            n_p=n_p,
            low=args.low,
            high=args.high
        )
        
        # 运行完整流程
        result = scheduler.run_complete_workflow(
            failure_time=args.failure_time,
            failure_stage=args.failure_stage,
            failure_machine=args.failure_machine,
            repair_duration=args.repair_duration,
            seed=args.seed
        )
        
        return result


if __name__ == '__main__':
    main()
