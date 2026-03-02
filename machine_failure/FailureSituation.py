# -*- coding: utf-8 -*-
# @Time : 2024/02
# @Author : Based on L2D Framework
# @File : FailureSituation.py
# @Objective : 机器故障工况类 - 管理机器故障状态和处理逻辑

import copy
import pickle
from datetime import datetime
import numpy as np
import sys
import os

# 添加父目录到路径以导入原有模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MachineFailure:
    """
    机器故障信息类
    
    用于描述单个机器故障事件的所有相关信息
    """
    
    def __init__(self, failure_time, failure_stage, failure_machine_id, repair_duration,
                 failure_type='sudden'):
        """
        初始化机器故障信息
        
        参数:
            failure_time (int): 故障发生时间
            failure_stage (int): 故障发生的加工阶段 (0-indexed)
            failure_machine_id (int): 故障机器在该阶段的并行机ID (0-indexed)
            repair_duration (int): 预计修复时长
            failure_type (str): 故障类型 
                - 'sudden': 突发故障
                - 'gradual': 渐进故障
                - 'maintenance': 计划维护
        """
        self.failure_time = failure_time
        self.failure_stage = failure_stage
        self.failure_machine_id = failure_machine_id
        self.repair_duration = repair_duration
        self.failure_type = failure_type
        
        # 计算机器恢复时间
        self.recovery_time = failure_time + repair_duration
        
        # 故障影响分析结果（初始化为空）
        self.affected_operations = []  # 受影响的工序ID列表
        self.interrupted_operation = None  # 被中断的工序（如果有）
        self.pending_operations = []  # 等待该机器的工序
        
    def __str__(self):
        return (f"MachineFailure(时间={self.failure_time}, 阶段={self.failure_stage}, "
                f"机器ID={self.failure_machine_id}, 修复时长={self.repair_duration}, "
                f"类型={self.failure_type})")
    
    def is_machine_down(self, time):
        """
        检查机器在指定时间是否处于故障状态
        
        参数:
            time (int): 查询时间
            
        返回:
            bool: True表示机器故障中，False表示正常
        """
        return self.failure_time <= time < self.recovery_time
    
    def get_available_time(self):
        """获取机器恢复可用的时间"""
        return self.recovery_time


class FailureSituation:
    """
    机器故障工况类
    
    继承并扩展原有的Situation类，增加机器故障管理功能
    """
    
    def __init__(self, base_situation, failures=None):
        """
        初始化机器故障工况
        
        参数:
            base_situation: 原始调度工况 (Situation对象或相关参数)
            failures: 故障列表 (MachineFailure对象列表) 或 None
        """
        # 复制基础工况的所有属性
        self.Num_heat = base_situation.Num_heat
        self.Num_process = base_situation.Num_process
        self.Mchslist = copy.deepcopy(base_situation.Mchslist)
        self.Protime = copy.deepcopy(base_situation.Protime)
        self.Proseq = copy.deepcopy(base_situation.Proseq)
        self.Cct = copy.deepcopy(base_situation.Cct) if hasattr(base_situation, 'Cct') else self.Protime[:, -1].copy()
        self.Pouridseqs = copy.deepcopy(base_situation.Pouridseqs)
        self.Mchids_Cc = copy.deepcopy(base_situation.Mchids_Cc)
        self.Num_pour = base_situation.Num_pour
        self.startTs_Cc = copy.deepcopy(base_situation.startTs_Cc) if hasattr(base_situation, 'startTs_Cc') else [0] * self.Num_pour
        self.Pournumseqs = copy.deepcopy(base_situation.Pournumseqs)
        self.low = base_situation.low
        self.high = base_situation.high
        
        # 如果有解决方案，也复制过来
        if hasattr(base_situation, 'opIDsOnMchs'):
            self.opIDsOnMchs = copy.deepcopy(base_situation.opIDsOnMchs)
            self.mchsStartTimes = copy.deepcopy(base_situation.mchsStartTimes)
            self.mchsEndTimes = copy.deepcopy(base_situation.mchsEndTimes)
            self.opIDsOn_para = copy.deepcopy(base_situation.opIDsOn_para)
            self.Cmax = base_situation.Cmax
        else:
            self.opIDsOnMchs = None
            self.mchsStartTimes = None
            self.mchsEndTimes = None
            self.opIDsOn_para = None
            self.Cmax = None
        
        # 故障相关属性
        self.failures = failures if failures else []
        self.original_solution = None  # 原始调度方案
        
        # 故障影响分析结果
        self.completed_ops = []  # 已完成的工序
        self.in_progress_ops = []  # 正在加工的工序
        self.affected_ops = []  # 受故障影响的工序
        self.pending_ops = []  # 待调度的工序
        
        # 工序状态标记矩阵
        # 0: 待调度, 1: 已完成, 2: 正在加工（需部分保留）, 3: 受故障影响
        self.op_status = np.zeros((self.Num_heat, self.Num_process), dtype=np.int32)
        
    def __str__(self):
        failure_info = f", 故障数={len(self.failures)}" if self.failures else ""
        return (f"FailureSituation(炉次数={self.Num_heat}, 加工阶段={self.Num_process}, "
                f"并行机={self.Mchslist}{failure_info})")
    
    def add_failure(self, failure):
        """
        添加一个机器故障
        
        参数:
            failure: MachineFailure对象 或 故障参数字典
        """
        if isinstance(failure, MachineFailure):
            self.failures.append(failure)
        elif isinstance(failure, dict):
            mf = MachineFailure(
                failure_time=failure['failure_time'],
                failure_stage=failure['failure_stage'],
                failure_machine_id=failure['failure_machine_id'],
                repair_duration=failure['repair_duration'],
                failure_type=failure.get('failure_type', 'sudden')
            )
            self.failures.append(mf)
        else:
            raise ValueError("failure参数必须是MachineFailure对象或字典")
    
    def set_original_solution(self, opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para):
        """
        设置原始调度方案
        
        参数:
            opIDsOnMchs: 机器上的工序ID矩阵
            mchsStartTimes: 各工序开始时间矩阵
            mchsEndTimes: 各工序结束时间矩阵
            opIDsOn_para: 各工序所在并行机ID矩阵
        """
        self.original_solution = {
            'opIDsOnMchs': copy.deepcopy(opIDsOnMchs),
            'mchsStartTimes': copy.deepcopy(mchsStartTimes),
            'mchsEndTimes': copy.deepcopy(mchsEndTimes),
            'opIDsOn_para': copy.deepcopy(opIDsOn_para)
        }
        self.opIDsOnMchs = copy.deepcopy(opIDsOnMchs)
        self.mchsStartTimes = copy.deepcopy(mchsStartTimes)
        self.mchsEndTimes = copy.deepcopy(mchsEndTimes)
        self.opIDsOn_para = copy.deepcopy(opIDsOn_para)
        self.Cmax = mchsEndTimes.max()
    
    def analyze_failure_impact(self, failure_time=None):
        """
        分析故障对当前调度方案的影响
        
        参数:
            failure_time: 故障发生时间，如果为None则使用第一个故障的时间
            
        返回:
            dict: 包含影响分析结果的字典
        """
        if self.original_solution is None:
            raise ValueError("需要先设置原始调度方案 (set_original_solution)")
        
        if failure_time is None:
            if len(self.failures) > 0:
                failure_time = self.failures[0].failure_time
            else:
                raise ValueError("需要指定故障时间或添加故障信息")
        
        # 重置状态
        self.completed_ops = []
        self.in_progress_ops = []
        self.affected_ops = []
        self.pending_ops = []
        self.op_status = np.zeros((self.Num_heat, self.Num_process), dtype=np.int32)
        
        opIDsOnMchs = self.original_solution['opIDsOnMchs']
        mchsStartTimes = self.original_solution['mchsStartTimes']
        mchsEndTimes = self.original_solution['mchsEndTimes']
        opIDsOn_para = self.original_solution['opIDsOn_para']
        
        # 遍历所有工序，分析其状态
        for stage_idx in range(self.Num_process):
            for heat_idx in range(self.Num_heat):
                op_id = opIDsOnMchs[stage_idx][heat_idx]
                if op_id < 0:
                    continue
                
                start_time = mchsStartTimes[stage_idx][heat_idx]
                end_time = mchsEndTimes[stage_idx][heat_idx]
                parallel_id = opIDsOn_para[stage_idx][heat_idx]
                
                # 计算工序在原始工序矩阵中的位置
                heat_id = op_id // self.Num_process
                process_id = op_id % self.Num_process
                
                # 判断工序状态
                if end_time <= failure_time:
                    # 已完成
                    self.completed_ops.append(op_id)
                    self.op_status[heat_id][process_id] = 1
                elif start_time < failure_time < end_time:
                    # 正在加工
                    self.in_progress_ops.append({
                        'op_id': op_id,
                        'heat_id': heat_id,
                        'process_id': process_id,
                        'stage_idx': stage_idx,
                        'parallel_id': parallel_id,
                        'start_time': start_time,
                        'end_time': end_time,
                        'remaining_time': end_time - failure_time
                    })
                    self.op_status[heat_id][process_id] = 2
                else:
                    # 待调度
                    self.pending_ops.append(op_id)
                    self.op_status[heat_id][process_id] = 0
        
        # 分析受故障直接影响的工序
        for failure in self.failures:
            if failure.failure_time != failure_time:
                continue
            
            stage = failure.failure_stage
            machine_id = failure.failure_machine_id
            
            # 检查正在加工的工序是否在故障机器上
            for op_info in self.in_progress_ops:
                if (op_info['stage_idx'] == stage and 
                    op_info['parallel_id'] == machine_id):
                    # 这个工序被故障中断
                    failure.interrupted_operation = op_info
                    op_id = op_info['op_id']
                    if op_id not in self.affected_ops:
                        self.affected_ops.append(op_id)
                    self.op_status[op_info['heat_id']][op_info['process_id']] = 3
            
            # 检查待调度工序中原本安排在故障机器上的
            for op_id in self.pending_ops:
                heat_id = op_id // self.Num_process
                process_id = op_id % self.Num_process
                
                # 查找这个工序在原方案中的位置
                for col_idx in range(opIDsOnMchs.shape[1]):
                    if opIDsOnMchs[stage][col_idx] == op_id:
                        if opIDsOn_para[stage][col_idx] == machine_id:
                            if op_id not in self.affected_ops:
                                self.affected_ops.append(op_id)
                            failure.pending_operations.append(op_id)
                        break
        
        # 返回分析结果
        return {
            'failure_time': failure_time,
            'completed_count': len(self.completed_ops),
            'in_progress_count': len(self.in_progress_ops),
            'affected_count': len(self.affected_ops),
            'pending_count': len(self.pending_ops),
            'completed_ops': self.completed_ops,
            'in_progress_ops': self.in_progress_ops,
            'affected_ops': self.affected_ops,
            'pending_ops': self.pending_ops,
            'op_status': self.op_status
        }
    
    def get_modified_processing_times(self, failure_time):
        """
        根据故障时间获取修改后的加工时间矩阵
        
        对于已完成的工序，加工时间设为0
        对于正在加工的工序，加工时间设为剩余时间
        
        参数:
            failure_time: 故障发生时间
            
        返回:
            tuple: (修改后的加工时间矩阵, 状态标记矩阵)
        """
        if self.original_solution is None:
            raise ValueError("需要先设置原始调度方案")
        
        # 先分析故障影响
        self.analyze_failure_impact(failure_time)
        
        # 创建修改后的加工时间矩阵
        modified_protime = copy.deepcopy(self.Protime).astype(np.float32)
        
        # 标记矩阵：0=需要调度, 1=已完成不需调度, 2=正在加工
        flag_nochange = np.zeros_like(modified_protime, dtype=np.int32)
        
        opIDsOnMchs = self.original_solution['opIDsOnMchs']
        mchsStartTimes = self.original_solution['mchsStartTimes']
        mchsEndTimes = self.original_solution['mchsEndTimes']
        
        for stage_idx in range(self.Num_process):
            for col_idx in range(self.Num_heat):
                op_id = opIDsOnMchs[stage_idx][col_idx]
                if op_id < 0:
                    continue
                
                start_time = mchsStartTimes[stage_idx][col_idx]
                end_time = mchsEndTimes[stage_idx][col_idx]
                
                heat_id = op_id // self.Num_process
                process_id = op_id % self.Num_process
                
                if start_time <= failure_time:
                    if end_time <= failure_time:
                        # 已完成，加工时间设为0，标记为1
                        modified_protime[heat_id][process_id] = 0
                        flag_nochange[heat_id][process_id] = 1
                    else:
                        # 正在加工，加工时间设为剩余时间，标记为2
                        remaining = end_time - failure_time
                        modified_protime[heat_id][process_id] = remaining
                        flag_nochange[heat_id][process_id] = 2
        
        return modified_protime, flag_nochange
    
    def is_machine_available(self, stage, parallel_id, time):
        """
        检查指定机器在指定时间是否可用
        
        参数:
            stage: 加工阶段
            parallel_id: 并行机ID
            time: 查询时间
            
        返回:
            bool: True表示可用，False表示不可用
        """
        for failure in self.failures:
            if (failure.failure_stage == stage and 
                failure.failure_machine_id == parallel_id and
                failure.is_machine_down(time)):
                return False
        return True
    
    def get_machine_recovery_time(self, stage, parallel_id):
        """
        获取指定机器的恢复时间
        
        参数:
            stage: 加工阶段
            parallel_id: 并行机ID
            
        返回:
            int: 恢复时间，如果没有故障则返回0
        """
        for failure in self.failures:
            if (failure.failure_stage == stage and 
                failure.failure_machine_id == parallel_id):
                return failure.recovery_time
        return 0
    
    def can_migrate_operation(self, op_id, target_parallel_id, target_time):
        """
        判断工序是否可以迁移到指定的并行机器
        
        参数:
            op_id: 工序ID
            target_parallel_id: 目标并行机ID
            target_time: 目标开始时间
            
        返回:
            bool: True表示可以迁移，False表示不可以
        """
        heat_id = op_id // self.Num_process
        process_id = op_id % self.Num_process
        stage = process_id  # 假设工序ID的余数就是阶段号
        
        # 检查目标并行机是否存在
        if target_parallel_id >= self.Mchslist[stage]:
            return False
        
        # 检查目标机器在目标时间是否可用
        if not self.is_machine_available(stage, target_parallel_id, target_time):
            return False
        
        return True
    
    def get_alternative_machines(self, stage, original_machine_id, time):
        """
        获取某阶段某时刻可用的替代机器列表
        
        参数:
            stage: 加工阶段
            original_machine_id: 原机器ID
            time: 查询时间
            
        返回:
            list: 可用的替代机器ID列表
        """
        alternatives = []
        for m_id in range(self.Mchslist[stage]):
            if m_id != original_machine_id and self.is_machine_available(stage, m_id, time):
                alternatives.append(m_id)
        return alternatives
    
    def save(self, filename=None):
        """
        保存故障工况到文件
        
        参数:
            filename: 文件名，如果为None则自动生成
        """
        if filename is None:
            formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"failure_situ_{self.Num_heat}_{self.Num_process}_{formatted_time}.pkl"
        
        filepath = os.path.join(os.path.dirname(__file__), 'data', filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        
        print(f"故障工况已保存到: {filepath}")
        return filepath
    
    @staticmethod
    def load(filepath):
        """
        从文件加载故障工况
        
        参数:
            filepath: 文件路径
            
        返回:
            FailureSituation: 加载的故障工况对象
        """
        with open(filepath, 'rb') as f:
            situation = pickle.load(f)
        return situation


class FailureGenerator:
    """
    故障场景生成器
    
    用于生成各种类型的故障场景，支持训练和测试
    """
    
    def __init__(self, n_m, n_p, seed=None):
        """
        初始化故障生成器
        
        参数:
            n_m: 加工阶段数
            n_p: 各阶段并行机数量列表
            seed: 随机种子
        """
        self.n_m = n_m
        self.n_p = n_p
        if seed is not None:
            np.random.seed(seed)
    
    def generate_single_failure(self, time_range, duration_range, exclude_stages=None):
        """
        生成单个随机故障
        
        参数:
            time_range: 故障时间范围 (min_time, max_time)
            duration_range: 修复时长范围 (min_duration, max_duration)
            exclude_stages: 排除的阶段列表（如连铸阶段通常不能故障）
            
        返回:
            MachineFailure: 生成的故障对象
        """
        # 选择故障阶段
        valid_stages = [s for s in range(self.n_m) 
                       if exclude_stages is None or s not in exclude_stages]
        if not valid_stages:
            valid_stages = list(range(self.n_m))
        
        stage = np.random.choice(valid_stages)
        
        # 选择故障机器
        machine_id = np.random.randint(0, self.n_p[stage])
        
        # 生成故障时间和持续时间
        failure_time = np.random.randint(time_range[0], time_range[1])
        repair_duration = np.random.randint(duration_range[0], duration_range[1])
        
        # 随机选择故障类型
        failure_types = ['sudden', 'gradual', 'maintenance']
        failure_type = np.random.choice(failure_types, p=[0.6, 0.3, 0.1])
        
        return MachineFailure(
            failure_time=failure_time,
            failure_stage=stage,
            failure_machine_id=machine_id,
            repair_duration=repair_duration,
            failure_type=failure_type
        )
    
    def generate_multiple_failures(self, num_failures, time_range, duration_range,
                                   min_interval=20, exclude_stages=None):
        """
        生成多个故障
        
        参数:
            num_failures: 故障数量
            time_range: 故障时间范围
            duration_range: 修复时长范围
            min_interval: 故障之间的最小时间间隔
            exclude_stages: 排除的阶段列表
            
        返回:
            list: MachineFailure对象列表
        """
        failures = []
        used_times = []
        
        for _ in range(num_failures):
            attempts = 0
            while attempts < 100:  # 最多尝试100次
                failure = self.generate_single_failure(time_range, duration_range, 
                                                       exclude_stages)
                
                # 检查与已有故障的时间间隔
                valid = True
                for t in used_times:
                    if abs(failure.failure_time - t) < min_interval:
                        valid = False
                        break
                
                if valid:
                    failures.append(failure)
                    used_times.append(failure.failure_time)
                    break
                
                attempts += 1
            
            if attempts >= 100:
                print(f"警告: 无法生成足够间隔的故障，已生成 {len(failures)}/{num_failures} 个")
                break
        
        return failures
    
    def generate_critical_failure(self, solution, Cmax):
        """
        生成关键路径上的故障（最大影响）
        
        参数:
            solution: 当前调度方案
            Cmax: 当前最大完工时间
            
        返回:
            MachineFailure: 在关键路径上的故障
        """
        opIDsOnMchs = solution['opIDsOnMchs']
        mchsEndTimes = solution['mchsEndTimes']
        opIDsOn_para = solution['opIDsOn_para']
        
        # 找到完工时间等于Cmax的工序（关键工序）
        critical_positions = np.where(mchsEndTimes == Cmax)
        
        if len(critical_positions[0]) > 0:
            idx = np.random.choice(len(critical_positions[0]))
            stage = critical_positions[0][idx]
            col = critical_positions[1][idx]
            
            machine_id = opIDsOn_para[stage][col]
            # 故障时间设在这个关键工序开始之前
            failure_time = max(0, mchsEndTimes[stage][col] - 
                              np.random.randint(20, 50))
            
            return MachineFailure(
                failure_time=failure_time,
                failure_stage=stage,
                failure_machine_id=machine_id,
                repair_duration=np.random.randint(30, 60),
                failure_type='sudden'
            )
        
        # 如果找不到关键工序，生成随机故障
        return self.generate_single_failure((0, int(Cmax * 0.7)), (30, 60))


if __name__ == '__main__':
    # 测试代码
    print("=" * 60)
    print("机器故障工况类测试")
    print("=" * 60)
    
    # 创建一个简单的基础工况用于测试
    class SimpleSituation:
        def __init__(self):
            self.Num_heat = 10
            self.Num_process = 5
            self.Mchslist = [2, 2, 2, 2, 2]
            self.Protime = np.random.randint(30, 50, size=(10, 5))
            self.Proseq = np.tile(np.arange(1, 6), (10, 1))
            self.Pouridseqs = [[i for i in range(10)]]
            self.Mchids_Cc = [0]
            self.Num_pour = 1
            self.Pournumseqs = [10]
            self.low = 30
            self.high = 50
    
    base_situ = SimpleSituation()
    
    # 创建故障对象
    failure1 = MachineFailure(
        failure_time=100,
        failure_stage=1,
        failure_machine_id=0,
        repair_duration=50,
        failure_type='sudden'
    )
    print(f"\n创建故障: {failure1}")
    print(f"机器在t=120是否故障: {failure1.is_machine_down(120)}")
    print(f"机器在t=160是否故障: {failure1.is_machine_down(160)}")
    
    # 创建故障工况
    failure_situ = FailureSituation(base_situ, [failure1])
    print(f"\n故障工况: {failure_situ}")
    
    # 测试故障生成器
    print("\n" + "=" * 60)
    print("故障生成器测试")
    print("=" * 60)
    
    generator = FailureGenerator(n_m=5, n_p=[2, 2, 2, 2, 2], seed=42)
    
    # 生成单个故障
    single_failure = generator.generate_single_failure(
        time_range=(50, 200),
        duration_range=(20, 60)
    )
    print(f"\n随机生成故障: {single_failure}")
    
    # 生成多个故障
    multiple_failures = generator.generate_multiple_failures(
        num_failures=3,
        time_range=(50, 300),
        duration_range=(20, 60),
        min_interval=30
    )
    print(f"\n生成多个故障:")
    for f in multiple_failures:
        print(f"  - {f}")
    
    print("\n测试完成!")
