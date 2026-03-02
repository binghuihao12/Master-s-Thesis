# -*- coding: utf-8 -*-
# @Time : 2024/02
# @Author : Based on L2D Framework
# @File : FailureEnv.py
# @Objective : 支持机器故障处理的调度环境

import copy
import gym
import numpy as np
from gym.utils import EzPickle
import sys
import os

# 添加父目录到路径以导入原有模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from updateEntTimeLB import calEndTimeLB
from Params import configs
from updateAdjMat import getActionNbghs


def override(fn):
    """override decorator"""
    return fn


class FailureEnv(gym.Env, EzPickle):
    """
    支持机器故障处理的炼钢连铸调度环境
    
    继承自原有的SJSSP环境，增加了故障处理相关功能：
    1. 支持机器故障时间窗口
    2. 支持工序迁移到其他并行机器
    3. 支持基于已有调度状态的重调度
    """
    
    def __init__(self, n_j, n_m, n_p, failure_info=None):
        """
        初始化故障调度环境
        
        参数:
            n_j (int): 炉次数量 (工件数)
            n_m (int): 加工阶段数 (机器类型数)
            n_p (list): 各阶段并行机数量列表
            failure_info (dict): 故障信息，包含:
                - failures: 故障列表
                - failure_time: 故障发生时间
        """
        EzPickle.__init__(self)
        
        self.step_count = 0
        self.number_of_jobs = n_j  # 炉次数目
        self.number_of_machines = n_m  # 阶段数
        self.number_of_process = n_p  # 各阶段并行机个数
        self.number_of_tasks = self.number_of_jobs * self.number_of_machines
        
        # 各工件第一道工序的ID
        self.first_col = np.arange(start=0, stop=self.number_of_tasks, step=1).reshape(
            self.number_of_jobs, -1)[:, 0]
        # 各工件最后一道工序的ID
        self.last_col = np.arange(start=0, stop=self.number_of_tasks, step=1).reshape(
            self.number_of_jobs, -1)[:, -1]
        
        self.getEndTimeLB = calEndTimeLB
        self.getNghbs = getActionNbghs
        
        # 故障相关属性
        self.failure_info = failure_info if failure_info else {}
        self.failures = self.failure_info.get('failures', [])
        self.failure_time = self.failure_info.get('failure_time', None)
        
        # 机器不可用时间窗口: machine_unavailable[stage][parallel_id] = [(start, end), ...]
        self.machine_unavailable = self._build_unavailable_windows()
        
        # 重调度相关
        self.is_rescheduling = False
        self.fixed_ops = set()  # 已固定的工序（不可修改）
        self.original_solution = None
        
    def _build_unavailable_windows(self):
        """
        构建机器不可用时间窗口
        
        返回:
            dict: 各机器的不可用时间窗口
        """
        unavailable = {}
        for stage in range(self.number_of_machines):
            unavailable[stage] = {}
            for p_id in range(self.number_of_process[stage]):
                unavailable[stage][p_id] = []
        
        for failure in self.failures:
            stage = failure.failure_stage
            p_id = failure.failure_machine_id
            if stage in unavailable and p_id in unavailable[stage]:
                unavailable[stage][p_id].append(
                    (failure.failure_time, failure.recovery_time)
                )
        
        return unavailable
    
    def is_machine_available(self, stage, parallel_id, start_time, duration):
        """
        检查机器在指定时间段是否可用
        
        参数:
            stage: 加工阶段
            parallel_id: 并行机ID
            start_time: 开始时间
            duration: 持续时间
            
        返回:
            bool: True表示可用，False表示不可用
        """
        if stage not in self.machine_unavailable:
            return True
        if parallel_id not in self.machine_unavailable[stage]:
            return True
        
        end_time = start_time + duration
        
        for unavail_start, unavail_end in self.machine_unavailable[stage][parallel_id]:
            # 检查时间段是否有重叠
            if not (end_time <= unavail_start or start_time >= unavail_end):
                return False
        
        return True
    
    def get_earliest_available_time(self, stage, parallel_id, ready_time, duration):
        """
        获取机器最早可用的开始时间
        
        参数:
            stage: 加工阶段
            parallel_id: 并行机ID
            ready_time: 工件就绪时间
            duration: 工序持续时间
            
        返回:
            int: 最早可开始时间
        """
        if stage not in self.machine_unavailable:
            return ready_time
        if parallel_id not in self.machine_unavailable[stage]:
            return ready_time
        
        current_start = ready_time
        
        # 检查所有不可用窗口
        for unavail_start, unavail_end in sorted(self.machine_unavailable[stage][parallel_id]):
            # 如果当前开始时间+持续时间与不可用窗口有冲突
            if current_start < unavail_end and current_start + duration > unavail_start:
                # 需要在不可用窗口结束后开始
                current_start = unavail_end
        
        return current_start
    
    def done(self):
        """检查是否所有工序都已调度完成"""
        if len(self.partial_sol_sequeence) == self.number_of_tasks:
            return True
        return False
    
    @override
    def step(self, action):
        """
        执行动作（选择一个工序进行调度）
        
        参数:
            action: 工序ID
            
        返回:
            tuple: (adj, fea, reward, done, candidate, mask)
        """
        if action not in self.partial_sol_sequeence:
            # 更新基本信息
            row = action // self.number_of_machines
            col = action % self.number_of_machines
            self.step_count += 1
            self.finished_mark[row, col] = 1
            dur_a = self.dur[row, col]
            self.partial_sol_sequeence.append(action)
            
            # 计算机器相关信息
            mch_a = np.take(self.m, action) - 1
            n_p_a = self.number_of_process[mch_a]
            
            # 使用支持故障的可行左移规则
            startTime_a, flag, parallel_id = self.permissible_left_shift_with_failure(
                a=action, 
                durMat=self.dur, 
                mchMat=self.m,
                mchsStartTimes=self.mchsStartTimes, 
                opIDsOnMchs=self.opIDsOnMchs,
                opIDsOn_para=self.opIDsOn_para, 
                n_p=n_p_a
            )
            
            self.flags.append(flag)
            
            # 更新omega和mask
            if action not in self.last_col:
                self.omega[action // self.number_of_machines] += 1
            else:
                self.mask[action // self.number_of_machines] = 1
            
            self.temp1[row, col] = startTime_a + dur_a
            self.LBs = calEndTimeLB(self.temp1, self.dur_cp)
            
            # 更新邻接矩阵
            precd, succd = self.getNghbs(action, self.opIDsOnMchs)
            self.adj[action] = 0
            self.adj[action, action] = 1
            if action not in self.first_col:
                self.adj[action, action - 1] = 1
            self.adj[action, precd] = 1
            self.adj[succd, action] = 1
            if flag and precd != action and succd != action:
                self.adj[succd, precd] = 0
        
        # 准备返回值
        fea = np.concatenate((
            self.LBs.reshape(-1, 1) / configs.et_normalize_coef,
            self.finished_mark.reshape(-1, 1)
        ), axis=1)
        
        reward = -(self.LBs.max() - self.max_endTime)
        if reward == 0:
            reward = configs.rewardscale
            self.posRewards += reward
        
        self.max_endTime = self.LBs.max()
        
        return self.adj, fea, reward, self.done(), self.omega, self.mask
    
    def permissible_left_shift_with_failure(self, a, durMat, mchMat, mchsStartTimes, 
                                            opIDsOnMchs, opIDsOn_para, n_p):
        """
        支持机器故障的可行左移规则
        
        在原有可行左移规则的基础上，考虑机器故障时间窗口约束
        
        参数:
            a: 动作（工序ID）
            durMat: 加工时间矩阵
            mchMat: 机器分配矩阵
            mchsStartTimes: 各机器开始时间矩阵
            opIDsOnMchs: 各机器上的工序ID矩阵
            opIDsOn_para: 各工序的并行机ID矩阵
            n_p: 当前阶段的并行机数量
            
        返回:
            tuple: (开始时间, 是否插入, 并行机ID)
        """
        dur_a = np.take(durMat, a)
        mch_a = np.take(mchMat, a) - 1
        
        # 计算工件就绪时间
        jobRdyTime_a = self._calc_job_ready_time(a, durMat, mchMat, mchsStartTimes, opIDsOnMchs)
        
        # 获取当前阶段的信息
        startTimesForMchOfa = mchsStartTimes[mch_a]
        opsIDsForMchOfa = opIDsOnMchs[mch_a]
        opIDsOn_paraOfa = opIDsOn_para[mch_a]
        
        # 计算每条并行线的机器就绪时间
        mchRdyTimeOfa = self._calc_machine_ready_time_per_line(
            n_p, durMat, opIDsOn_paraOfa, opsIDsForMchOfa, startTimesForMchOfa
        )
        
        best_start_time = float('inf')
        best_flag = False
        best_parallel_id = 0
        best_updates = None
        
        # 遍历所有并行线，找到最早可开始的位置
        for p_index in range(n_p):
            startTimesForMchOfa_temp = startTimesForMchOfa.copy()
            opsIDsForMchOfa_temp = opsIDsForMchOfa.copy()
            opIDsOn_paraOfa_temp = opIDsOn_paraOfa.copy()
            
            # 计算在这条并行线上的最早开始时间
            mchRdyTime_a = mchRdyTimeOfa[p_index]
            base_start_time = max(jobRdyTime_a, mchRdyTime_a)
            
            # 考虑机器故障约束，获取调整后的开始时间
            adjusted_start_time = self.get_earliest_available_time(
                mch_a, p_index, base_start_time, dur_a
            )
            
            # 检查是否可以在这条线上调度
            if self.is_machine_available(mch_a, p_index, adjusted_start_time, dur_a):
                flag = False
                
                # 查找插入位置
                index = np.where(startTimesForMchOfa == -configs.high)[0]
                if len(index) > 0:
                    index = index[0]
                    startTimesForMchOfa_temp[index] = adjusted_start_time
                    opsIDsForMchOfa_temp[index] = a
                    opIDsOn_paraOfa_temp[index] = p_index
                    
                    if adjusted_start_time < best_start_time:
                        best_start_time = adjusted_start_time
                        best_flag = flag
                        best_parallel_id = p_index
                        best_updates = (
                            startTimesForMchOfa_temp.copy(),
                            opsIDsForMchOfa_temp.copy(),
                            opIDsOn_paraOfa_temp.copy()
                        )
        
        # 应用最佳更新
        if best_updates is not None:
            startTimesForMchOfa[:] = best_updates[0]
            opsIDsForMchOfa[:] = best_updates[1]
            opIDsOn_paraOfa[:] = best_updates[2]
        else:
            # 如果所有机器都不可用，使用恢复时间最早的机器
            best_start_time = float('inf')
            for p_index in range(n_p):
                recovery_time = self._get_machine_recovery_time(mch_a, p_index)
                mchRdyTime_a = max(mchRdyTimeOfa[p_index], recovery_time)
                start_time = max(jobRdyTime_a, mchRdyTime_a)
                
                if start_time < best_start_time:
                    best_start_time = start_time
                    best_parallel_id = p_index
            
            index = np.where(startTimesForMchOfa == -configs.high)[0][0]
            startTimesForMchOfa[index] = best_start_time
            opsIDsForMchOfa[index] = a
            opIDsOn_paraOfa[index] = best_parallel_id
        
        return best_start_time, best_flag, best_parallel_id
    
    def _calc_job_ready_time(self, a, durMat, mchMat, mchsStartTimes, opIDsOnMchs):
        """计算工件就绪时间"""
        jobPredecessor = a - 1 if a % mchMat.shape[1] != 0 else None
        if jobPredecessor is not None:
            durJobPredecessor = np.take(durMat, jobPredecessor)
            mchJobPredecessor = np.take(mchMat, jobPredecessor) - 1
            jobRdyTime_a = (mchsStartTimes[mchJobPredecessor][
                np.where(opIDsOnMchs[mchJobPredecessor] == jobPredecessor)] + 
                durJobPredecessor).item()
        else:
            jobRdyTime_a = 0
        return jobRdyTime_a
    
    def _calc_machine_ready_time_per_line(self, n_p, durMat, opIDsOn_paraOfa, 
                                          opsIDsForMchOfa, startTimesForMchOfa):
        """计算每条并行线的机器就绪时间"""
        mchRdyTimeOfa = []
        for p_index in range(n_p):
            if p_index not in opIDsOn_paraOfa:
                mchRdyTime_a = 0
            else:
                opIDsOnMchPIndex = opsIDsForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
                startTimesMchPIndex = startTimesForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
                
                temp_end = []
                for i in range(len(opIDsOnMchPIndex)):
                    mchPredecessor = opIDsOnMchPIndex[i]
                    durMchPredecessor = np.take(durMat, mchPredecessor)
                    end_time = (startTimesMchPIndex[i] + durMchPredecessor).item()
                    temp_end.append(end_time)
                mchRdyTime_a = max(temp_end) if temp_end else 0
            
            mchRdyTimeOfa.append(mchRdyTime_a)
        return mchRdyTimeOfa
    
    def _get_machine_recovery_time(self, stage, parallel_id):
        """获取机器恢复时间"""
        if stage not in self.machine_unavailable:
            return 0
        if parallel_id not in self.machine_unavailable[stage]:
            return 0
        
        max_recovery = 0
        for _, unavail_end in self.machine_unavailable[stage][parallel_id]:
            max_recovery = max(max_recovery, unavail_end)
        return max_recovery
    
    @override
    def reset(self, data):
        """
        重置环境
        
        参数:
            data: 包含加工时间和机器分配的数据元组
            
        返回:
            tuple: (adj, fea, omega, mask)
        """
        self.step_count = 0
        self.m = data[-1]
        self.dur = data[0].astype(np.single)
        self.dur_cp = np.copy(self.dur)
        
        # 记录动作历史
        self.partial_sol_sequeence = []
        self.flags = []
        self.posRewards = 0
        
        # 初始化邻接矩阵
        conj_nei_up_stream = np.eye(self.number_of_tasks, k=-1, dtype=np.single)
        conj_nei_low_stream = np.eye(self.number_of_tasks, k=1, dtype=np.single)
        conj_nei_up_stream[self.first_col] = 0
        conj_nei_low_stream[self.last_col] = 0
        self_as_nei = np.eye(self.number_of_tasks, dtype=np.single)
        self.adj = self_as_nei + conj_nei_up_stream
        
        # 初始化特征
        self.LBs = np.cumsum(self.dur, axis=1, dtype=np.single)
        self.initQuality = self.LBs.max() if not configs.init_quality_flag else 0
        self.max_endTime = self.initQuality
        self.finished_mark = np.zeros_like(self.m, dtype=np.single)
        
        fea = np.concatenate((
            self.LBs.reshape(-1, 1) / configs.et_normalize_coef,
            self.finished_mark.reshape(-1, 1)
        ), axis=1)
        
        # 初始化可行工序和掩码
        self.omega = self.first_col.astype(np.int64)
        self.mask = np.full(shape=self.number_of_jobs, fill_value=0, dtype=bool)
        
        # 初始化机器相关矩阵
        self.mchsStartTimes = -configs.high * np.ones_like(self.dur.transpose(), dtype=np.int32)
        self.opIDsOnMchs = -self.number_of_jobs * np.ones_like(self.dur.transpose(), dtype=np.int32)
        self.opIDsOn_para = -max(self.number_of_process) * np.ones_like(self.dur.transpose(), dtype=np.int32)
        
        self.temp1 = np.zeros_like(self.dur, dtype=np.single)
        
        return self.adj, fea, self.omega, self.mask
    
    def reset_with_failure(self, data, old_solution, flag_nochange, failure_situation):
        """
        基于故障信息重置环境，用于重调度
        
        参数:
            data: 包含修改后加工时间的数据
            old_solution: 原始调度方案
            flag_nochange: 状态标记矩阵
            failure_situation: 故障工况对象
            
        返回:
            tuple: (adj, fea, omega, mask)
        """
        # 首先正常重置
        self.reset(data)
        
        # 标记这是重调度模式
        self.is_rescheduling = True
        self.original_solution = old_solution
        
        # 更新故障信息
        if failure_situation is not None:
            self.failures = failure_situation.failures
            self.failure_time = failure_situation.failures[0].failure_time if failure_situation.failures else None
            self.machine_unavailable = self._build_unavailable_windows()
        
        # 恢复已完成和正在进行的工序状态
        m, n = old_solution['opIDsOnMchs'].shape
        
        for i in range(n):
            for j in range(m):
                old_m_index = m - 1 - j  # 反向访问阶段
                a = old_solution['opIDsOnMchs'][old_m_index][i]
                if a < 0:
                    continue
                
                row_index = a // m
                col_index = a % m
                
                # 找到新方案中的插入位置
                new_col_index = np.where(self.opIDsOnMchs[j] == -self.number_of_jobs)[0]
                if len(new_col_index) == 0:
                    continue
                new_col_index = new_col_index[0]
                
                if flag_nochange[row_index][col_index] in [1, 2]:
                    # 已完成或正在进行的工序
                    self.mchsStartTimes[j][new_col_index] = 0
                    self.opIDsOnMchs[j][new_col_index] = old_solution['opIDsOnMchs'][old_m_index][i]
                    self.opIDsOn_para[j][new_col_index] = old_solution['opIDsOn_para'][old_m_index][i]
                    self.fixed_ops.add(a)
                    
                    # 执行预步骤
                    self._prestep(a, flag_nochange[row_index][col_index])
        
        return self.adj, self.get_features(), self.omega, self.mask
    
    def _prestep(self, action, status):
        """
        预步骤：用于恢复已固定工序的状态
        
        参数:
            action: 工序ID
            status: 状态标记 (1=已完成, 2=正在进行)
        """
        if action in self.partial_sol_sequeence:
            return
        
        row = action // self.number_of_machines
        col = action % self.number_of_machines
        self.step_count += 1
        self.finished_mark[row, col] = 1
        dur_a = self.dur[row, col]
        self.partial_sol_sequeence.append(action)
        
        # 更新omega和mask
        if action not in self.last_col:
            self.omega[action // self.number_of_machines] += 1
        else:
            self.mask[action // self.number_of_machines] = 1
        
        # 对于已完成的工序，开始时间为0
        startTime_a = 0
        self.temp1[row, col] = startTime_a + dur_a
        self.LBs = calEndTimeLB(self.temp1, self.dur_cp)
        
        # 更新邻接矩阵
        precd, succd = self.getNghbs(action, self.opIDsOnMchs)
        self.adj[action] = 0
        self.adj[action, action] = 1
        if action not in self.first_col:
            self.adj[action, action - 1] = 1
        self.adj[action, precd] = 1
        self.adj[succd, action] = 1
        
        self.max_endTime = self.LBs.max()
    
    def get_features(self):
        """获取当前特征"""
        return np.concatenate((
            self.LBs.reshape(-1, 1) / configs.et_normalize_coef,
            self.finished_mark.reshape(-1, 1)
        ), axis=1)
    
    def update_failure_info(self, failures):
        """
        更新故障信息
        
        参数:
            failures: 新的故障列表
        """
        self.failures = failures
        self.machine_unavailable = self._build_unavailable_windows()
    
    def get_current_schedule(self):
        """
        获取当前调度方案
        
        返回:
            dict: 包含调度方案信息的字典
        """
        durAlongMchs = np.take(self.dur, self.opIDsOnMchs)
        mchsEndTimes = self.mchsStartTimes + durAlongMchs
        
        return {
            'opIDsOnMchs': self.opIDsOnMchs.copy(),
            'mchsStartTimes': self.mchsStartTimes.copy(),
            'mchsEndTimes': mchsEndTimes,
            'opIDsOn_para': self.opIDsOn_para.copy(),
            'Cmax': mchsEndTimes.max()
        }


class FailureEnvFactory:
    """
    故障环境工厂类
    
    用于创建不同配置的故障调度环境
    """
    
    @staticmethod
    def create_basic_env(n_j, n_m, n_p):
        """创建基本环境（无故障）"""
        return FailureEnv(n_j=n_j, n_m=n_m, n_p=n_p)
    
    @staticmethod
    def create_single_failure_env(n_j, n_m, n_p, failure_time, failure_stage, 
                                  failure_machine, repair_duration):
        """创建单故障环境"""
        from FailureSituation import MachineFailure
        
        failure = MachineFailure(
            failure_time=failure_time,
            failure_stage=failure_stage,
            failure_machine_id=failure_machine,
            repair_duration=repair_duration
        )
        
        failure_info = {
            'failures': [failure],
            'failure_time': failure_time
        }
        
        return FailureEnv(n_j=n_j, n_m=n_m, n_p=n_p, failure_info=failure_info)
    
    @staticmethod
    def create_multi_failure_env(n_j, n_m, n_p, failures):
        """创建多故障环境"""
        failure_time = min(f.failure_time for f in failures) if failures else None
        
        failure_info = {
            'failures': failures,
            'failure_time': failure_time
        }
        
        return FailureEnv(n_j=n_j, n_m=n_m, n_p=n_p, failure_info=failure_info)


if __name__ == '__main__':
    print("=" * 60)
    print("机器故障调度环境测试")
    print("=" * 60)
    
    # 基本参数
    n_j = 10
    n_m = 5
    n_p = [2, 2, 2, 2, 2]
    
    # 创建环境
    env = FailureEnv(n_j=n_j, n_m=n_m, n_p=n_p)
    
    # 生成测试数据
    np.random.seed(42)
    times = np.random.randint(30, 50, size=(n_j, n_m))
    machines = np.tile(np.arange(1, n_m + 1), (n_j, 1))
    data = (times, machines)
    
    # 测试重置
    adj, fea, candidate, mask = env.reset(data)
    print(f"\n环境重置成功!")
    print(f"  - 邻接矩阵形状: {adj.shape}")
    print(f"  - 特征形状: {fea.shape}")
    print(f"  - 候选动作: {candidate}")
    print(f"  - 掩码: {mask}")
    
    # 测试随机调度
    print("\n执行随机调度...")
    step_count = 0
    while not env.done():
        valid_actions = candidate[np.where(mask == 0)]
        if len(valid_actions) == 0:
            break
        action = np.random.choice(valid_actions)
        adj, fea, reward, done, candidate, mask = env.step(action)
        step_count += 1
    
    schedule = env.get_current_schedule()
    print(f"  - 总步数: {step_count}")
    print(f"  - 完工时间 Cmax: {schedule['Cmax']}")
    
    # 测试带故障的环境
    print("\n" + "=" * 60)
    print("带故障的环境测试")
    print("=" * 60)
    
    from FailureSituation import MachineFailure
    
    failure = MachineFailure(
        failure_time=100,
        failure_stage=1,
        failure_machine_id=0,
        repair_duration=50
    )
    
    failure_env = FailureEnvFactory.create_single_failure_env(
        n_j=n_j, n_m=n_m, n_p=n_p,
        failure_time=100, failure_stage=1,
        failure_machine=0, repair_duration=50
    )
    
    adj, fea, candidate, mask = failure_env.reset(data)
    
    # 测试机器可用性检查
    print(f"\n机器可用性测试:")
    print(f"  - 阶段1机器0在t=80: {failure_env.is_machine_available(1, 0, 80, 30)}")
    print(f"  - 阶段1机器0在t=120: {failure_env.is_machine_available(1, 0, 120, 30)}")
    print(f"  - 阶段1机器1在t=120: {failure_env.is_machine_available(1, 1, 120, 30)}")
    
    # 执行调度
    print("\n执行带故障约束的调度...")
    step_count = 0
    while not failure_env.done():
        valid_actions = candidate[np.where(mask == 0)]
        if len(valid_actions) == 0:
            break
        action = np.random.choice(valid_actions)
        adj, fea, reward, done, candidate, mask = failure_env.step(action)
        step_count += 1
    
    schedule = failure_env.get_current_schedule()
    print(f"  - 总步数: {step_count}")
    print(f"  - 完工时间 Cmax: {schedule['Cmax']}")
    
    print("\n测试完成!")
