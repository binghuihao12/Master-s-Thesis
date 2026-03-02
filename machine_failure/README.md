# 机器故障动态调度模块 (Machine Failure Dynamic Scheduling)

## 项目概述

本模块是基于 L2D (Learning to Dispatch) 框架的扩展，专门针对**机器故障**场景下的动态调度问题。该模块利用图神经网络 (GNN) 和近端策略优化 (PPO) 算法，实现炼钢连铸生产过程中机器故障时的智能重调度。

---

## 目录结构

```
machine_failure/
├── README.md                    # 本文档 - 详细项目说明
├── FailureSituation.py          # 机器故障工况类 - 管理故障状态
├── FailureEnv.py                # 机器故障调度环境 - 强化学习环境
├── train_failure.py             # 训练脚本 - 训练机器故障处理策略
├── test_failure.py              # 推理脚本 - 测试和评估模型
├── failure_main.py              # 主程序入口 - 完整的故障调度流程
├── utils.py                     # 工具函数 - 辅助功能
├── plotgant_failure.py          # 甘特图绘制 - 可视化故障调度结果
└── networks/                    # 保存训练好的网络参数
    └── (训练后生成的.pth文件)
```

---

## 核心概念与原理

### 1. 机器故障类型

在炼钢连铸生产中，机器故障主要包括以下类型：

| 故障类型 | 说明 | 影响范围 |
|---------|------|---------|
| **突发故障** | 机器在运行过程中突然发生故障 | 正在加工的工序需要重新调度 |
| **渐进故障** | 机器性能逐渐下降，最终失效 | 可提前预警和调整 |
| **维护停机** | 计划性维护导致的停机 | 可预知并提前规划 |

### 2. 故障处理策略

本模块支持多种故障处理策略：

1. **等待修复 (Wait for Repair)**
   - 暂停受影响工序，等待机器修复后继续
   - 适用于短期故障或无替代机器的情况

2. **工序迁移 (Operation Migration)**
   - 将受影响工序迁移到同阶段的其他并行机器
   - 适用于有备用并行机器的情况

3. **重新调度 (Rescheduling)**
   - 基于当前状态重新生成完整调度方案
   - 适用于故障影响较大的情况

4. **混合策略 (Hybrid Strategy)**
   - 结合多种策略，根据具体情况智能选择
   - 由神经网络学习最优策略

### 3. 问题建模

#### 3.1 状态空间 (State Space)

状态由以下特征组成：
- **节点特征**: 每个工序的完工时间下界 (LBs) 和完成状态
- **图结构**: 工序之间的顺序约束和机器约束
- **故障信息**: 故障机器ID、故障时间、预计修复时间
- **受影响工序**: 需要重新调度的工序列表

#### 3.2 动作空间 (Action Space)

每一步选择一个可行工序进行调度：
- 动作为工序ID
- 需满足工序顺序约束
- 需考虑机器可用性约束

#### 3.3 奖励函数 (Reward Function)

```python
reward = -(LBs.max() - max_endTime_prev)  # 最小化等待时间增量
```

额外考虑故障处理的奖励：
- 快速响应故障：正奖励
- 最小化故障影响范围：正奖励
- 避免工序冲突：惩罚

---

## 核心算法

### 1. 图神经网络 (GNN) - 特征提取

使用 GIN (Graph Isomorphism Network) 进行图特征提取：

```
输入: 工序特征 (完工时间下界, 完成状态)
     邻接矩阵 (工序顺序约束)

GNN层: h^(k) = MLP(h^(k-1) + Aggregate({h^(k-1)_j : j ∈ N(i)}))

输出: 节点嵌入 h_nodes (每个工序的表示)
     图嵌入 h_pooled (全局状态表示)
```

### 2. Actor-Critic 网络

```
Actor (策略网络):
  输入: [候选工序特征, 全局特征]
  输出: 各候选工序的选择概率 π(a|s)

Critic (价值网络):
  输入: 全局特征
  输出: 状态价值估计 V(s)
```

### 3. PPO 算法更新

```python
# 优势函数
A = R - V(s)

# 策略损失 (带clip)
ratio = π_new(a|s) / π_old(a|s)
L_policy = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)

# 价值损失
L_value = MSE(V(s), R)

# 总损失
L = L_policy + c1 * L_value + c2 * entropy_loss
```

---

## 机器故障处理流程

### 流程图

```
┌─────────────────────────────────────────────────────────────┐
│                    初始调度方案生成                           │
│         (使用预训练模型生成初始调度方案)                       │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    生产执行阶段                              │
│              (按调度方案执行生产)                            │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼ (发生故障)
┌─────────────────────────────────────────────────────────────┐
│                    故障检测与识别                            │
│        - 故障时间 (failure_time)                            │
│        - 故障机器 (failure_machine)                         │
│        - 故障阶段 (failure_stage)                           │
│        - 预计修复时间 (repair_duration)                      │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    状态固定与分析                            │
│        - 识别已完成工序 (completed)                          │
│        - 识别正在加工工序 (in_progress)                      │
│        - 识别受影响工序 (affected)                           │
│        - 识别待调度工序 (pending)                            │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    重调度策略选择                            │
│    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐       │
│    │  等待修复   │  │  工序迁移   │  │  完全重调度  │       │
│    └─────────────┘  └─────────────┘  └─────────────┘       │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    神经网络重调度                            │
│        - 构建新的调度环境状态                                │
│        - 使用PPO策略网络生成动作                             │
│        - 考虑故障约束的可行左移规则                           │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    新调度方案生成                            │
│        - 合并固定部分和重调度部分                            │
│        - 验证方案可行性                                     │
│        - 计算新的完工时间                                   │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    结果评估与可视化                          │
│        - 计算完工时间增量                                   │
│        - 绘制甘特图                                         │
│        - 性能指标统计                                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 使用指南

### 1. 环境要求

```
Python >= 3.7
PyTorch >= 1.7.0
NumPy >= 1.19.0
Gym >= 0.17.0
Matplotlib >= 3.3.0
Visdom >= 0.1.8 (可选，用于训练可视化)
```

### 2. 训练模型

```python
# 训练机器故障处理策略
python train_failure.py --n_j 10 --n_m 5 --max_updates 3000

# 参数说明:
# --n_j: 炉次数量 (工件数)
# --n_m: 加工阶段数 (机器类型数)
# --max_updates: 最大训练迭代次数
```

### 3. 测试模型

```python
# 测试单个故障场景
python test_failure.py --n_j 10 --n_m 5 --failure_time 100 --failure_machine 2

# 批量测试
python test_failure.py --batch_test --num_instances 100
```

### 4. 运行主程序

```python
# 完整的故障调度流程演示
python failure_main.py

# 自定义参数
python failure_main.py --n_j 12 --n_m 5 --failure_time 80 --repair_duration 50
```

---

## 代码详解

### 1. FailureSituation 类

管理故障状态的核心类：

```python
class FailureSituation:
    def __init__(self, base_situation, failure_time, failure_machine, 
                 failure_stage, repair_duration):
        """
        初始化故障工况
        
        参数:
            base_situation: 原始调度工况 (Situation对象)
            failure_time: 故障发生时间
            failure_machine: 故障机器ID (在该阶段的并行机ID)
            failure_stage: 故障发生的加工阶段
            repair_duration: 预计修复时长
        """
        
    def analyze_impact(self, solution):
        """分析故障对当前调度方案的影响"""
        
    def get_affected_operations(self):
        """获取受影响的工序列表"""
        
    def can_migrate(self, operation):
        """判断工序是否可以迁移到其他并行机"""
```

### 2. FailureEnv 类

支持故障处理的调度环境：

```python
class FailureEnv(SJSSP):
    def __init__(self, n_j, n_m, n_p, failure_info=None):
        """
        初始化故障调度环境
        
        参数:
            n_j: 炉次数量
            n_m: 加工阶段数
            n_p: 各阶段并行机数量列表
            failure_info: 故障信息字典
        """
        
    def reset_with_failure(self, data, old_solution, failure_situation):
        """基于故障信息重置环境"""
        
    def step(self, action):
        """执行动作，考虑故障约束"""
        
    def is_machine_available(self, stage, parallel_id, time):
        """检查机器在指定时间是否可用"""
```

### 3. 训练流程

```python
def train_failure_policy():
    """训练机器故障处理策略"""
    
    # 1. 初始化环境和PPO
    envs = [FailureEnv(...) for _ in range(num_envs)]
    ppo = PPO(...)
    
    # 2. 训练循环
    for i_update in range(max_updates):
        # 2.1 随机生成故障场景
        failure_scenarios = generate_random_failures()
        
        # 2.2 收集经验数据
        for env, failure in zip(envs, failure_scenarios):
            adj, fea, candidate, mask = env.reset_with_failure(...)
            while not env.done():
                action = ppo.select_action(...)
                adj, fea, reward, done, candidate, mask = env.step(action)
                memories.append(...)
        
        # 2.3 PPO更新
        loss = ppo.update(memories)
        
        # 2.4 验证和保存
        if i_update % 20 == 0:
            validate_and_save(ppo)
```

---

## 性能评估指标

### 1. 完工时间指标

| 指标 | 计算方式 | 说明 |
|-----|---------|------|
| Cmax_original | 原始方案完工时间 | 未发生故障时的完工时间 |
| Cmax_failure | 故障后完工时间 | 故障重调度后的完工时间 |
| Cmax_increase | Cmax_failure - Cmax_original | 完工时间增量 |
| Cmax_ratio | Cmax_failure / Cmax_original | 完工时间比率 |

### 2. 调度效率指标

| 指标 | 计算方式 | 说明 |
|-----|---------|------|
| 重调度时间 | 神经网络推理时间 | 生成新方案所需时间 |
| 工序迁移率 | 迁移工序数 / 受影响工序数 | 成功迁移的比例 |
| 机器利用率 | 实际加工时间 / 总时间 | 各机器的利用效率 |

### 3. 鲁棒性指标

| 指标 | 说明 |
|-----|------|
| 平均性能退化 | 多次故障下的平均性能下降 |
| 最坏情况性能 | 最严重故障场景下的性能 |
| 恢复速度 | 从故障到恢复正常生产的时间 |

---

## 进阶功能

### 1. 多故障处理

支持同时处理多个机器故障：

```python
failure_info = {
    'failures': [
        {'time': 100, 'stage': 1, 'machine': 0, 'duration': 50},
        {'time': 150, 'stage': 2, 'machine': 1, 'duration': 30},
    ]
}
```

### 2. 故障预测集成

可与故障预测模型集成，提前调整调度：

```python
# 预测故障
predicted_failure = failure_predictor.predict(sensor_data)

# 提前调整
if predicted_failure.probability > 0.8:
    preemptive_reschedule(predicted_failure)
```

### 3. 在线学习

支持在线学习，持续优化策略：

```python
# 从实际故障案例学习
ppo.online_update(real_failure_experience)
```

---

## 与原有代码的关系

本模块与原有代码的对应关系：

| 本模块 | 原有代码 | 说明 |
|-------|---------|------|
| FailureSituation | Situation | 扩展了故障信息管理 |
| FailureEnv | JSSP_Env | 扩展了故障约束处理 |
| train_failure | PPO_jssp_multiInstances | 专门用于故障场景训练 |
| failure_main | dynamic_steel_main | 机器故障版本的动态调度 |

---

## 理论基础

### 1. 析取图表示 (Disjunctive Graph)

炼钢连铸调度问题可以用析取图表示：
- **节点**: 每个工序 (operation)
- **有向弧**: 工序顺序约束 (precedence constraints)
- **析取弧**: 同机器工序的顺序关系 (disjunctive constraints)

故障发生后：
- 故障机器相关的析取弧需要重新考虑
- 某些有向弧可能需要调整

### 2. 可行左移规则 (Permissible Left Shift)

在调度过程中，使用可行左移规则确保：
- 每个工序尽可能早开始
- 满足工序顺序约束
- 考虑机器可用性约束
- **新增**: 考虑机器故障时间窗口约束

### 3. 时间反转技巧

炼钢连铸的特殊约束（连铸阶段的固定顺序）通过时间反转处理：
1. 将工序顺序反转
2. 在反转后的问题上进行调度
3. 将结果反转回正常顺序

故障处理时需要特别注意这个反转关系。

---

## 常见问题 (FAQ)

### Q1: 如何选择故障处理策略？

A: 系统会根据以下因素自动选择最优策略：
- 故障持续时间
- 是否有可用并行机器
- 受影响工序的数量
- 对整体完工时间的影响

### Q2: 训练需要多长时间？

A: 取决于问题规模：
- 10×5 规模: 约 1-2 小时
- 20×10 规模: 约 3-5 小时
- 使用GPU可显著加速

### Q3: 如何处理连续发生的多个故障？

A: 每次故障发生时：
1. 保存当前调度状态
2. 分析新故障的影响
3. 基于已有状态进行重调度
4. 合并所有约束生成新方案

---

## 参考文献

1. **L2D原始论文**: "Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning" (NeurIPS 2020)

2. **炼钢连铸调度**: 钢铁生产调度问题的混合流水车间建模

3. **图神经网络**: Graph Isomorphism Network (GIN) 用于图结构学习

4. **PPO算法**: Proximal Policy Optimization 近端策略优化

---

## 更新日志

- **v1.0.0** (2024-02): 初始版本，支持基本的机器故障处理
- 待更新: 多故障并发处理、故障预测集成

---

## 联系方式

如有问题或建议，请联系项目维护者。

