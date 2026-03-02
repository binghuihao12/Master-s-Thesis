# 炼钢连铸调度项目完整指南 (L2D Project Complete Guide)

## 📚 写在最前面 - 给初学者的话

如果你是第一次接触这个项目，不要担心！这份文档会从最基础的概念开始，一步步带你理解整个项目。

**阅读建议：**
1. 先通读一遍，建立整体认知
2. 然后对照代码逐个模块理解
3. 最后尝试运行代码，加深印象

---

# 第一部分：基础概念篇

## 1. 什么是炼钢连铸调度？

### 1.1 炼钢生产流程

想象一下钢铁厂的生产过程：

```
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│  转炉   │ → │  精炼   │ → │  LF炉   │ → │ 软吹站  │ → │  连铸   │
│ (炼钢)  │    │ (提纯)  │    │ (加热)  │    │ (冷却)  │    │ (成型)  │
└─────────┘    └─────────┘    └─────────┘    └─────────┘    └─────────┘
   阶段1          阶段2          阶段3          阶段4          阶段5
```

- **转炉**：把铁水炼成钢水
- **精炼**：去除杂质，提高钢水质量
- **LF炉**：调整温度和成分
- **软吹站**：让钢水中的杂质上浮
- **连铸**：把钢水连续浇铸成钢坯

### 1.2 什么是"炉次"和"浇次"？

- **炉次 (Heat)**：一炉钢水，从转炉出来的一批钢水
- **浇次 (Cast)**：多个炉次连续在一台连铸机上浇铸
- **工序 (Operation)**：一个炉次在某个阶段的加工任务

**举例说明：**
```
假设有 10 个炉次，5 个阶段
那么总共有 10 × 5 = 50 个工序需要安排

炉次1: [工序1-转炉] → [工序2-精炼] → [工序3-LF炉] → [工序4-软吹] → [工序5-连铸]
炉次2: [工序6-转炉] → [工序7-精炼] → [工序8-LF炉] → [工序9-软吹] → [工序10-连铸]
...
炉次10: [工序46-转炉] → [工序47-精炼] → [工序48-LF炉] → [工序49-软吹] → [工序50-连铸]
```

### 1.3 什么是"调度"？

调度就是决定：**每个工序什么时候开始、在哪台机器上加工**。

**调度的目标**：让所有工序尽快完成，即最小化"最大完工时间"（Cmax）。

**约束条件**：
1. **工序顺序约束**：同一炉次的工序必须按顺序进行（先转炉再精炼...）
2. **机器约束**：同一台机器同一时间只能加工一个工序
3. **连铸约束**：同一浇次的炉次必须连续浇铸

### 1.4 什么是"并行机"？

每个阶段可能有多台机器可以使用：

```
阶段1（转炉）：   机器1  机器2
阶段2（精炼）：   机器1  机器2  机器3
阶段3（LF炉）：   机器1  机器2
阶段4（软吹站）： 机器1  机器2
阶段5（连铸）：   机器1  机器2
```

在代码中，用 `n_p = [2, 3, 2, 2, 2]` 表示每个阶段有几台并行机。

---

## 2. 什么是强化学习？

### 2.1 基本概念

强化学习就像训练一只小狗：
- **智能体 (Agent)**：小狗（我们的调度程序）
- **环境 (Environment)**：狗狗活动的世界（调度问题）
- **状态 (State)**：当前情况（哪些工序已完成、哪些在等待）
- **动作 (Action)**：选择做什么（选择下一个要调度的工序）
- **奖励 (Reward)**：表现好给奖励、表现差给惩罚

### 2.2 调度问题中的强化学习

```
┌─────────────────────────────────────────────────────────────┐
│                      调度环境 (Environment)                  │
│                                                              │
│   当前状态：                                                 │
│   - 工序1已完成 ✓                                           │
│   - 工序2正在加工中                                         │
│   - 工序3、4、5等待调度                                      │
│                                                              │
│   可选动作：工序3, 工序4, 工序5 中选一个                     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
                              ↓ 智能体选择动作
                              ↓ 选择工序3
                              ↓
┌─────────────────────────────────────────────────────────────┐
│   执行动作后：                                               │
│   - 工序3开始加工                                           │
│   - 计算奖励（等待时间越短奖励越高）                         │
│   - 转移到新状态                                            │
└─────────────────────────────────────────────────────────────┘
```

### 2.3 本项目使用的算法：PPO

**PPO (Proximal Policy Optimization)** 是一种强化学习算法：

```
PPO 的工作流程：
1. 用当前策略玩游戏，收集数据（状态、动作、奖励）
2. 用收集的数据更新策略
3. 限制策略更新幅度，保证稳定性
4. 重复上述过程
```

**通俗理解**：
- 想象你在学打游戏
- 你先按自己的方法玩几局（收集数据）
- 然后分析哪些操作好、哪些不好（计算奖励）
- 调整自己的策略，但不能改太多（PPO的clip机制）
- 继续玩、继续调整

---

## 3. 什么是图神经网络 (GNN)？

### 3.1 为什么需要GNN？

调度问题天然具有图结构：
- **节点**：每个工序
- **边**：工序之间的约束关系

```
工序1 ──→ 工序2 ──→ 工序3    （同一炉次的顺序约束）
  │         │         │
  ↓         ↓         ↓       （同一机器的资源约束）
工序6 ──→ 工序7 ──→ 工序8
```

GNN可以有效地处理这种图结构数据。

### 3.2 GNN的工作原理

**核心思想**：每个节点从它的邻居节点收集信息，更新自己的表示。

```
第1轮更新：
  节点1 收集 邻居2、邻居3 的信息 → 更新节点1的特征

第2轮更新：
  节点1 再次收集（已更新的）邻居2、邻居3 的信息 → 再次更新

经过多轮更新后，每个节点都"知道"了整个图的信息
```

**代码对应**：`models/graphcnn_congForSJSSP.py`

### 3.3 本项目的GNN结构

```
输入层：每个工序的特征 [完工时间下界, 是否完成]
   ↓
GNN层1：聚合邻居信息
   ↓
GNN层2：再次聚合
   ↓
GNN层3：最终聚合
   ↓
输出层：每个工序的嵌入表示 (64维向量)
```

---

## 4. Actor-Critic 架构

### 4.1 什么是Actor-Critic？

这是一种强化学习架构，有两个网络：

**Actor（演员）**：负责选动作
- 输入：当前状态
- 输出：每个动作的概率

**Critic（评论家）**：负责评估
- 输入：当前状态
- 输出：这个状态有多好（价值）

```
         ┌──────────────┐
         │   GNN特征    │
         │   提取网络   │
         └──────┬───────┘
                │ 节点嵌入
        ┌───────┴───────┐
        ↓               ↓
┌───────────────┐ ┌───────────────┐
│    Actor      │ │    Critic     │
│  (选择动作)   │ │  (评估价值)   │
└───────┬───────┘ └───────┬───────┘
        ↓               ↓
   动作概率分布      状态价值
```

### 4.2 代码对应

```python
# 文件：models/actor_critic.py

class ActorCritic(nn.Module):
    def __init__(self, ...):
        # GNN用于提取特征
        self.feature_extract = GraphCNN(...)
        
        # Actor网络
        self.actor = MLPActor(...)
        
        # Critic网络
        self.critic = MLPCritic(...)
```

---

# 第二部分：项目结构篇

## 5. 整体项目结构

```
L2D-main/
│
├── 核心调度逻辑
│   ├── JSSP_Env.py              ← 调度环境（gym风格）
│   ├── permissibleLS.py         ← 可行左移规则
│   ├── updateAdjMat.py          ← 更新邻接矩阵
│   └── updateEntTimeLB.py       ← 更新完工时间下界
│
├── 深度学习模型
│   ├── models/
│   │   ├── actor_critic.py      ← Actor-Critic网络
│   │   ├── graphcnn_congForSJSSP.py  ← 图神经网络
│   │   └── mlp.py               ← 多层感知机
│   │
│   └── PPO_jssp_multiInstances.py  ← PPO算法和训练逻辑
│
├── 参数和工具
│   ├── Params.py                ← 所有参数配置
│   ├── agent_utils.py           ← 动作选择工具
│   ├── mb_agg.py                ← 图池化工具
│   └── uniform_instance_gen.py  ← 数据生成
│
├── 炼钢专用模块
│   ├── paper_main/
│   │   ├── sss_Main.py          ← 单浇次静态调度
│   │   ├── mss_Main.py          ← 多浇次静态调度
│   │   ├── dynamic_steel_main.py ← 动态调度（新订单）
│   │   ├── Situation.py         ← 工况类
│   │   └── plotgant.py          ← 甘特图绘制
│   │
│   └── machine_failure/         ← 【新增】机器故障模块
│       ├── README.md
│       ├── FailureSituation.py
│       ├── FailureEnv.py
│       ├── train_failure.py
│       ├── test_failure.py
│       ├── failure_main.py
│       └── utils.py
│
├── 数据和模型存储
│   ├── DataGen/                 ← 训练/验证数据
│   ├── MyNetwork/               ← 训练好的模型参数
│   └── BenchDataNmpy/           ← 基准测试数据
│
└── 其他
    ├── validation.py            ← 验证函数
    ├── plotgant.py             ← 甘特图（根目录版）
    └── README.md               ← 项目说明
```

---

## 6. 核心文件详解

### 6.1 Params.py - 参数配置

这个文件定义了所有的超参数：

```python
# 问题规模参数
n_j = 24        # 炉次数量（工件数）
n_m = 5         # 加工阶段数
n_p = [4,4,4,4,2]  # 每个阶段的并行机数量
low = 40        # 加工时间下限
high = 45       # 加工时间上限

# 网络参数
num_layers = 3           # GNN层数
hidden_dim = 64          # 隐藏层维度
input_dim = 2            # 输入特征维度

# PPO参数
lr = 2e-5               # 学习率
gamma = 1               # 折扣因子
k_epochs = 1            # 每次更新的epoch数
eps_clip = 0.2          # PPO的clip参数
num_envs = 8            # 并行环境数
max_updates = 3000      # 最大训练次数
```

**如何修改参数**：
```bash
# 方法1：直接修改 Params.py 文件

# 方法2：命令行指定（如果支持）
python train.py --n_j 10 --n_m 5
```

### 6.2 JSSP_Env.py - 调度环境

这是整个项目的核心，定义了调度的"游戏规则"：

```python
class SJSSP(gym.Env):
    def __init__(self, n_j, n_m, n_p):
        """
        初始化环境
        
        n_j: 工件数（炉次数）
        n_m: 机器数（阶段数）
        n_p: 每阶段并行机数量
        """
        
    def reset(self, data):
        """
        重置环境，开始新的调度
        
        返回：
        - adj: 邻接矩阵（工序之间的关系）
        - fea: 特征矩阵（每个工序的特征）
        - omega: 当前可选的工序
        - mask: 哪些工件已完成
        """
        
    def step(self, action):
        """
        执行一个动作（调度一个工序）
        
        返回：
        - adj: 更新后的邻接矩阵
        - fea: 更新后的特征
        - reward: 奖励
        - done: 是否结束
        - omega: 新的可选工序
        - mask: 更新后的mask
        """
        
    def done(self):
        """检查是否所有工序都已调度"""
```

**状态表示**：

```python
# 每个工序的特征（2维）
fea = [
    完工时间下界 / 1000,    # 归一化后的LB值
    是否已完成             # 0或1
]

# 邻接矩阵表示工序之间的关系
adj[i][j] = 1  表示工序i指向工序j
```

**奖励设计**：

```python
# 奖励 = -(当前最大完工时间 - 上一步的最大完工时间)
reward = -(self.LBs.max() - self.max_endTime)

# 解释：
# - 如果这一步没有增加等待时间，reward = 0（好的）
# - 如果增加了等待时间，reward < 0（惩罚）
# - 目标是最小化总等待时间
```

### 6.3 PPO_jssp_multiInstances.py - 训练逻辑

**Memory类**：存储训练数据

```python
class Memory:
    def __init__(self):
        self.adj_mb = []        # 邻接矩阵
        self.fea_mb = []        # 特征
        self.candidate_mb = []  # 候选动作
        self.mask_mb = []       # mask
        self.a_mb = []          # 选择的动作
        self.r_mb = []          # 奖励
        self.done_mb = []       # 是否结束
        self.logprobs = []      # 动作的对数概率
```

**PPO类**：核心算法

```python
class PPO:
    def __init__(self, ...):
        # 创建策略网络（太子）
        self.policy = ActorCritic(...)
        
        # 复制一份（狸猫）用于采样
        self.policy_old = deepcopy(self.policy)
        
        # 优化器
        self.optimizer = torch.optim.Adam(...)
    
    def update(self, memories, ...):
        """
        用收集的数据更新策略
        
        核心公式：
        ratio = π_new(a|s) / π_old(a|s)
        advantage = R - V(s)
        loss = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
        """
```

**训练主循环**：

```python
def main():
    # 1. 创建多个环境
    envs = [SJSSP(...) for _ in range(num_envs)]
    
    # 2. 创建PPO
    ppo = PPO(...)
    
    # 3. 训练循环
    for i_update in range(max_updates):
        # 3.1 用当前策略采样
        for env in envs:
            adj, fea, omega, mask = env.reset(data)
            while not env.done():
                # 选择动作
                action = ppo.select_action(...)
                # 执行动作
                adj, fea, reward, done, omega, mask = env.step(action)
                # 保存数据
                memory.save(...)
        
        # 3.2 用数据更新策略
        loss = ppo.update(memories)
        
        # 3.3 验证和保存
        if i_update % 20 == 0:
            validate_and_save(ppo)
```

### 6.4 permissibleLS.py - 可行左移规则

这是一个关键的调度规则：**让每个工序尽可能早开始**。

```python
def permissibleLeftShift(a, durMat, mchMat, ...):
    """
    为工序a找到最早的开始时间
    
    步骤：
    1. 计算工件就绪时间（前一道工序完成时间）
    2. 计算每条并行线的机器就绪时间
    3. 检查是否可以插入到已有工序之间的空隙
    4. 选择最早可开始的位置
    """
```

**图示说明**：

```
机器1的时间线：
|----工序A----|         |----工序B----|

           ↑ 这里有空隙！
           
如果新工序C的加工时间 ≤ 空隙大小
且 工件就绪时间 ≤ 空隙开始时间
那么可以把C插入到空隙中
```

---

## 7. paper_main 文件夹详解

这个文件夹包含了炼钢连铸的专用代码：

### 7.1 Situation.py - 工况类

```python
class Situation:
    """
    管理一个调度问题的所有信息
    """
    def __init__(self, ...):
        self.Num_heat = n_j          # 炉次数
        self.Num_process = n_m       # 阶段数
        self.Mchslist = n_p          # 并行机数量
        self.Protime = Protime       # 加工时间矩阵
        self.Proseq = Proseq         # 加工顺序
        self.Pouridseqs = [...]      # 浇次信息
        self.Mchids_Cc = [...]       # 各浇次对应的连铸机
```

### 7.2 sss_Main.py - 单浇次静态调度

**核心技巧：时间反转**

炼钢调度的特殊之处：连铸阶段的炉次顺序是固定的（同一浇次必须连续浇铸）。

为了处理这个约束，代码使用了"时间反转"技巧：

```
正向顺序：转炉 → 精炼 → LF炉 → 软吹 → 连铸
反转顺序：连铸 → 软吹 → LF炉 → 精炼 → 转炉

在反转后的问题上调度，然后把结果再反转回来
```

```python
def fakeData(situation):
    """
    反转数据，生成虚拟工况
    
    1. 反转加工时间的顺序
    2. 反转并行机数量的顺序
    3. 设置连铸阶段的"虚拟时间"（用于保证连铸顺序）
    """

def realsol(mchsStartTimes, mchsEndTimes, ...):
    """
    把反转后的结果转换回正常顺序
    """
```

### 7.3 dynamic_steel_main.py - 动态调度（新订单）

处理生产过程中新订单到达的情况：

```python
def ds_main():
    # 1. 生成初始调度方案
    initial_solution = steelSP(initial_situation)
    
    # 2. 模拟新订单到达
    new_orders = generate_new_orders()
    
    # 3. 分析当前状态
    #    - 哪些工序已完成？
    #    - 哪些正在加工？
    #    - 哪些还未开始？
    
    # 4. 基于当前状态重新调度
    new_solution = usenet(new_situation, ...)
    
    # 5. 合并结果
    final_solution = merge_solutions(...)
```

---

# 第三部分：机器故障模块详解

## 8. 机器故障模块设计

### 8.1 机器故障的特点

与新订单扰动不同，机器故障有其特殊性：

| 特点 | 新订单扰动 | 机器故障 |
|-----|----------|---------|
| 影响范围 | 增加新的工序 | 影响正在进行和待进行的工序 |
| 时间约束 | 只有新订单的约束 | 机器在一段时间内不可用 |
| 处理方式 | 把新工序加入调度 | 迁移或等待 |

### 8.2 FailureSituation.py 详解

**MachineFailure类**：描述一个故障事件

```python
class MachineFailure:
    def __init__(self, failure_time, failure_stage, failure_machine_id, 
                 repair_duration, failure_type='sudden'):
        """
        failure_time: 故障发生时间（比如t=100）
        failure_stage: 故障发生在哪个阶段（0=转炉, 1=精炼, ...）
        failure_machine_id: 那个阶段的哪台机器故障了（0, 1, ...）
        repair_duration: 修复需要多长时间
        failure_type: 故障类型（突发、渐进、维护）
        
        自动计算:
        recovery_time = failure_time + repair_duration
        """
    
    def is_machine_down(self, time):
        """
        检查某个时间点机器是否处于故障状态
        
        如果 failure_time ≤ time < recovery_time，返回True
        """
```

**FailureSituation类**：管理故障工况

```python
class FailureSituation:
    def analyze_failure_impact(self, failure_time):
        """
        分析故障对当前调度的影响
        
        把工序分成四类：
        1. completed_ops: 已完成的工序（不受影响）
        2. in_progress_ops: 正在加工的工序
           - 如果在故障机器上：受影响
           - 如果不在故障机器上：继续加工
        3. affected_ops: 直接受故障影响的工序
        4. pending_ops: 还未开始的工序（需要重新调度）
        """
    
    def get_modified_processing_times(self, failure_time):
        """
        根据故障时间，修改加工时间矩阵
        
        - 已完成的工序：加工时间设为0
        - 正在加工的工序：加工时间设为剩余时间
        - 其他工序：保持原来的加工时间
        """
```

**FailureGenerator类**：生成随机故障

```python
class FailureGenerator:
    def generate_single_failure(self, time_range, duration_range, exclude_stages=None):
        """
        随机生成一个故障
        
        time_range: 故障时间范围，如(50, 200)
        duration_range: 修复时长范围，如(20, 60)
        exclude_stages: 排除的阶段（比如连铸阶段不能故障）
        """
```

### 8.3 FailureEnv.py 详解

继承自原有的SJSSP环境，增加故障处理：

```python
class FailureEnv(gym.Env):
    def __init__(self, n_j, n_m, n_p, failure_info=None):
        """
        failure_info = {
            'failures': [MachineFailure对象列表],
            'failure_time': 第一个故障发生的时间
        }
        """
        # 构建机器不可用时间窗口
        self.machine_unavailable = self._build_unavailable_windows()
    
    def is_machine_available(self, stage, parallel_id, start_time, duration):
        """
        检查机器在指定时间段是否可用
        
        检查 [start_time, start_time + duration] 是否与
        故障时间窗口 [failure_time, recovery_time] 重叠
        """
    
    def get_earliest_available_time(self, stage, parallel_id, ready_time, duration):
        """
        获取机器最早可用时间
        
        如果 ready_time 落在故障窗口内，
        返回 recovery_time（故障恢复后才能开始）
        """
    
    def permissible_left_shift_with_failure(self, ...):
        """
        修改后的可行左移规则
        
        在原来的基础上增加：
        - 检查机器可用性
        - 如果目标机器故障，尝试其他并行机
        - 如果所有机器都不可用，等待恢复
        """
```

### 8.4 train_failure.py 详解

训练故障处理策略：

```python
class FailureTrainer:
    def __init__(self, args):
        # 故障相关参数
        self.failure_prob = 0.5  # 每次训练生成故障的概率
        self.failure_generator = FailureGenerator(...)
    
    def _create_failure_env(self, with_failure=True):
        """
        创建环境，可能带有随机故障
        """
        if with_failure and random() < self.failure_prob:
            failure = self.failure_generator.generate_single_failure(...)
            env = FailureEnv(..., failure_info={...})
        else:
            env = FailureEnv(...)  # 无故障环境
        return env
    
    def train(self):
        """
        训练循环
        
        特点：
        - 随机生成故障场景
        - 让模型学会处理各种故障情况
        - 保存在故障场景下表现最好的模型
        """
```

### 8.5 failure_main.py 详解

完整的故障处理流程：

```python
class FailureScheduler:
    def run_complete_workflow(self, failure_time, failure_stage, ...):
        """
        完整流程：
        
        步骤1: 生成问题数据
               生成加工时间和机器分配
        
        步骤2: 生成初始调度方案
               使用神经网络生成调度方案
        
        步骤3: 模拟机器故障
               创建MachineFailure对象
        
        步骤4: 分析故障影响
               识别已完成、正在进行、受影响、待调度的工序
        
        步骤5: 执行重调度
               基于当前状态，使用神经网络重新调度
        
        步骤6: 评估结果
               计算Cmax增量、Cmax比率等指标
        """
```

---

# 第四部分：运行指南

## 9. 环境配置

### 9.1 Python环境

```bash
# 推荐使用Anaconda创建虚拟环境
conda create -n l2d python=3.8
conda activate l2d
```

### 9.2 安装依赖

```bash
# PyTorch（根据你的CUDA版本选择）
# CPU版本
pip install torch torchvision

# CUDA版本（以CUDA 11.8为例）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 其他依赖
pip install numpy
pip install gym
pip install matplotlib
pip install visdom  # 可选，用于训练可视化
```

### 9.3 验证安装

```python
import torch
import numpy as np
import gym

print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")
print(f"NumPy版本: {np.__version__}")
```

---

## 10. 训练模型

### 10.1 训练基础调度模型

```bash
# 进入项目根目录
cd L2D-main

# 运行训练（使用默认参数）
python PPO_jssp_multiInstances.py

# 训练完成后，模型保存在 MyNetwork/ 文件夹
```

### 10.2 训练机器故障处理模型

```bash
# 进入机器故障模块
cd machine_failure

# 运行训练
python train_failure.py --n_j 10 --n_m 5 --max_updates 3000

# 参数说明：
# --n_j 10           炉次数量
# --n_m 5            阶段数量
# --max_updates 3000 训练轮次
# --failure_prob 0.5 故障概率

# 模型保存在 machine_failure/networks/ 文件夹
```

### 10.3 使用Visdom监控训练

```bash
# 启动Visdom服务器（在另一个终端）
python -m visdom.server

# 打开浏览器访问 http://localhost:8097
# 可以实时看到训练曲线
```

---

## 11. 测试和使用模型

### 11.1 测试基础调度

```bash
# 在 PPO_jssp_multiInstances.py 中
# 取消注释 usenet() 函数调用
python PPO_jssp_multiInstances.py
```

### 11.2 测试机器故障处理

```bash
# 单次测试
python test_failure.py --failure_time 100 --failure_stage 1

# 批量测试
python test_failure.py --batch_test --num_instances 100

# 策略比较
python test_failure.py --compare --num_instances 50
```

### 11.3 运行完整演示

```bash
# 运行主程序
python failure_main.py

# 运行多场景演示
python failure_main.py --demo

# 自定义参数
python failure_main.py --n_j 12 --n_m 5 --failure_time 80 --repair_duration 40
```

---

## 12. 常见问题解答

### Q1: 训练时出现 "CUDA out of memory"

**解决方法**：
```python
# 方法1：减少batch size（修改Params.py）
num_envs = 4  # 从8改为4

# 方法2：使用CPU训练
device = "cpu"  # 修改Params.py
```

### Q2: 找不到模型文件

**解决方法**：
```bash
# 确保先训练模型
python PPO_jssp_multiInstances.py

# 检查模型是否生成
ls MyNetwork/  # Linux/Mac
dir MyNetwork  # Windows
```

### Q3: 验证数据不存在

**解决方法**：
```bash
# 生成验证数据
cd DataGen
python generate_data.py
```

### Q4: 甘特图显示乱码

**解决方法**：
```python
# 在绘图代码中添加中文字体设置
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows
plt.rcParams['axes.unicode_minus'] = False
```

---

# 第五部分：代码修改指南

## 13. 如何修改问题规模

### 13.1 修改炉次和阶段数

```python
# 文件：Params.py

# 修改炉次数
parser.add_argument('--n_j', type=int, default=10)  # 改为10个炉次

# 修改阶段数
parser.add_argument('--n_m', type=int, default=5)   # 改为5个阶段

# 修改并行机数量
parser.add_argument('--n_p', type=int, default=[2,2,2,2,2])  # 每阶段2台机器
```

### 13.2 生成匹配的训练数据

```python
# 文件：DataGen/generate_data.py

# 修改数据生成参数
n_j = 10
n_m = 5
```

## 14. 如何添加新的约束

### 14.1 修改环境

```python
# 文件：JSSP_Env.py 或 FailureEnv.py

def step(self, action):
    # 在这里添加新约束的检查
    if not self.check_new_constraint(action):
        # 处理违反约束的情况
        pass
```

### 14.2 修改可行左移规则

```python
# 文件：permissibleLS.py

def permissibleLeftShift(a, ...):
    # 在计算开始时间时考虑新约束
    # 添加新的约束检查
    pass
```

## 15. 如何修改奖励函数

```python
# 文件：JSSP_Env.py

def step(self, action):
    # 原始奖励
    reward = -(self.LBs.max() - self.max_endTime)
    
    # 可以添加额外的奖励项
    # 例如：惩罚机器空闲时间
    idle_penalty = self.calculate_idle_time() * 0.1
    reward -= idle_penalty
    
    # 例如：奖励快速完成关键工序
    if action in self.critical_ops:
        reward += 0.5
```

---

# 第六部分：理论深入

## 16. 析取图表示

### 16.1 什么是析取图？

析取图是表示调度问题的经典方法：

```
节点：每个工序
有向弧（→）：必须满足的顺序约束
  - 同一工件的工序之间
析取弧（---）：二选一的约束
  - 同一机器上的工序之间，顺序待定
```

**图示**：

```
工件1: 工序1 ──→ 工序2 ──→ 工序3
         │          │          │
         │   析取弧 │   析取弧 │
         ↓          ↓          ↓
工件2: 工序4 ──→ 工序5 ──→ 工序6
```

### 16.2 代码中的实现

```python
# 邻接矩阵
self.adj = np.zeros((n_tasks, n_tasks))

# 工序顺序约束（有向弧）
# 工序i的下一道工序是i+1
conj_nei_up_stream = np.eye(n_tasks, k=-1)  # 指向前一道工序

# 当调度一个工序时，确定析取弧的方向
def getNghbs(action, opIDsOnMchs):
    # 找到同一机器上的前后工序
    # 建立有向连接
```

## 17. 完工时间下界 (LBs)

### 17.1 什么是LBs？

LBs (Lower Bound of End Time) 是每个工序完工时间的下界估计：
- 假设没有机器冲突
- 每个工序紧接着前一道工序完成就开始
- 得到理论上最早的完工时间

### 17.2 计算方法

```python
# 文件：updateEntTimeLB.py

def calEndTimeLB(temp1, dur_cp):
    """
    temp1: 每个工序的实际完成时间（已调度的）
    dur_cp: 加工时间矩阵
    
    计算方式：累加工序的加工时间
    """
    LBs = np.cumsum(dur_cp, axis=1)
    # 考虑已调度工序的实际完成时间
    LBs = np.maximum(LBs, temp1)
    return LBs
```

### 17.3 用途

1. **作为特征**：告诉神经网络每个工序的"紧迫程度"
2. **计算奖励**：`reward = -(LBs.max() - previous_LBs.max())`

---

## 18. PPO算法详解

### 18.1 核心思想

PPO的目标是：在更新策略时，不要改变太多，保持稳定。

### 18.2 数学公式

**策略梯度**：
```
∇J(θ) = E[∇log π_θ(a|s) · A(s,a)]

其中：
- π_θ(a|s): 策略（给定状态s，选择动作a的概率）
- A(s,a): 优势函数（这个动作有多好）
```

**PPO的改进**：
```
L(θ) = E[min(r_t · A_t, clip(r_t, 1-ε, 1+ε) · A_t)]

其中：
- r_t = π_new(a|s) / π_old(a|s)  （新旧策略的比值）
- ε = 0.2  （clip参数）
```

### 18.3 代码对应

```python
# 文件：PPO_jssp_multiInstances.py

def update(self, memories, ...):
    # 计算优势
    advantages = rewards - vals.view(-1).detach()
    
    # 计算策略比值
    ratios = torch.exp(logprobs - old_logprobs.detach())
    
    # PPO loss
    surr1 = ratios * advantages
    surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
    p_loss = -torch.min(surr1, surr2).mean()
    
    # 价值loss
    v_loss = MSE(vals, rewards)
    
    # 总loss
    loss = p_loss + 0.5 * v_loss
```

---

# 第七部分：扩展与改进

## 19. 可能的改进方向

### 19.1 网络结构改进

```python
# 使用更复杂的GNN（如GAT）
class GraphAttentionNetwork(nn.Module):
    # 使用注意力机制聚合邻居信息
    pass

# 使用Transformer
class SchedulingTransformer(nn.Module):
    # 使用自注意力处理工序关系
    pass
```

### 19.2 奖励函数改进

```python
# 多目标优化
reward = (
    -cmax_increase        # 最小化完工时间
    - 0.1 * idle_time     # 最小化空闲时间
    - 0.1 * tardiness     # 最小化延迟
)
```

### 19.3 加入更多约束

- 设备维护时间窗口
- 工人排班约束
- 能源消耗约束
- 质量约束

---

## 20. 参考资料

### 学术论文
1. **L2D原论文**: "Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning" (NeurIPS 2020)

### 在线资源
- PyTorch官方教程: https://pytorch.org/tutorials/
- 强化学习教程: https://spinningup.openai.com/
- 图神经网络教程: https://pytorch-geometric.readthedocs.io/

### 相关书籍
- 《强化学习》- Sutton & Barto
- 《深度学习》- Goodfellow等

---

# 附录

## A. 代码文件清单

| 文件 | 功能 | 重要程度 |
|-----|------|---------|
| Params.py | 参数配置 | ⭐⭐⭐⭐⭐ |
| JSSP_Env.py | 调度环境 | ⭐⭐⭐⭐⭐ |
| PPO_jssp_multiInstances.py | 训练逻辑 | ⭐⭐⭐⭐⭐ |
| models/actor_critic.py | 神经网络 | ⭐⭐⭐⭐ |
| models/graphcnn_congForSJSSP.py | 图神经网络 | ⭐⭐⭐⭐ |
| permissibleLS.py | 左移规则 | ⭐⭐⭐⭐ |
| paper_main/Situation.py | 工况类 | ⭐⭐⭐ |
| machine_failure/*.py | 故障模块 | ⭐⭐⭐⭐ |

## B. 术语表

| 术语 | 英文 | 解释 |
|-----|------|-----|
| 炉次 | Heat | 一炉钢水 |
| 浇次 | Cast | 多个连续浇铸的炉次 |
| 工序 | Operation | 一个加工步骤 |
| 完工时间 | Cmax/Makespan | 最后一个工序完成的时间 |
| 左移 | Left Shift | 把工序尽可能早安排 |
| 析取图 | Disjunctive Graph | 表示调度问题的图 |
| 状态 | State | 当前调度情况 |
| 动作 | Action | 选择下一个调度的工序 |
| 奖励 | Reward | 对动作好坏的评价 |
| 策略 | Policy | 选择动作的规则 |

---

**文档版本**: 1.0  
**最后更新**: 2024年2月  
**作者**: 基于L2D框架

如有疑问，请仔细阅读代码注释或参考原始论文。祝学习顺利！🎓
