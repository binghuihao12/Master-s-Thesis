# PPO_jssp_multiInstances.py 详细代码说明

## 一、文件概述

**文件路径**: `PPO_jssp_multiInstances.py`

**功能**: 本文件是整个项目的核心训练模块，实现了PPO(Proximal Policy Optimization)算法，用于训练调度策略网络。

**主要类和函数**:
- `Memory`: 经验回放缓冲区
- `PPO`: PPO算法实现类
- `main()`: 主训练函数
- `usenet()`: 使用训练好的网络求解
- `steelSP()`: 炼钢调度求解函数

---

## 二、导入模块分析

```python
from datetime import datetime                    # 时间处理
from visdom import Visdom                        # 可视化工具
import plotgant                                  # 甘特图绘制
from mb_agg import *                            # 批量聚合函数
from agent_utils import eval_actions            # 动作评估
from agent_utils import select_action           # 动作选择
from models.actor_critic import ActorCritic     # Actor-Critic网络
from copy import deepcopy                       # 深拷贝
import torch                                    # PyTorch深度学习框架
import time                                     # 时间计算
import torch.nn as nn                           # 神经网络模块
import numpy as np                              # 数值计算
from Params import configs                      # 参数配置
from validation import validate, validate_my    # 验证函数
from permissibleLS import permissibleLeftShift  # 许可左移
import matplotlib.pyplot as plt                 # 绑图库
```

---

## 三、Memory类详解

### 3.1 类定义
```python
class Memory:
    def __init__(self):
        self.adj_mb = []           # 邻接矩阵缓冲区
        self.fea_mb = []           # 特征矩阵缓冲区
        self.candidate_mb = []     # 候选工序缓冲区
        self.mask_mb = []          # 掩码缓冲区
        self.a_mb = []             # 动作缓冲区
        self.r_mb = []             # 奖励缓冲区
        self.done_mb = []          # 结束标志缓冲区
        self.logprobs = []         # 对数概率缓冲区
```

### 3.2 功能说明
Memory类是一个经验回放缓冲区，用于存储智能体与环境交互过程中产生的所有数据。这些数据后续将用于PPO算法的策略更新。

### 3.3 数据结构说明

| 属性 | 数据类型 | 说明 |
|------|----------|------|
| adj_mb | list | 存储每步的邻接矩阵，表示工序间的约束关系 |
| fea_mb | list | 存储每步的特征矩阵，包含工序的结束时间下界和完成标志 |
| candidate_mb | list | 存储每步的候选工序集合 |
| mask_mb | list | 存储每步的工件完成标志 |
| a_mb | list | 存储每步选择的动作索引 |
| r_mb | list | 存储每步获得的奖励 |
| done_mb | list | 存储每步是否结束的标志 |
| logprobs | list | 存储每步动作的对数概率 |

### 3.4 清空方法
```python
def clear_memory(self):
    del self.adj_mb[:]
    del self.fea_mb[:]
    del self.candidate_mb[:]
    del self.mask_mb[:]
    del self.a_mb[:]
    del self.r_mb[:]
    del self.done_mb[:]
    del self.logprobs[:]
```

---

## 四、PPO类详解

### 4.1 初始化方法

```python
def __init__(self,
             lr,                    # 学习率
             gamma,                 # 折扣因子
             k_epochs,              # 更新轮数
             eps_clip,              # PPO裁剪参数
             n_j,                   # 工件数
             n_m,                   # 机器数/阶段数
             num_layers,            # GNN层数
             neighbor_pooling_type, # 邻居池化类型
             input_dim,             # 输入维度
             hidden_dim,            # 隐藏层维度
             num_mlp_layers_feature_extract,  # 特征提取MLP层数
             num_mlp_layers_actor,            # Actor MLP层数
             hidden_dim_actor,                # Actor隐藏层维度
             num_mlp_layers_critic,           # Critic MLP层数
             hidden_dim_critic):              # Critic隐藏层维度
```

### 4.2 核心组件

#### 4.2.1 策略网络
```python
self.policy = ActorCritic(n_j=n_j,
                          n_m=n_m,
                          num_layers=num_layers,
                          learn_eps=False,
                          neighbor_pooling_type=neighbor_pooling_type,
                          input_dim=input_dim,
                          hidden_dim=hidden_dim,
                          num_mlp_layers_feature_extract=num_mlp_layers_feature_extract,
                          num_mlp_layers_actor=num_mlp_layers_actor,
                          hidden_dim_actor=hidden_dim_actor,
                          num_mlp_layers_critic=num_mlp_layers_critic,
                          hidden_dim_critic=hidden_dim_critic,
                          device=device)
```

**说明**: ActorCritic网络包含:
- GNN特征提取器: 提取调度问题的图结构特征
- Actor网络: 输出动作概率分布
- Critic网络: 评估状态价值

#### 4.2.2 旧策略网络
```python
self.policy_old = deepcopy(self.policy)
self.policy_old.load_state_dict(self.policy.state_dict())
```

**说明**: PPO算法需要维护两个策略网络:
- `policy`: 当前正在优化的策略
- `policy_old`: 用于采样的旧策略，保证训练稳定性

#### 4.2.3 优化器
```python
self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
self.scheduler = torch.optim.lr_scheduler.StepLR(
    self.optimizer,
    step_size=configs.decay_step_size,
    gamma=configs.decay_ratio
)
```

### 4.3 update方法详解

这是PPO算法的核心，实现策略更新。

#### 4.3.1 奖励计算与标准化
```python
rewards = []
discounted_reward = 0
for reward, is_terminal in zip(reversed(memories[i].r_mb), reversed(memories[i].done_mb)):
    if is_terminal:
        discounted_reward = 0
    discounted_reward = reward + (self.gamma * discounted_reward)
    rewards.insert(0, discounted_reward)

rewards = torch.tensor(rewards, dtype=torch.float).to(device)
rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
```

**说明**:
1. 从后向前计算折扣累积奖励
2. 遇到终止状态时重置累积奖励
3. 对奖励进行标准化处理

#### 4.3.2 PPO损失计算
```python
for _ in range(self.k_epochs):
    # 前向传播
    pis, vals = self.policy(x=fea_mb_t_all_env[i],
                            graph_pool=mb_g_pool,
                            adj=adj_mb_t_all_env[i],
                            candidate=candidate_mb_t_all_env[i],
                            mask=mask_mb_t_all_env[i],
                            padded_nei=None)
    
    # 计算对数概率和熵
    logprobs, ent_loss = eval_actions(pis.squeeze(), a_mb_t_all_env[i])
    
    # 计算重要性采样比率
    ratios = torch.exp(logprobs - old_logprobs_mb_t_all_env[i].detach())
    
    # 计算优势函数
    advantages = rewards_all_env[i] - vals.view(-1).detach()
    
    # PPO目标函数
    surr1 = ratios * advantages
    surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
    
    # 价值损失
    v_loss = self.V_loss_2(vals.squeeze(), rewards_all_env[i])
    
    # 策略损失
    p_loss = - torch.min(surr1, surr2).mean()
    
    # 熵损失
    ent_loss = - ent_loss.clone()
    
    # 总损失
    loss = vloss_coef * v_loss + ploss_coef * p_loss + entloss_coef * ent_loss
```

**PPO算法核心公式**:

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t[\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t)]$$

其中:
- $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ 是重要性采样比率
- $\hat{A}_t$ 是优势函数估计
- $\epsilon$ 是裁剪参数

---

## 五、main()函数详解

### 5.1 初始化阶段

```python
def main():
    # 创建多个并行环境
    envs = [SJSSP(n_j=configs.n_j, n_m=configs.n_m, n_p=configs.n_p) 
            for _ in range(configs.num_envs)]
    
    # 数据生成器
    from uniform_instance_gen import uni_instance_gen
    data_generator = uni_instance_gen
    
    # 可视化初始化
    viz = Visdom()
    
    # 加载验证数据
    dataLoaded = np.load('./DataGen/generatedData' + str(configs.n_j) + '_' + 
                         str(configs.n_m) + '_Seed' + str(configs.np_seed_validation) + '.npy')
    
    # 创建PPO实例
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip, ...)
```

### 5.2 训练循环

```python
for i_update in range(configs.max_updates):
    # 1. 重置所有环境
    for i, env in enumerate(envs):
        adj, fea, candidate, mask = env.reset(data_generator(...))
        adj_envs.append(adj)
        fea_envs.append(fea)
        candidate_envs.append(candidate)
        mask_envs.append(mask)
    
    # 2. 环境交互循环
    while True:
        # 使用旧策略选择动作
        with torch.no_grad():
            for i in range(configs.num_envs):
                pi, _ = ppo.policy_old(x=fea_tensor_envs[i], ...)
                action, a_idx = select_action(pi, candidate_envs[i], memories[i])
                action_envs.append(action)
        
        # 执行动作，获取新状态
        for i in range(configs.num_envs):
            adj, fea, reward, done, candidate, mask = envs[i].step(action_envs[i].item())
            memories[i].r_mb.append(reward)
            memories[i].done_mb.append(done)
        
        if envs[0].done():
            break
    
    # 3. 策略更新
    loss, v_loss = ppo.update(memories, configs.n_j*configs.n_m, configs.graph_pool_type)
    
    # 4. 清空经验缓冲区
    for memory in memories:
        memory.clear_memory()
    
    # 5. 定期验证
    if (i_update + 1) % 20 == 0:
        vali_result = - validate(vali_data, ppo.policy).mean()
        if vali_result < record:
            torch.save(ppo.policy.state_dict(), './MyNetwork/{}.pth'.format(...))
            record = vali_result
```

### 5.3 训练流程图

```
开始训练
    │
    ▼
┌─────────────────┐
│  初始化环境和网络  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   重置所有环境    │◄─────────────────┐
└────────┬────────┘                   │
         │                            │
         ▼                            │
┌─────────────────┐                   │
│  使用策略选择动作  │                   │
└────────┬────────┘                   │
         │                            │
         ▼                            │
┌─────────────────┐                   │
│   执行动作       │                   │
└────────┬────────┘                   │
         │                            │
         ▼                            │
    ┌────────┐                        │
    │ 完成？  │──否────────────────────┘
    └───┬────┘
        │是
        ▼
┌─────────────────┐
│  PPO策略更新     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  定期验证保存     │
└────────┬────────┘
         │
         ▼
    ┌────────┐
    │ 结束？  │──否──► 返回重置环境
    └───┬────┘
        │是
        ▼
    训练结束
```

---

## 六、usenet()函数详解

### 6.1 功能说明
使用训练好的网络参数文件解决调度问题。

### 6.2 核心代码

```python
def usenet():
    # 1. 创建网络并加载参数
    ppo = PPO(...)
    ppo.policy.load_state_dict(torch.load('./MyNetwork/{}.pth'.format(...), map_location=device))
    
    # 2. 生成测试数据
    data = uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high)
    
    # 3. 初始化环境
    env = SJSSP(n_j=n_j, n_m=n_m, n_p=n_p)
    adj, fea, candidate, mask = env.reset(data)
    
    # 4. 调度决策循环
    while True:
        # 使用策略选择动作
        pi, _ = ppo.policy(x=fea_torch, graph_pool=g_pool_step, adj=adj_torch, ...)
        action_tensor, a_idx = select_action(pi, candidate_torch, memory)
        
        # 执行动作
        adj, fea, reward, done, candidate, mask = env.step(action_np)
        
        if env.done():
            break
    
    # 5. 输出结果
    print('Cmax:', mchsEndTimes.max())
```

---

## 七、steelSP()函数详解

### 7.1 功能说明
专门用于炼钢调度问题的求解函数，实现了倒序调度策略。

### 7.2 倒序调度策略

```python
# 1. 反转加工时间
for item in during:
    templen = int(len(item) / 2)
    for j in range(templen):
        temp = item[j]
        item[j] = item[len(item) - 1 - j]
        item[len(item) - 1 - j] = temp

# 2. 反转并行机器个数
templen = int(len(n_p) / 2)
for j in range(templen):
    temp = n_p[j]
    n_p[j] = n_p[len(n_p) - 1 - j]
    n_p[len(n_p) - 1 - j] = temp

# 3. 设置连铸时间
for i in range(len(during)):
    temptime = 0
    for j in range(i, len(during) - 1):
        temptime += lianzhutime[j]
    during[i][0] = temptime
```

### 7.3 结果正序转换

```python
# 将倒序结果转换为正序
zeropoint = mchsEndTimes.max()
for i in range(n_m):
    for j in range(n_j):
        temptime1 = abs(mchsStartTimes[i][j] - zeropoint)
        temptime2 = abs(mchsEndTimes[i][j] - zeropoint)
        mchsEndTimes[i][j] = temptime1
        mchsStartTimes[i][j] = temptime2
```

---

## 八、关键参数说明

| 参数名 | 默认值 | 说明 |
|--------|--------|------|
| lr | 2e-5 | 学习率 |
| gamma | 1 | 折扣因子 |
| k_epochs | 1 | PPO更新轮数 |
| eps_clip | 0.2 | PPO裁剪参数 |
| num_envs | 8 | 并行环境数量 |
| max_updates | 3000 | 最大更新次数 |
| n_j | 24 | 工件数量 |
| n_m | 5 | 机器/阶段数量 |
| hidden_dim | 64 | 隐藏层维度 |

---

## 九、代码运行示例

### 9.1 训练模型
```bash
python PPO_jssp_multiInstances.py
```

### 9.2 使用模型求解
修改main函数末尾:
```python
if __name__ == '__main__':
    # main()        # 训练
    usenet()        # 使用训练好的模型
```

---

*文档生成日期: 2026年3月4日*
