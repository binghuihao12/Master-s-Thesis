# sss_Main.py 详细代码说明

## 一、文件概述

**文件路径**: `paper_main/sss_Main.py`

**功能**: 单浇次静态炼钢调度(Single Pour Static Steel Scheduling)的主程序，实现了炼钢连铸调度问题的求解。

**核心函数**:
- `uni_instance_gen()`: 生成调度实例
- `fakeData()`: 数据预处理(倒序转换)
- `realsol()`: 结果后处理(正序转换)
- `steelSP()`: 主调度函数

---

## 二、炼钢连铸调度问题介绍

### 2.1 问题背景

炼钢连铸调度是钢铁生产中的核心问题，涉及以下工艺流程:

```
铁水预处理 → 炼钢 → 精炼 → 连铸
   ↓          ↓       ↓       ↓
  鱼雷罐     转炉    精炼炉   连铸机
```

### 2.2 问题特点

1. **多阶段加工**: 每个炉次需要依次经过多个加工阶段
2. **并行机器**: 每个阶段有多台并行机器
3. **连铸约束**: 同一浇次的炉次必须在同一连铸机上连续浇铸
4. **顺序约束**: 炉次在各阶段有严格的加工顺序

### 2.3 与JSSP的区别

| 特性 | JSSP | SCCSP |
|------|------|-------|
| 工序顺序 | 随机 | 固定(阶段顺序) |
| 机器分配 | 随机 | 固定(阶段对应) |
| 特殊约束 | 无 | 连铸约束 |
| 目标 | 最小化最大完工时间 | 最小化最大完工时间 |

---

## 三、核心函数详解

### 3.1 uni_instance_gen函数

```python
def uni_instance_gen(n_j, n_m, low, high, Cct):
    times = np.random.randint(low=low, high=high, size=(n_j, n_m))
    times[:, -1] = Cct      # 修改连铸时间
    machines = np.expand_dims(np.arange(1, n_m+1), axis=0).repeat(repeats=n_j, axis=0)
    return times, machines
```

**参数说明**:
- `n_j`: 炉次数目
- `n_m`: 加工阶段数
- `low`, `high`: 加工时间范围
- `Cct`: 连铸时间列表

**返回值**:
- `times`: 加工时间矩阵，形状(n_j, n_m)
- `machines`: 机器序列矩阵，形状(n_j, n_m)

**示例输出**:
```python
# 假设n_j=3, n_m=4, Cct=[30, 25, 35]
times = [[45, 42, 43, 30],   # 炉次0的各阶段加工时间
         [41, 44, 40, 25],   # 炉次1的各阶段加工时间
         [43, 41, 42, 35]]   # 炉次2的各阶段加工时间

machines = [[1, 2, 3, 4],    # 炉次0的机器序列
            [1, 2, 3, 4],    # 炉次1的机器序列
            [1, 2, 3, 4]]    # 炉次2的机器序列
```

---

### 3.2 fakeData函数(核心)

#### 3.2.1 功能说明
将正序的炼钢调度问题转换为倒序的混合流水车间问题，这是本项目的核心创新点。

#### 3.2.2 倒序转换原理

**正序调度问题**:
```
阶段1(预处理) → 阶段2(炼钢) → 阶段3(精炼) → 阶段4(连铸)
```

**倒序转换后**:
```
阶段4(连铸) → 阶段3(精炼) → 阶段2(炼钢) → 阶段1(预处理)
```

**转换优势**:
1. 连铸约束变为"就绪时间约束"
2. 可以利用现有的JSSP求解方法
3. 简化问题建模

#### 3.2.3 代码详解

```python
def fakeData(situation):
    # 1. 设置连铸阶段的并行机数目为炉次数目
    situation.Mchslist[-1] = situation.Num_heat
    
    Protime = situation.Protime
    Mchslist = situation.Mchslist
    
    # 2. 反转加工时间矩阵的列顺序
    for item in Protime:
        templen = int(len(item) / 2)
        for j in range(templen):
            temp = item[j]
            item[j] = item[len(item) - 1 - j]
            item[len(item) - 1 - j] = temp
    
    # 3. 反转各阶段并行机器个数
    templen = int(len(Mchslist) / 2)
    for j in range(templen):
        temp = Mchslist[j]
        Mchslist[j] = Mchslist[len(Mchslist) - 1 - j]
        Mchslist[len(Mchslist) - 1 - j] = temp
    
    # 4. 设置连铸阶段的加工时间
    for pourIds in situation.Pouridseqs:
        temptime = []
        temp = 0
        for heatIds in pourIds:
            temp += situation.Protime[heatIds][0]
            temptime.append(temp)
        temptime.reverse()
        for index, heatIds in enumerate(pourIds):
            situation.Protime[heatIds][0] = temptime[index]
    
    return situation
```

#### 3.2.4 转换示例

**原始数据(正序)**:
```
阶段:     1    2    3    4(连铸)
炉次0:   45   42   43   30
炉次1:   41   44   40   25
炉次2:   43   41   42   35
```

**转换后(倒序)**:
```
阶段:     4(连铸)  3    2    1
炉次0:     90     43   42   45
炉次1:     60     40   44   41
炉次2:     35     42   41   43
```

**连铸时间计算说明**:
- 炉次0的连铸时间 = 30 + 25 + 35 = 90 (所有后续炉次的连铸时间和)
- 炉次1的连铸时间 = 25 + 35 = 60
- 炉次2的连铸时间 = 35

---

### 3.3 realsol函数

#### 3.3.1 功能说明
将倒序调度结果转换回正序，得到最终的调度方案。

#### 3.3.2 代码详解

```python
def realsol(mchsStartTimes, mchsEndTimes, opIDsOnMchs, fakesitu):
    # 1. 找到时间零点(最大完工时间)
    zeropoint = mchsEndTimes.max()
    
    # 2. 转换开始和结束时间
    for i in range(fakesitu.Num_process):
        for j in range(fakesitu.Num_heat):
            temptime1 = abs(mchsStartTimes[i][j] - zeropoint)
            temptime2 = abs(mchsEndTimes[i][j] - zeropoint)
            mchsEndTimes[i][j] = temptime1
            mchsStartTimes[i][j] = temptime2
    
    # 3. 修正连铸阶段的结束时间
    lanzhuaction = opIDsOnMchs[0]
    for index in range(fakesitu.Num_heat):
        item = lanzhuaction[index]
        for i in range(fakesitu.Num_heat):
            if item == i * fakesitu.Num_process:
                mchsEndTimes[0][index] = mchsStartTimes[0][index] + fakesitu.Cct[i]
    
    print('Cmax:', mchsEndTimes.max())
```

#### 3.3.3 时间转换原理

```
倒序时间轴:
0 ────────────────────────────────► 最大完工时间(zeropoint)
    [工序A]  [工序B]  [工序C]

正序时间轴:
0 ◄──────────────────────────────── 最大完工时间(zeropoint)
    [工序C]  [工序B]  [工序A]

转换公式:
正序开始时间 = |倒序开始时间 - zeropoint|
正序结束时间 = |倒序结束时间 - zeropoint|
```

---

### 3.4 steelSP函数(主函数)

#### 3.4.1 完整流程

```python
def steelSP():
    # ========== 第一阶段: 初始化 ==========
    # 1.1 创建PPO网络
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip, ...)
    
    # 1.2 加载训练好的模型参数
    ppo.policy.load_state_dict(torch.load(str, map_location=device))
    
    # 1.3 设置随机种子
    np.random.seed(SEED)
    
    # ========== 第二阶段: 数据准备 ==========
    # 2.1 生成连铸时间
    Cct = [30] * configs.n_j
    
    # 2.2 生成加工时间和机器序列
    Protime, Proseq = uni_instance_gen(n_j=configs.n_j, n_m=configs.n_m, 
                                        low=configs.low, high=configs.high, Cct=Cct)
    
    # 2.3 设置浇次信息(单浇次)
    Pouridseqs = [[i for i in range(configs.n_j)]]
    
    # 2.4 创建真实工况对象
    realsitu = Situation(configs.n_j, configs.n_m, configs.n_p, 
                         Protime, Proseq, Cct, Pouridseqs, Mchids_Cc, 
                         low=configs.low, high=configs.high)
    
    # ========== 第三阶段: 数据预处理 ==========
    # 3.1 深拷贝工况对象
    fakesitu = copy.deepcopy(realsitu)
    
    # 3.2 执行倒序转换
    fakesitu = fakeData(fakesitu)
    
    # ========== 第四阶段: 调度决策 ==========
    # 4.1 创建调度环境
    env = SJSSP(n_j=fakesitu.Num_heat, n_m=fakesitu.Num_process, n_p=fakesitu.Mchslist)
    
    # 4.2 初始化状态变量
    mchsStartTimes = -configs.high * np.ones_like(fakesitu.Protime.transpose(), dtype=np.int32)
    opIDsOnMchs = -fakesitu.Num_heat * np.ones_like(fakesitu.Protime.transpose(), dtype=np.int32)
    opIDsOn_para = -max(fakesitu.Mchslist) * np.ones_like(fakesitu.Protime.transpose(), dtype=np.int32)
    
    # 4.3 重置环境
    adj, fea, candidate, mask = env.reset([fakesitu.Protime, fakesitu.Proseq])
    
    # 4.4 调度决策循环
    while True:
        # 使用策略网络选择动作
        pi, _ = ppo.policy(x=fea_torch, graph_pool=g_pool_step, 
                           adj=adj_torch, candidate=candidate_torch.unsqueeze(0),
                           mask=mask_torch.unsqueeze(0))
        action_tensor, a_idx = select_action(pi, candidate_torch, memory)
        
        # 执行动作
        adj, fea, reward, done, candidate, mask = env.step(action_np)
        
        # 计算开始时间
        startTime_a, flag = permissibleLeftShift(a=action_np, durMat=fakesitu.Protime.astype(np.single),
                                                  mchMat=fakesitu.Proseq, mchsStartTimes=mchsStartTimes,
                                                  opIDsOnMchs=opIDsOnMchs, opIDsOn_para=opIDsOn_para, n_p=n_p_a)
        
        if env.done():
            break
    
    # ========== 第五阶段: 结果处理 ==========
    # 5.1 计算结束时间
    durAlongMchs = np.take(fakesitu.Protime, opIDsOnMchs)
    mchsEndTimes = mchsStartTimes + durAlongMchs
    
    # 5.2 绘制倒序甘特图
    plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, 
                        fakesitu.Num_heat, fakesitu.Num_process, fakesitu.Mchslist)
    
    # 5.3 转换为正序结果
    realsol(mchsStartTimes, mchsEndTimes, opIDsOnMchs, fakesitu)
    
    # 5.4 绘制正序甘特图
    plotgant.figdata4Steel(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para,
                           fakesitu.Num_heat, fakesitu.Num_process, fakesitu.Mchslist, fakesitu)
```

#### 3.4.2 流程图

```
┌─────────────────────────────────────────────────────────────┐
│                     steelSP() 主函数                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 第一阶段: 初始化                                             │
│  - 创建PPO网络                                               │
│  - 加载预训练模型                                            │
│  - 设置随机种子                                              │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 第二阶段: 数据准备                                           │
│  - 生成连铸时间Cct                                           │
│  - 生成加工时间Protime和机器序列Proseq                        │
│  - 设置浇次信息Pouridseqs                                    │
│  - 创建真实工况对象realsitu                                   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 第三阶段: 数据预处理(核心)                                    │
│  - 深拷贝工况对象                                            │
│  - 执行倒序转换fakeData()                                    │
│    • 反转加工时间矩阵                                        │
│    • 反转并行机器个数                                        │
│    • 设置连铸阶段加工时间                                    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 第四阶段: 调度决策                                           │
│  - 创建调度环境SJSSP                                         │
│  - 初始化状态变量                                            │
│  - 循环决策:                                                 │
│    • 策略网络选择动作                                        │
│    • 执行动作                                                │
│    • 许可左移计算开始时间                                    │
│    • 更新状态                                                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ 第五阶段: 结果处理                                           │
│  - 计算结束时间                                              │
│  - 绘制倒序甘特图                                            │
│  - 执行正序转换realsol()                                     │
│  - 绘制正序甘特图                                            │
│  - 输出最大完工时间Cmax                                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 四、Situation类说明

### 4.1 类定义

```python
class Situation:
    def __init__(self, Num_heat, Num_process, Mchslist, Protime, Proseq, 
                 Cct, Pouridseqs, Mchids_Cc, low=40, high=45):
        self.Num_heat = Num_heat          # 炉次数目
        self.Num_process = Num_process    # 加工阶段数目
        self.Mchslist = Mchslist          # 各阶段并行机个数列表
        self.Protime = Protime            # 加工时间矩阵
        self.Proseq = Proseq              # 加工顺序矩阵
        self.Cct = self.Protime[:, -1]    # 连铸时间
        self.Pouridseqs = Pouridseqs      # 浇次内炉次ID序列
        self.Mchids_Cc = Mchids_Cc        # 浇次对应的连铸机ID
        self.Num_pour = len(self.Pouridseqs)  # 浇次数目
        self.Pournumseqs = [len(Pouridseqs[k]) for k in range(self.Num_pour)]  # 各浇次炉次数
```

### 4.2 数据结构示意

```python
# 示例: 6个炉次，4个阶段，单浇次
situation = Situation(
    Num_heat=6,                    # 6个炉次
    Num_process=4,                 # 4个加工阶段
    Mchslist=[3, 2, 2, 1],        # 各阶段并行机数目
    Protime=[[45,42,43,30],...],  # 加工时间矩阵
    Proseq=[[1,2,3,4],...],       # 机器序列矩阵
    Cct=[30,25,35,28,32,30],      # 连铸时间
    Pouridseqs=[[0,1,2,3,4,5]],   # 单浇次包含所有炉次
    Mchids_Cc=[0]                  # 浇次0对应连铸机0
)
```

---

## 五、关键算法原理

### 5.1 倒序调度策略

**核心思想**: 将连铸约束转化为就绪时间约束

**正序问题**:
- 连铸阶段: 炉次必须按浇次顺序连续加工
- 约束: 同一浇次的炉次必须在同一连铸机上

**倒序转换后**:
- 第一阶段(原连铸): 炉次的加工时间设为累计时间
- 约束: 自动转化为就绪时间约束

### 5.2 许可左移(Permissible Left Shift)

**目的**: 在时间间隙中插入工序，减少机器空闲时间

**算法步骤**:
1. 计算工件就绪时间(前序工序完成时间)
2. 计算机器就绪时间(当前工序完成时间)
3. 寻找可插入的时间间隙
4. 选择最早可插入位置

### 5.3 图神经网络特征提取

**节点特征**:
- 结束时间下界(LBs)
- 完成标志(finished_mark)

**图结构**:
- 节点: 工序
- 边: 工序间的约束关系

---

## 六、输出结果说明

### 6.1 控制台输出

```
Mchslist [1, 2, 2, 6]
Protime: [[90 43 42 45], [60 40 44 41], [35 42 41 43], ...]
-----------------
炉次数: 6  加工阶段: 4  并行机数目: [3, 2, 2, 1]  加工时间范围: 40-45
浇次情况: [[0, 1, 2, 3, 4, 5]]
mchsStartTimes
 [[179 189 199 209 219 229]
  [152  99 190 168 207  89]
  [142  70 160 167 190   0]
  [  0  89 152 168 189 199]]
mchsEndTimes
 [[209 214 229 239 254 259]
  [168 189 199 209 219 152]
  [152  99 190 168 207  89]
  [ 89 152 168 189 209 219]]
Cmax: 259
```

### 6.2 甘特图输出

程序会生成两个甘特图:
1. **倒序甘特图**: 显示倒序调度过程
2. **正序甘特图**: 显示最终调度方案

---

## 七、运行示例

### 7.1 运行命令

```bash
cd paper_main
python sss_Main.py
```

### 7.2 修改参数

在`steelSP()`函数中可以修改以下参数:

```python
# 修改炉次数和阶段数
configs.n_j = 10  # 炉次数
configs.n_m = 5   # 阶段数

# 修改加工时间范围
configs.low = 40
configs.high = 45

# 修改连铸时间
Cct = [30] * configs.n_j  # 所有炉次连铸时间相同

# 修改模型文件路径
str = "../MyNetwork/10_5_40_45.pth"
```

---

## 八、常见问题与解决方案

### 8.1 模型文件不存在

**错误**: `FileNotFoundError: ...MyNetwork/10_5_40_45.pth`

**解决**: 先运行`PPO_jssp_multiInstances.py`训练模型，或使用已有的模型文件。

### 8.2 GPU内存不足

**错误**: `RuntimeError: CUDA out of memory`

**解决**: 在`Params.py`中设置`device='cpu'`。

### 8.3 甘特图无法显示

**解决**: 安装plotly和kaleido:
```bash
pip install plotly kaleido
```

---

*文档生成日期: 2026年3月4日*
