# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/4/17 21:16     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : ssd_main_old.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :  动态调度--先整混合流水车间
import copy
from datetime import datetime
from visdom import Visdom

import plotgant
from PPO_jssp_multiInstances import PPO, Memory
from mb_agg import *
from agent_utils import eval_actions
from agent_utils import select_action
from models.actor_critic import ActorCritic
from copy import deepcopy
import torch
import time
import torch.nn as nn
import numpy as np
from Params import configs
from uniform_instance_gen import uni_instance_gen
from validation import validate,validate_my
from permissibleLS  import permissibleLeftShift
import matplotlib.pyplot as plt

device = torch.device(configs.device)

class Solution:
    def __init__(self,n_j,n_m,n_p,Ptij,opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para):
        self.n_j = n_j
        self.n_m = n_m
        self.n_p = n_p
        self.Ptij = Ptij
        self.opIDsOnMchs = opIDsOnMchs
        self.mchsStartTimes = mchsStartTimes
        self.mchsEndTimes = mchsEndTimes
        self.opIDsOn_para = opIDsOn_para

def usenet(n_j,n_m,n_p,data,flag_nochange,oldsolution):
    # 使用训练好的网络参数文件解决问题
    from JSSP_Env import SJSSP
    from uniform_instance_gen import uni_instance_gen
    import time

    # 创建网络用来使用
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
              n_j=configs.n_j,
              n_m=configs.n_m,
              num_layers=configs.num_layers,
              neighbor_pooling_type=configs.neighbor_pooling_type,
              input_dim=configs.input_dim,
              hidden_dim=configs.hidden_dim,
              num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
              num_mlp_layers_actor=configs.num_mlp_layers_actor,
              hidden_dim_actor=configs.hidden_dim_actor,
              num_mlp_layers_critic=configs.num_mlp_layers_critic,
              hidden_dim_critic=configs.hidden_dim_critic)
    # 直接加载

    # n_j = 6
    # n_m = 3
    # n_p = [4, 4, 4]

    low = 1
    high = 99

    # ppo.policy.load_state_dict(torch.load(
    #     './MyNetwork/{}.pth'.format(str(configs.n_j) + '_' + str(configs.n_m) + '_' + str(configs.low) + '_' + str(configs.high)),
    #     map_location=device))
    ppo.policy.load_state_dict(torch.load(
        './MyNetwork/{}.pth'.format(
            str(n_j) + '_' + str(n_m) + '_' + str(low) + '_' + str(high)),
        map_location=device))

    SEED = 10
    np.random.seed(SEED)
    env = SJSSP(n_j=n_j, n_m=n_m, n_p=n_p)  # (**)

    '''arr = np.ones(3)
    idces = np.where(arr == -1)
    print(len(idces[0]))'''

    # rollout env random action
    t1 = time.time()
    # data = uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high)       #此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    # print('Dur')
    # print(data[0])
    # print('Mach')
    # print(data[-1])

    # mchsStartTimes = -configs.high * np.ones_like(data[0].transpose(), dtype=np.int32)
    # opIDsOnMchs = -n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
    # opIDsOn_para = -max(n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)  # 记录操作的并行线id(**)

    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, n_j * n_m, n_j * n_m]),
                             n_nodes=n_j *n_m,
                             device=device)

    adj, fea, candidate, mask = env.reset(data)
    rewards = []
    flags = []
    memory = Memory()
    # ts = []

    # 原方案初始化
    flag_oldinit = True
    while True:
        if flag_oldinit:
            # 此处把t时刻前的环境状态固定下来
            adj, fea, candidate, mask = env.prereset(flag_nochange,oldsolution)
            flag_oldinit = False
        fea_torch = torch.from_numpy(np.copy(fea)).to(device)
        adj_torch = torch.from_numpy(np.copy(adj)).to(device).to_sparse()
        candidate_torch = torch.from_numpy(np.copy(candidate)).to(device)
        mask_torch = torch.from_numpy(np.copy(mask)).to(device)
        pi, _ = ppo.policy(x=fea_torch ,
                           graph_pool=g_pool_step,
                           padded_nei=None,
                           adj=adj_torch ,
                           candidate=candidate_torch.unsqueeze(0) ,
                           mask=mask_torch.unsqueeze(0))
        action_tensor, a_idx = select_action(pi, candidate_torch, memory)
        print("action:",action_tensor)
        action_cpu = action_tensor.cpu()

        action_np = action_cpu.numpy()

        mch_a = np.take(data[-1], action_np) - 1
        n_p_a = n_p[mch_a]

        adj, fea, reward, done, candidate, mask = env.step(action_np)
        rewards.append(reward)

        if env.done():
            print('opIDsOnMchs\n',env.opIDsOnMchs)
            # print('LBs\n', env.LBs)
            break
    t2 = time.time()
    print(t2 - t1)

    durAlongMchs = np.take(data[0], env.opIDsOnMchs)
    mchsEndTimes = env.mchsStartTimes + durAlongMchs

    print('mchsStartTimes\n', env.mchsStartTimes)
    print('mchsEndTimes\n', mchsEndTimes)
    print('opIDsOn_para\n', env.opIDsOn_para)
    print('Cmax:', mchsEndTimes.max())

    # 画甘特图--先注释
    # opMcs = [0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0,1,2]
    plotgant.figdata4SP(env.opIDsOnMchs,env.mchsStartTimes,mchsEndTimes,env.opIDsOn_para, n_j, n_m, n_p)
    return env.opIDsOnMchs,env.mchsStartTimes,mchsEndTimes,env.opIDsOn_para

# 目前先假设只有一台连铸机
def steelSP(n_j,n_m,n_p,data,lianzhutime):
    # 使用训练好的网络参数文件解决问题
    from JSSP_Env import SJSSP
    import time

    # 创建网络用来使用
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
              n_j=configs.n_j,
              n_m=configs.n_m,
              num_layers=configs.num_layers,
              neighbor_pooling_type=configs.neighbor_pooling_type,
              input_dim=configs.input_dim,
              hidden_dim=configs.hidden_dim,
              num_mlp_layers_feature_extract=configs.num_mlp_layers_feature_extract,
              num_mlp_layers_actor=configs.num_mlp_layers_actor,
              hidden_dim_actor=configs.hidden_dim_actor,
              num_mlp_layers_critic=configs.num_mlp_layers_critic,
              hidden_dim_critic=configs.hidden_dim_critic)
    # 直接加载

    ppo.policy.load_state_dict(torch.load(
        './MyNetwork/{}.pth'.format(str(n_j) + '_' + str(n_m) + '_' + str(configs.low) + '_' + str(configs.high)),
        map_location=device))
    t1 = time.time()

    # # n_j = 6
    # # n_m = 5         #除连铸外为3道工序,倒序给各工序的工件号
    # # # n_p = [3,2,4,3,2,n_j]
    # # n_p = [4]*(n_j-1)+[n_j]
    #
    # print("n_p",n_p)
    #
    # # low = 40
    # # high = 50
    # SEED = 10
    # np.random.seed(SEED)
    #
    # '''arr = np.ones(3)
    # idces = np.where(arr == -1)
    # print(len(idces[0]))'''
    #
    # data = uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high)  # 此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    # print('Dur')
    # print(data[0])
    # print('Mach')
    # print(data[-1])

    ### 修改during时间，使其形成倒序，并把连铸时间手动加上

    # 连铸时间--顺序对应于每个工件
    # lianzhutime = [10,10,10,10,10,10]
    # lianzhutime = [5, 30, 5, 20, 5, 30]
    # lianzhutime = [30]*n_j

    n_p[-1] = n_j
    # 修改data[0]为原来的倒序
    during = data[0]

    # 反转正序的加工时间为正序
    for item in during:
        templen = int(len(item) / 2)
        for j in range(templen):
            temp = item[j]
            item[j] = item[len(item) - 1 - j]
            item[len(item) - 1 - j] = temp

    # 反转各个阶段并行机器的个数
    templen = int(len(n_p)/ 2)
    for j in range(templen):
        temp = n_p[j]
        n_p[j] = n_p[len(n_p)- 1 - j]
        n_p[len(n_p)- 1 - j] = temp
    print("n_p",n_p)

    # 把反转后的第一列加工时间，也就是正序最后一阶段，连铸阶段的加工时间改为连铸时间
    for i in range(len(during)):
        temptime = 0
        for j in range(i,len(during)-1):  # 第一个虚拟阶段的时间为连铸时间排序在她之后的和，比如第一个连铸工件在虚拟阶段的加工时间为所有工件连铸时间的和
            temptime += lianzhutime[j]
            # print(j, temptime)
        during[i][0] = temptime  # 设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
        # during[len(during)-1-i][0] = 10*i      #设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
                                #不同时间代表该工序后的开始顺序，也就是连铸顺序
    # print(data)

    # 以下开始用转换顺序后的混合流水车间进行调度决策
    env = SJSSP(n_j=n_j, n_m=n_m, n_p=n_p)  # (**)

    mchsStartTimes = -configs.high * np.ones_like(data[0].transpose(), dtype=np.int32)
    opIDsOnMchs = -n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
    opIDsOn_para = -max(n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)  # 记录操作的并行线id(**)
    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, n_j * n_m, n_j * n_m]),
                             n_nodes=n_j * n_m,
                             device=device)

    adj, fea, candidate, mask = env.reset(data)
    rewards = []
    flags = []
    memory = Memory()
    while True:
        fea_torch = torch.from_numpy(np.copy(fea)).to(device)
        adj_torch = torch.from_numpy(np.copy(adj)).to(device).to_sparse()
        candidate_torch = torch.from_numpy(np.copy(candidate)).to(device)
        mask_torch = torch.from_numpy(np.copy(mask)).to(device)
        # 此处是ppo中copy过来的动作选择
        # policy_old做环境交互，生成数据
        # pi可能为动作的概率值，_是评论家计算advantage所用的b值
        pi, _ = ppo.policy(x = fea_torch,
                           graph_pool=g_pool_step,
                           padded_nei=None,
                           adj=adj_torch,
                           candidate=candidate_torch.unsqueeze(0),
                           mask=mask_torch.unsqueeze(0))
        action_tensor, a_idx = select_action(pi, candidate_torch, memory)
        # print("action:", action_tensor)
        # 将CUDA张量移动到CPU上
        action_cpu = action_tensor.cpu()

        # 将CPU张量转换成numpy格式
        action_np = action_cpu.numpy()

        # 此处的a是随机选择
        # action = np.random.choice(omega[np.where(mask == 0)])
        # print(action)

        # d=np.take(data[-1], action)
        mch_a = np.take(data[-1], action_np) - 1
        # 找到本动作所处阶段的流水线数目
        n_p_a = n_p[mch_a]
        # print(mch_a)
        # print('action:', action_np)
        # t3 = time.time()
        # self.adj, fea, reward, self.done(), self.omega, self.mask
        adj, fea, reward, done, candidate, mask = env.step(action_np)
        # t4 = time.time()
        # ts.append(t4 - t3)
        # jobRdyTime_a, mchRdyTime_a = calJobAndMchRdyTimeOfa(a=action, mchMat=data[-1], durMat=data[0], mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs)
        # print('mchRdyTime_a:', mchRdyTime_a)
        startTime_a, flag = permissibleLeftShift(a=action_np, durMat=data[0].astype(np.single), mchMat=data[-1],
                                                 mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,
                                                 opIDsOn_para=opIDsOn_para, n_p=n_p_a)
        flags.append(flag)
        # print('startTime_a:', startTime_a)
        # print('mchsStartTimes\n', mchsStartTimes)
        # print('NOOOOOOOOOOOOO' if not np.array_equal(env.mchsStartTimes, mchsStartTimes) else '\n')
        # 我的注释掉了
        # print('opIDsOnMchs\n', opIDsOnMchs)
        # print('LBs\n', env.LBs)

        rewards.append(reward)
        # print('ET after action:\n', env.LBs)
        # print()

        if env.done():
            # print('opIDsOnMchs\n', opIDsOnMchs)
            # print('LBs\n', env.LBs)
            break
    t2 = time.time()
    print("time_RL:",t2 - t1)

    durAlongMchs = np.take(data[0], opIDsOnMchs)
    mchsEndTimes = mchsStartTimes + durAlongMchs

    # 以下是决策结果整理
    # print('mchsStartTimes\n', mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', env.opIDsOn_para)
    # print('opIDsOnMchs\n',env.opIDsOnMchs)

    # 以下是倒序决策的流水车间的甘特图结果
    # plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, n_j, n_m, n_p)

    # 开始修正时间块为正序
    zeropoint = mchsEndTimes.max()
    # print("z：",zeropoint)
    for i in range(n_m):    #遍历行
        for j in range(n_j):    #遍历列
            temptime1 = abs(mchsStartTimes[i][j]-zeropoint)
            temptime2 = abs(mchsEndTimes[i][j] - zeropoint)
            mchsEndTimes[i][j] = temptime1
            mchsStartTimes[i][j] = temptime2

    # 把连铸阶段的终止时间设置为开始时间+该工件的连铸加工时间
    lanzhuaction = opIDsOnMchs[0]
    # print("lanzhuaction:",lanzhuaction)     #把连铸阶段的action提取出来
    for index in range(n_j):
        item = lanzhuaction[index]          #遍历连铸阶段的动作
        for i in range(n_j):                #找到该动作对应的工件，并对对应的结束时间进行修改
            if item == i*n_m:
                mchsEndTimes[0][index] = mchsStartTimes[0][index] + lianzhutime[i]

    # 修改工序id
    for i in range(n_m):  # 遍历行,阶段
        for j in range(n_j):  # 遍历列
            temp = opIDsOnMchs[i][j]
            rowindex= temp//n_m      #工件号
            colindex = n_m-1-temp%n_m      #真实阶段号
            real_opid = rowindex*n_m + colindex
            opIDsOnMchs[i][j] = real_opid
            if colindex == n_m-1:     #如果是连铸机阶段，则修改对应的连铸并行机器为0
                opIDsOn_para[i][j] = 0
    # 得到正序决策的最大完工时间
    print('原订单Cmax:', mchsEndTimes.max())

    plotgant.figdata4Steel(opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para,n_j,n_m,n_p)
    return opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para

# 单浇次动态调度
def dpsteel():
    # 原订单的情况
    n_j = 10  # 工件数目
    n_m = 5  # 所有加工阶段数目
    n_p = [4] * (n_m-1) + [2]  # 并行机器的个数，在炼钢调度时会自动把连铸机设置成虚拟数n_j个
    n_p_1st = copy.deepcopy(n_p)


    np.random.seed(10)
    data = uni_instance_gen(n_j=n_j, n_m=n_m, low=40, high=50)  # 此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    lianzhutime = [10] * n_j

    # 复制旧订单情况
    old_data = copy.deepcopy(data)
    old_data[0][:, -1] = lianzhutime
    print("old:", old_data)

    # 返回的是机器号，开始时间、结束时间、并行机器号
    opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = steelSP(n_j, n_m, n_p, data, lianzhutime)

    oldsolution = Solution(n_j,n_m,n_p,data[0],opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para)
    oldsolution_1st = copy.deepcopy(oldsolution)        #炼钢调度初始情况

    # 假设干扰时间为150
    T =120
    # 新订单情况
    new_n = 2
    new_data = uni_instance_gen(n_j=new_n, n_m=n_m, low=40, high=50)
    new_lianzhutime = [10] * new_n


    # 拼接连铸时间
    all_lianzhutime = np.concatenate((lianzhutime, new_lianzhutime), axis=0)

    # 新旧订单拼接成新的交给那个时间和机器
    all_data0 = np.concatenate((old_data[0], new_data[0]), axis=0)
    all_data1 = np.concatenate((old_data[1], new_data[1]), axis=0)
    # 把加工时间最后一个阶段改为连铸时间
    all_data0[:, -1] = all_lianzhutime
    all_data = (all_data0, all_data1)
    configs.n_j = n_j + new_n       #此处是修改网络从10*5到12*5

    # 根据干扰出现时间修改加工时间
    Pt_tmp = all_data[0]
    # 不需修改标识位：为1时当前工序不需修改
    flag_nochange = np.zeros_like(Pt_tmp)        #flag_nochange大小为工件数*阶段数
    for i in range(n_j):        #遍历工件
        for j in range(n_m):       #遍历工序
            if mchsStartTimes[j][i]<=T:     #实际调度方案里找开始时间大于T的
                action_id = opIDsOnMchs[j][i]       #开始时间对应的工序id
                temp_n_i = action_id//n_m           #计算工序对应的工件号
                temp_m_j = action_id%n_m            #计算工序对应的阶段号
                # print("temp:",action_id,temp_n_i,temp_m_j)
                flag_nochange[temp_n_i][temp_m_j] = 1                #设置修改标识
                Pt_tmp[temp_n_i][temp_m_j] = 0  # 设置对应工序的加工时间为0

                if mchsEndTimes[j][i]>T:
                    # 如果开始时间小于t，结束时间大于t，则在t时刻正在加工
                    # 令完工时间多于t的部分放到加工时间里
                    Pt_tmp[temp_n_i][temp_m_j] = mchsEndTimes[j][i] - T
                    # 标识位为2代表当前加工时间为：mchsEndTimes[j][i] - T
                    flag_nochange[temp_n_i][temp_m_j] = 2
    print("n_p_1st:",n_p_1st)
    opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = usenet(n_j + new_n, n_m, n_p_1st, all_data,flag_nochange,oldsolution)

    # print('mchsStartTimes\n', mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', opIDsOn_para)
    # print('opIDsOnMchs:\n', opIDsOnMchs)
    # print("此时再次调度完成，但没+120")
    # plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, n_j + new_n, n_m, n_p)

    for j in range(n_j + new_n):
        for i in range(n_m):
            mchsStartTimes[i][j] = mchsStartTimes[i][j] + T
            mchsEndTimes[i][j] = mchsEndTimes[i][j] + T

    # 修改时间
    for i in range(n_j):
        for j in range(n_m):
            if flag_nochange[i][j] != 0:  # 如果该动作标识位-修改，则把开始结束和并行机器时间改为原来的
                a_id = i * n_m + j
                rowindex, colindex = np.where(opIDsOnMchs == a_id)  # 找到动作在新方案中对应的索引
                rowindex, colindex = rowindex[0], colindex[0]

                old_rowindex, old_colindex = np.where(oldsolution_1st.opIDsOnMchs == a_id)  # 找到动作在新方案中对应的索引
                old_rowindex, old_colindex = old_rowindex[0], old_colindex[0]

                mchsStartTimes[rowindex][colindex] = oldsolution_1st.mchsStartTimes[old_rowindex][old_colindex]  # 修改新方案中加flag的
                mchsEndTimes[rowindex][colindex] = oldsolution_1st.mchsEndTimes[old_rowindex][old_colindex]
                opIDsOn_para[rowindex][colindex] = oldsolution_1st.opIDsOn_para[old_rowindex][old_colindex]

    # print("此时修正了时间")

    plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, n_j + new_n, n_m, n_p_1st)
    # print('mchsStartTimes\n', mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', opIDsOn_para)
    # print('opIDsOnMchs:', opIDsOnMchs)
    # mchsStartTimes[0][0]  = 0
    print('mchsStartTimes\n', mchsStartTimes)

# 存档初始错误动态调度
def wrongdpsteel():
    # 原订单的情况
    n_j = 10  # 工件数目
    n_m = 5  # 所有加工阶段数目
    n_p = [4] * n_m  # 并行机器的个数，在炼钢调度时会自动把连铸机设置成虚拟数n_j个

    np.random.seed(10)
    data = uni_instance_gen(n_j=n_j, n_m=n_m, low=40, high=50)  # 此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    lianzhutime = [10] * n_j

    # 复制旧订单情况
    old_data = copy.deepcopy(data)
    old_data[0][:, -1] = lianzhutime
    print("old:", old_data)

    # print('Dur')
    # print(data[0])
    # print('Mach')
    # print(data[-1])

    # 返回的是机器号，开始时间、结束时间、并行机器号

    opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = steelSP(n_j, n_m, n_p, data, lianzhutime)

    # 假设干扰时间为150
    T = 120
    # 新订单情况
    new_n = 5
    new_data = uni_instance_gen(n_j=new_n, n_m=n_m, low=40, high=50)
    new_lianzhutime = [10] * new_n
    n_p[-1] = 2

    # print("data:",data)
    # print("new_data:",new_data)
    # print("lianzhutime:", lianzhutime)
    # print("new_lianzhutime:", new_lianzhutime)

    # 拼接连铸时间
    all_lianzhutime = np.concatenate((lianzhutime, new_lianzhutime), axis=0)

    # 新旧订单拼接成新的交给那个时间和机器
    all_data0 = np.concatenate((old_data[0], new_data[0]), axis=0)
    all_data1 = np.concatenate((old_data[1], new_data[1]), axis=0)
    # 把加工时间最后一个阶段改为连铸时间
    all_data0[:, -1] = all_lianzhutime
    all_data = (all_data0, all_data1)

    # 根据干扰出现时间修改加工时间
    Pt_tmp = all_data[0]
    # print("pt:",Pt_tmp,Pt_tmp.shape)
    # 如果开始时间小于等于t，则把对应的加工时间改为0，并把对应的修改标识位改为1
    flag_nochange = np.zeros_like(Pt_tmp)

    old_start = np.zeros_like(flag_nochange)
    old_end = np.zeros_like(flag_nochange)
    old_opids = np.zeros_like(flag_nochange)
    old_para = np.zeros_like(flag_nochange)
    for i in range(n_j):  # 遍历工件
        for j in range(n_m):  # 遍历工序
            if mchsStartTimes[j][i] <= T:  # 实际调度方案里找开始时间大于T的
                action_id = opIDsOnMchs[j][i]  # 开始时间对应的工序id
                temp_n_i = action_id // n_m  # 计算工序对应的工件号
                temp_m_j = action_id % n_m  # 计算工序对应的阶段号
                # print("temp:",action_id,temp_n_i,temp_m_j)
                Pt_tmp[temp_n_i][temp_m_j] = 0  # 设置对应工序的加工时间为0
                flag_nochange[temp_n_i][temp_m_j] = 1  # 设置修改标识

                # 记录不用改变的方案
                old_start[temp_n_i][temp_m_j] = mchsStartTimes[j][i]
                old_end[temp_n_i][temp_m_j] = mchsEndTimes[j][i]
                old_opids[temp_n_i][temp_m_j] = opIDsOnMchs[j][i]
                old_para[temp_n_i][temp_m_j] = opIDsOn_para[j][i]
                if mchsEndTimes[j][i] > T:
                    # 如果开始时间小于t，结束时间大于t，则在t时刻正在加工
                    # 令完工时间多于t的部分放到加工时间里
                    Pt_tmp[temp_n_i][temp_m_j] = mchsEndTimes[j][i] - T
                    # 标识位为2代表当前加工时间为：mchsEndTimes[j][i] - T
                    flag_nochange[temp_n_i][temp_m_j] = 2
                    # 此时的开始时间和完工时间在之前记录过，不需要再记录
    print("flag_nochange:", flag_nochange)
    # 此时有新订单的加工时间
    print("Pt_tmp:", Pt_tmp)

    print('old_start\n', old_start)
    print('old_end\n', old_end)
    print('old_opids\n', old_opids)
    print('old_para:', old_para)

    configs.n_j = n_j + new_n

    opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = usenet(n_j + new_n, n_m, n_p, all_data)

    print('mchsStartTimes\n', mchsStartTimes)
    print('mchsEndTimes\n', mchsEndTimes)
    print('opIDsOn_para\n', opIDsOn_para)
    print('opIDsOnMchs:\n', opIDsOnMchs)
    plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, n_j, n_m, n_p)

    for j in range(n_j + new_n):
        for i in range(n_m):
            mchsStartTimes[i][j] = mchsStartTimes[i][j] + T
            mchsEndTimes[i][j] = mchsEndTimes[i][j] + T

    print('mchsStartTimes\n', mchsStartTimes)
    print('mchsEndTimes\n', mchsEndTimes)
    print('opIDsOn_para\n', opIDsOn_para)
    print('opIDsOnMchs:', opIDsOnMchs)
    # 修改时间
    for i in range(n_j):
        for j in range(n_m):
            if flag_nochange[i][j] == 1:  # 如果该动作标识位-修改，则把开始结束和并行机器时间改为原来的
                a_id = i * n_m + j
                rowindex, colindex = np.where(opIDsOnMchs == a_id)  # 找到动作在新方案中对应的索引
                rowindex, colindex = rowindex[0], colindex[0]

                mchsStartTimes[rowindex][colindex] = old_start[i][j]  # 修改新方案
                mchsEndTimes[rowindex][colindex] = old_end[i][j]
                opIDsOn_para[rowindex][colindex] = old_para[i][j]
                # print("index:", rowindex, colindex,old_start[i][j] , mchsStartTimes[rowindex][colindex])

    plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, n_j + new_n, n_m, n_p)
    print('mchsStartTimes\n', mchsStartTimes)
    print('mchsEndTimes\n', mchsEndTimes)
    print('opIDsOn_para\n', opIDsOn_para)
    print('opIDsOnMchs:', opIDsOnMchs)
    # mchsStartTimes[0][0]  = 0
    # print('mchsStartTimes\n', mchsStartTimes)

if __name__ == '__main__':
    dpsteel()

