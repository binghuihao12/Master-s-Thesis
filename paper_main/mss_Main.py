# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/5/1 12:19     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : sss_Main.py          #文件名
# @Software : PyCharm #使用的软件
# @objective : 多浇次静态炼钢调度
import copy

import numpy as np
import torch
from PPO_jssp_multiInstances import PPO, Memory
from Params import configs
from agent_utils import select_action
from mb_agg import g_pool_cal
from paper_main import plotgant
from paper_main.Situation import Situation
from permissibleLS import permissibleLeftShift
from JSSP_Env import SJSSP
import time

device = torch.device(configs.device)

def uni_instance_gen(n_j, n_m, low, high, Cct):
    times = np.random.randint(low=low, high=high, size=(n_j, n_m))
    times[:, -1] = Cct      #修改连铸时间
    machines = np.expand_dims(np.arange(1, n_m+1), axis=0).repeat(repeats=n_j, axis=0)
    # machines = np.arange(1, n_m + 1).repeat(repeats=n_j, axis=0)
    #猜测：time为工件工序需要的随机时间/实现的时间点，由于时间范围设定在1-99，会有重复，应该不是时间点，就是耗费的时间
    # machines为工序需要的机器，此处打乱了，但对于一行（也就是一个工件），不重复，应该是该工件的工序对应的机器
    #如果想从作业车间调度改成炼钢调度，需要机器序列不打乱
    return times, machines

# 反转数据
# 输入当前工况，返回虚拟工况
def fakeData(situation):
    # 设置最后一阶段的连铸机个数设置为炉次数目
    situation.Mchslist[-1] = situation.Num_heat

    Protime = situation.Protime
    Mchslist = situation.Mchslist

    # 反转正序的加工时间为正序
    for item in Protime:
        templen = int(len(item) / 2)
        for j in range(templen):
            temp = item[j]
            item[j] = item[len(item) - 1 - j]
            item[len(item) - 1 - j] = temp

    # 反转各个阶段并行机器的个数
    templen = int(len(Mchslist) / 2)
    for j in range(templen):
        temp = Mchslist[j]
        Mchslist[j] = Mchslist[len(Mchslist) - 1 - j]
        Mchslist[len(Mchslist) - 1 - j] = temp
    print("Mchslist", Mchslist)


    # 遍历浇次，对某个浇次的数据设置连铸加工时间累计
    for pourIds in situation.Pouridseqs:      #对于每个浇次
        temptime = []
        temp = 0
        for heatIds in pourIds:   #对于某浇次的炉次
            temp += situation.Protime[heatIds][0]       #连铸时间累计
            temptime.append(temp)
        temptime.reverse()
        for index,heatIds in enumerate(pourIds):
            situation.Protime[heatIds][0] = temptime[index]

    for Mchid_index, Mchid_Cc in enumerate(situation.Mchids_Cc):        #对于浇次对应的连铸机---等同于遍历连铸机
        if Mchid_index == situation.Mchids_Cc.index(Mchid_Cc):       #如果当前连铸机id的index==该id第一次出现在Mchidslist里的index，则对该连铸机上的浇次做时间处理
            indices = [index for index, item in enumerate(situation.Mchids_Cc) if item == Mchid_Cc]     #对于某个连铸机，在其上浇铸的浇次index集合
            list_accMchcc_PourList = []
            endT_accPourList = []
            Num_accMch_Pour = len(indices)
            startT_Cc = [0] * len(indices)
            for item in indices:
                list_accMchcc_PourList = situation.Pouridseqs[item]        #某连铸机上对应的多个浇次的炉次集合
                rowi = list_accMchcc_PourList[0]
                endT_accPourList.append(situation.Protime[rowi][0])       #各个浇次连铸结束时间

            pour_interval = 1                                       #同一连铸机上浇次间隔
            # 利用各浇次的结束时间设定下一浇次的开始时间
            del endT_accPourList[0]
            # 在未加最后一个浇次开始时间时加上浇次间隔
            endT_accPourList = [item+pour_interval for item in endT_accPourList]
            endT_accPourList.append(0)
            endT_accPourList.reverse()
            endT_accPourList = [sum(endT_accPourList[:i+1]) for i in range(len(endT_accPourList))]
            endT_accPourList.reverse()

            # 赋给本连铸机上各浇次的开始时间
            startT_Cc = endT_accPourList

            for i in range(len(indices)):           #对于在某台连铸机上进行连铸的不同浇次，加一个起始时间，越早开始的浇次，起始时间越长
                for j in situation.Pouridseqs[indices[i]]:
                    situation.Protime[j][0] += startT_Cc[i]      # 取出浇次对应的炉次开始时间，把每炉次的连铸加工时间+startT
                situation.startTs_Cc[indices[i]] = startT_Cc[i]
    # # 把反转后的第一列加工时间，也就是正序最后一阶段，连铸阶段的加工时间改为连铸时间
    # for i in range(len(Protime)):
    #     temptime = 0
    #     for j in range(i, len(Protime) - 1):  # 第一个虚拟阶段的时间为连铸时间排序在她之后的和，比如第一个连铸工件在虚拟阶段的加工时间为所有工件连铸时间的和
    #         temptime += situation.Cct[j]
    #         # print(j, temptime)
    #     Protime[i][0] = temptime  # 设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
    #     # during[len(during)-1-i][0] = 10*i      #设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
    #     # 不同时间代表该工序后的开始顺序，也就是连铸顺序

    print("Protime:",Protime)
    print("fake:",situation.Protime,situation.Mchslist)
    return situation


# 得到结果后反转结果
def realsol(mchsStartTimes,mchsEndTimes,opIDsOnMchs,fakesitu):
    # 开始修正时间块为正序
    zeropoint = mchsEndTimes.max()
    # print("z：",zeropoint)
    for i in range(fakesitu.Num_process):  # 遍历行
        for j in range(fakesitu.Num_heat):  # 遍历列
            temptime1 = abs(mchsStartTimes[i][j] - zeropoint)
            temptime2 = abs(mchsEndTimes[i][j] - zeropoint)
            mchsEndTimes[i][j] = temptime1
            mchsStartTimes[i][j] = temptime2

    # 把连铸阶段的终止时间设置为开始时间+该工件的连铸加工时间
    lanzhuaction = opIDsOnMchs[0]
    # print("lanzhuaction:",lanzhuaction)     #把连铸阶段的action提取出来
    for index in range(fakesitu.Num_heat):
        item = lanzhuaction[index]  # 遍历连铸阶段的动作
        for i in range(fakesitu.Num_heat):  # 找到该动作对应的工件，并对对应的结束时间进行修改
            if item == i * fakesitu.Num_process:
                mchsEndTimes[0][index] = mchsStartTimes[0][index] + fakesitu.Cct[i]

    # 得到正序决策的最大完工时间
    print('Cmax:', mchsEndTimes.max())
    # pass


# 使用训练好的网络参数文件解决问题
def steelSP():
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
    # 直接加载参数

    ppo.policy.load_state_dict(torch.load(
        '../MyNetwork/{}.pth'.format(str(configs.n_j) + '_' + str(configs.n_m) + '_' + str(configs.low) + '_' + str(configs.high)),
        map_location=device))
    # str = "./MyNetwork/20_6_40_45.pth"
    # ppo.policy.load_state_dict(torch.load(str,map_location=device))

    # n_j = 10
    # n_m = 5         #除连铸外为3道工序,倒序给各工序的工件号
    # n_p = [3,2,4,3,2,n_j]
    # n_p = [4,4,4,4,1]       #单浇次--连铸机为1个
    # n_p = [4]*(n_j-1)+[n_j]
    # print(n_p)

    # low = 40
    # high = 50


    SEED = 10
    np.random.seed(SEED)

    '''arr = np.ones(3)
    idces = np.where(arr == -1)
    print(len(idces[0]))'''


    # 连铸时间--顺序对应于每个工件
    # Cct = [35, 30, 25, 20, 24, 26,20,22,23,21]


    # 生成工况参数
    Cct = [20]* configs.n_j
    Protime, Proseq = uni_instance_gen(n_j=configs.n_j, n_m=configs.n_m, low=configs.low, high=configs.high,Cct = Cct)  # 此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    Protime, Proseq = uni_instance_gen(n_j=configs.n_j, n_m=configs.n_m, low=40, high=41, Cct=Cct)
    # print('Dur')
    # print(data[0])
    # print('Mach')
    # print(data[-1])

    ### 修改during时间，使其形成倒序，并把连铸时间手动加上
    # 修改data[0]为原来的倒序
    # during = data[0]

    Pouridseqs = [[i for i in range(configs.n_j)]]        #单浇次,但这个变量是[[],[]]形式

    Pouridseqs = [[0,1,2,3,4,5,6,7],[8,9,10,11,12,13,14,15],[16,17,18,19,20,21,22,23]]          #两个浇次，在不同连铸机上

    # Pouridseqs =[[0,1,2,3,4,5,6,7],[17,18,19,20,21,22,23,24,25],[8,9,10,11,12,13,14,15,16],[26,27,28,29,30,31,32,33,34]]
    # Pouridseqs = [[0, 1, 2, 3, 4,5,6,7,8,9]]
    # 真实工况
    Mchids_Cc = [0,1,2] #,1]   #,0,1]           #浇次数目
    realsitu = Situation(configs.n_j,configs.n_m,configs.n_p,Protime,Proseq,Cct,Pouridseqs,Mchids_Cc,low=configs.low, high=configs.high)


    # 处理工况
    fakesitu = copy.deepcopy(realsitu)
    fakesitu = fakeData(fakesitu)

    print("-----------------")
    print(realsitu)
    print(realsitu.Protime)

    t1 = time.perf_counter()
    # 以下开始用转换顺序后的混合流水车间进行调度决策
    env = SJSSP(n_j=fakesitu.Num_heat, n_m=fakesitu.Num_process, n_p = fakesitu.Mchslist)  # (**)

    mchsStartTimes = -configs.high * np.ones_like(fakesitu.Protime.transpose(), dtype=np.int32)
    opIDsOnMchs = -fakesitu.Num_heat * np.ones_like(fakesitu.Protime.transpose(), dtype=np.int32)
    opIDsOn_para = -max(fakesitu.Mchslist) * np.ones_like(fakesitu.Protime.transpose(), dtype=np.int32)  # 记录操作的并行线id(**)
    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, fakesitu.Num_heat * fakesitu.Num_process, fakesitu.Num_heat * fakesitu.Num_process]),
                             n_nodes=fakesitu.Num_heat * fakesitu.Num_process,
                             device=device)

    adj, fea, candidate, mask = env.reset([fakesitu.Protime, fakesitu.Proseq])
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

        #####################################################
        pi, _ = ppo.policy(x=fea_torch,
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
        #####################################################


        # action_np = np.random.choice(env.omega[np.where(mask == 0)])

        #####################################################

        # 此处的a是随机选择
        # action = np.random.choice(omega[np.where(mask == 0)])
        # print(action)

        # d=np.take(data[-1], action)
        mch_a = np.take(fakesitu.Proseq, action_np) - 1
        # 找到本动作所处阶段的流水线数目
        n_p_a = fakesitu.Mchslist[mch_a]
        # print(mch_a)
        # print('action:', action_np)
        # t3 = time.time()
        # self.adj, fea, reward, self.done(), self.omega, self.mask
        adj, fea, reward, done, candidate, mask = env.step(action_np)
        # t4 = time.time()
        # ts.append(t4 - t3)
        # jobRdyTime_a, mchRdyTime_a = calJobAndMchRdyTimeOfa(a=action, mchMat=data[-1], durMat=data[0], mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs)
        # print('mchRdyTime_a:', mchRdyTime_a)
        startTime_a, flag = permissibleLeftShift(a=action_np, durMat=fakesitu.Protime.astype(np.single), mchMat=fakesitu.Proseq,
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
    # print("ewwwww:",env.adj)
    t2 = time.perf_counter()
    print("time_RL:", t2 - t1)

    durAlongMchs = np.take(fakesitu.Protime, opIDsOnMchs)
    mchsEndTimes = mchsStartTimes + durAlongMchs

    # 以下是决策结果整理
    # print('mchsStartTimes\n', mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', env.opIDsOn_para)
    # print('opIDsOnMchs\n',env.opIDsOnMchs)

    # 以下是倒序决策的流水车间的甘特图结果
    # plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, fakesitu.Num_heat, fakesitu.Num_process, fakesitu.Mchslist)

    # 此处对结果进行了正排的反转
    realsol(mchsStartTimes, mchsEndTimes, opIDsOnMchs, fakesitu)

    # 以下是决策结果经过正排序后
    # plotgant.figdata4Steel(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, fakesitu.Num_heat, fakesitu.Num_process, fakesitu.Mchslist, fakesitu)


if __name__ == '__main__':
    steelSP()