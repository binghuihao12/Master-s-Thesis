# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/5/3 8:59     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : dynamic_steel_main.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :单浇次动态调度
import copy
import pickle
import time

import numpy as np

from JSSP_Env import SJSSP
from Params import configs
import torch

from PPO_jssp_multiInstances import PPO, Memory
from agent_utils import select_action
from mb_agg import g_pool_cal
from paper_main.Situation import Situation

from paper_main import plotgant
from paper_main.manul_result import manuldeal
from permissibleLS import permissibleLeftShift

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
    # print("Mchslist", Mchslist)


    # 遍历浇次，对某个浇次的数据设置连铸加工时间累计
    for pourIds in situation.Pouridseqs:      #对于每个浇次
        temptime = []
        temp = 0
        for heatIds in pourIds:  # 对于某浇次的炉次
            temp += situation.Protime[heatIds][0]  # 连铸时间累计
            temptime.append(temp)
        temptime.reverse()
        for index, heatIds in enumerate(pourIds):
            situation.Protime[heatIds][0] = temptime[index]

    # # 把反转后的第一列加工时间，也就是正序最后一阶段，连铸阶段的加工时间改为连铸时间
    # for i in range(len(Protime)):
    #     temptime = 0
    #     for j in range(i, len(Protime) - 1):  # 第一个虚拟阶段的时间为连铸时间排序在她之后的和，比如第一个连铸工件在虚拟阶段的加工时间为所有工件连铸时间的和
    #         temptime += situation.Cct[j]
    #         # print(j, temptime)
    #     Protime[i][0] = temptime  # 设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
    #     # during[len(during)-1-i][0] = 10*i      #设置每一行的第一列全为10---代表每个工件的第一道工序-连铸的就绪时间
    #     # 不同时间代表该工序后的开始顺序，也就是连铸顺序

    for Mchid_index, Mchid_Cc in enumerate(situation.Mchids_Cc):  # 对于浇次对应的连铸机---等同于遍历连铸机
        if Mchid_index == situation.Mchids_Cc.index(
                Mchid_Cc):  # 如果当前连铸机id的index==该id第一次出现在Mchidslist里的index，则对该连铸机上的浇次做时间处理
            indices = [index for index, item in enumerate(situation.Mchids_Cc) if
                       item == Mchid_Cc]  # 对于某个连铸机，在其上浇铸的浇次index集合
            list_accMchcc_PourList = []
            endT_accPourList = []
            Num_accMch_Pour = len(indices)
            startT_Cc = [0] * len(indices)
            for item in indices:
                list_accMchcc_PourList = situation.Pouridseqs[item]  # 某连铸机上对应的多个浇次的炉次集合
                rowi = list_accMchcc_PourList[0]
                endT_accPourList.append(situation.Protime[rowi][0])  # 各个浇次连铸结束时间

            pour_interval = 10
            # 利用各浇次的结束时间设定下一浇次的开始时间
            del endT_accPourList[0]
            # 在未加最后一个浇次开始时间时加上浇次间隔
            endT_accPourList = [item + pour_interval for item in endT_accPourList]
            endT_accPourList.append(0)
            endT_accPourList.reverse()
            endT_accPourList = [sum(endT_accPourList[:i + 1]) for i in range(len(endT_accPourList))]
            endT_accPourList.reverse()

            # 赋给本连铸机上各浇次的开始时间
            startT_Cc = endT_accPourList

            for i in range(len(indices)):  # 对于在某台连铸机上进行连铸的不同浇次，加一个起始时间，越早开始的浇次，起始时间越长
                for j in situation.Pouridseqs[indices[i]]:
                    situation.Protime[j][0] += startT_Cc[i]  # 取出浇次对应的炉次开始时间，把每炉次的连铸加工时间+startT
                situation.startTs_Cc[indices[i]] = startT_Cc[i]

    # print("Protime:",Protime)
    #
    # print("fake:",situation.Protime,situation.Mchslist)

    return situation

# 得到结果后反转结果
def realsol(mchsStartTimes,mchsEndTimes,opIDsOnMchs,opIDsOn_para,fakesitu):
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

    # 修改工序id
    for i in range(fakesitu.Num_process):  # 遍历行,阶段
        for j in range(fakesitu.Num_heat):  # 遍历列
            temp = opIDsOnMchs[i][j]
            rowindex = temp // fakesitu.Num_process  # 工件号
            colindex = fakesitu.Num_process - 1 - temp % fakesitu.Num_process  # 真实阶段号
            real_opid = rowindex * fakesitu.Num_process + colindex
            opIDsOnMchs[i][j] = real_opid
            if colindex == fakesitu.Num_process - 1:  # 如果是连铸机阶段，则修改对应的连铸并行机器为0
                opIDsOn_para[i][j] = fakesitu.cal_processid_CcMchID(temp)

    # 得到正序决策的最大完工时间
    # print('Cmax:', mchsEndTimes.max())


def steelSP(situation):

    # 创建网络用来使用
    ppo = PPO(configs.lr, configs.gamma, configs.k_epochs, configs.eps_clip,
              n_j=situation.Num_heat,
              n_m=situation.Num_process,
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
    
    # str = "./10_5_40_45.pth"
    # ppo.policy.load_state_dict(torch.load(str,map_location=device))
    
    ppo.policy.load_state_dict(torch.load(
        '../MyNetwork/{}.pth'.format(str(situation.Num_heat) + '_' + str(situation.Num_process) + '_' + str(situation.low) + '_' + str(situation.high)),
        map_location=device))

    # 以下开始用转换顺序后的混合流水车间进行调度决策
    env = SJSSP(n_j=situation.Num_heat, n_m=situation.Num_process, n_p=situation.Mchslist)  # (**)

    mchsStartTimes = -configs.high * np.ones_like(situation.Protime.transpose(), dtype=np.int32)
    opIDsOnMchs = -situation.Num_heat * np.ones_like(situation.Protime.transpose(), dtype=np.int32)
    opIDsOn_para = -max(situation.Mchslist) * np.ones_like(situation.Protime.transpose(),
                                                          dtype=np.int32)  # 记录操作的并行线id(**)
    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, situation.Num_heat * situation.Num_process,
                                                    situation.Num_heat * situation.Num_process]),
                             n_nodes=situation.Num_heat * situation.Num_process,
                             device=device)

    adj, fea, candidate, mask = env.reset([situation.Protime, situation.Proseq])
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
        ####################################################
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

        ########################################################
        # action_np = np.random.choice(env.omega[np.where(mask == 0)])
        ########################################################

        # 此处的a是随机选择
        # action = np.random.choice(omega[np.where(mask == 0)])
        # print(action)

        # d=np.take(data[-1], action)
        mch_a = np.take(situation.Proseq, action_np) - 1
        # 找到本动作所处阶段的流水线数目
        n_p_a = situation.Mchslist[mch_a]
        # print(mch_a)
        # print('action:', action_np)
        # t3 = time.time()
        # self.adj, fea, reward, self.done(), self.omega, self.mask
        adj, fea, reward, done, candidate, mask = env.step(action_np)
        # t4 = time.time()
        # ts.append(t4 - t3)
        # jobRdyTime_a, mchRdyTime_a = calJobAndMchRdyTimeOfa(a=action, mchMat=data[-1], durMat=data[0], mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs)
        # print('mchRdyTime_a:', mchRdyTime_a)
        startTime_a, flag = permissibleLeftShift(a=action_np, durMat=situation.Protime.astype(np.single),
                                                 mchMat=situation.Proseq,
                                                 mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,
                                                 opIDsOn_para=opIDsOn_para, n_p=n_p_a)
        flags.append(flag)
        # print('startTime_a:', startTime_a)
        # print('mchsStartTimes/n', mchsStartTimes)
        # print('NOOOOOOOOOOOOO' if not np.array_equal(env.mchsStartTimes, mchsStartTimes) else '/n')
        # 我的注释掉了
        # print('opIDsOnMchs/n', opIDsOnMchs)
        # print('LBs/n', env.LBs)

        rewards.append(reward)
        # print('ET after action:/n', env.LBs)
        # print()

        if env.done():
            # print('opIDsOnMchs/n', opIDsOnMchs)
            # print('LBs/n', env.LBs)
            break

    # print("flags:",env.flags)

    durAlongMchs = np.take(situation.Protime, opIDsOnMchs)
    mchsEndTimes = mchsStartTimes + durAlongMchs

    # 以下是决策结果整理
    # print('mchsStartTimes\n', mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', opIDsOn_para)
    # print('opIDsOnMchs\n', opIDsOnMchs)

    # 以下是倒序决策的流水车间的甘特图结果
    # plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, situation.Num_heat,
    #                     situation.Num_process, situation.Mchslist)

    # 此处对结果进行了正排的反转
    realsol(mchsStartTimes, mchsEndTimes, opIDsOnMchs,opIDsOn_para, situation)

    # 以下是决策结果经过正排序后
    # plotgant.figdata4Steel(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, situation.Num_heat,
    #                        situation.Num_process, situation.Mchslist,situation)
    print('oldCmax:', mchsEndTimes.max())
    return opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para

def uni_instance_gen(n_j, n_m, low, high, Cct):
    times = np.random.randint(low=low, high=high, size=(n_j, n_m))
    times[:, -1] = Cct      #修改连铸时间
    machines = np.expand_dims(np.arange(1, n_m+1), axis=0).repeat(repeats=n_j, axis=0)
    # machines = np.arange(1, n_m + 1).repeat(repeats=n_j, axis=0)
    #猜测：time为工件工序需要的随机时间/实现的时间点，由于时间范围设定在1-99，会有重复，应该不是时间点，就是耗费的时间
    # machines为工序需要的机器，此处打乱了，但对于一行（也就是一个工件），不重复，应该是该工件的工序对应的机器
    #如果想从作业车间调度改成炼钢调度，需要机器序列不打乱
    return times, machines

# 单浇次动态调度
# def usenet(Num_heat, Num_process, Mchslist, data, flag_nochange, oldsolution):
def usenet(newSitu, flag_nochange, oldsolution):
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
    # str = "D:/Lbr/Project/torchPRG/L2D-main/paper_main/single_steel/12_5_40_45.pth"
    # ppo.policy.load_state_dict(torch.load(str, map_location=device))

    ppo.policy.load_state_dict(torch.load(
        '../MyNetwork/{}.pth'.format(
            str(newSitu.New_Num_heat) + '_' + str(newSitu.Num_process) + '_' + str(newSitu.low) + '_' + str(newSitu.high)),
        map_location=device))

    SEED = 10
    np.random.seed(SEED)
    t1 = time.perf_counter()
    env = SJSSP(n_j=newSitu.New_Num_heat, n_m=newSitu.Num_process, n_p=newSitu.Mchslist)  # (**)

    '''arr = np.ones(3)
    idces = np.where(arr == -1)
    print(len(idces[0]))'''

    # rollout env random action
    # t1 = time.time()
    # data = uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high)       #此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    # print('Dur')
    # print(data[0])
    # print('Mach')
    # print(data[-1])

    # mchsStartTimes = -configs.high * np.ones_like(data[0].transpose(), dtype=np.int32)
    # opIDsOnMchs = -n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
    # opIDsOn_para = -max(n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)  # 记录操作的并行线id(**)

    g_pool_step = g_pool_cal(graph_pool_type=configs.graph_pool_type,
                             batch_size=torch.Size([1, newSitu.New_Num_heat * newSitu.Num_process,newSitu.New_Num_heat * newSitu.Num_process]),
                             n_nodes= newSitu.New_Num_heat * newSitu.Num_process,
                             device=device)

    adj, fea, candidate, mask = env.reset([newSitu.New_Protime,newSitu.New_Proseq])
    rewards = []
    flags = []
    memory = Memory()
    # ts = []

    # t1=time.perf_counter()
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
        ########################################################
        pi, _ = ppo.policy(x=fea_torch ,
                           graph_pool=g_pool_step,
                           padded_nei=None,
                           adj=adj_torch ,
                           candidate=candidate_torch.unsqueeze(0) ,
                           mask=mask_torch.unsqueeze(0))

        action_tensor, a_idx = select_action(pi, candidate_torch, memory)
        # print("action:",action_tensor)
        action_cpu = action_tensor.cpu()

        action_np = action_cpu.numpy()
        ########################################################
        # action_np = np.random.choice(env.omega[np.where(mask == 0)])

        mch_a = np.take(newSitu.New_Proseq, action_np) - 1
        # n_p_a = newSitu.Mchslist[mch_a]

        adj, fea, reward, done, candidate, mask = env.step(action_np)
        rewards.append(reward)
        # print("fea:",fea)

        if env.done():
            print('新决策完成')
            # print('LBs/n', env.LBs)
            break
    # t2 = time.time()
    # print(t2 - t1)
    t2 = time.perf_counter()
    durAlongMchs = np.take(newSitu.New_Protime, env.opIDsOnMchs)
    mchsEndTimes = env.mchsStartTimes + durAlongMchs

    # print('mchsStartTimes\n', env.mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', env.opIDsOn_para)
    # print('newCmax:', mchsEndTimes.max())
    print("ML_T:",t2-t1)
    # 画甘特图--先注释
    # opMcs = [0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0,1,2]
    # plotgant.figdata4SP(env.opIDsOnMchs,env.mchsStartTimes,mchsEndTimes,env.opIDsOn_para, n_j=newSitu.New_Num_heat, n_m=newSitu.Num_process, n_p=newSitu.Mchslist)
    return env.opIDsOnMchs,env.mchsStartTimes,mchsEndTimes,env.opIDsOn_para

def ds_main():      #dynamic_steel_main
    # 生成原订单
    # 生成工况参数
    Cct = [20] * configs.n_j
    Protime, Proseq = uni_instance_gen(n_j=configs.n_j, n_m=configs.n_m, low=configs.low, high=configs.high,
                                       Cct=Cct)  # 此处随机生成对应的duringtime，如果修改为炼钢，那么需要在手动对第一列时间进行修改
    Pouridseqs = [[0, 1, 2, 3,4], [5, 6, 7,8,9]]    #,[8,9, 10, 11],[12, 13, 14,15]]  #, 16, 17,18, 19]]   #,21,22,23]]    #,[23,24,25,26,27,28,29]]    #,[15, 16, 17, 18, 19]]  # 两个浇次，在不同连铸机上

    Mchids_Cc = [0,1]   #,0,1]  # 浇次数目
    realsitu = Situation(configs.n_j, configs.n_m, configs.n_p, Protime, Proseq, Cct, Pouridseqs, Mchids_Cc,
                         low=configs.low, high=configs.high)

    # 处理工况
    fakesitu = copy.deepcopy(realsitu)
    fakesitu = fakeData(fakesitu)


    # 返回的是机器号，开始时间、结束时间、并行机器号
    opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = steelSP(fakesitu)

    # print("realsitu",realsitu)

    # print('mchsStartTimes\n', mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', opIDsOn_para)
    # print('opIDsOnMchs:\n', opIDsOnMchs)
    oldsolution = Solution(fakesitu.Num_heat,fakesitu.Num_process,fakesitu.Mchslist,fakesitu.Protime,opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para)
    oldsolution_1st = copy.deepcopy(oldsolution)        #炼钢调度初始情况

    # 添加解决方案
    realsitu.addSolution(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para)
    # 保存当前情况
    realsitu.save(realsitu.Num_heat,realsitu.Num_process)

    # 假设干扰时间为150
    InsertT =60
    print("insertT:",InsertT)
    # 新订单情况
    Insert_Heat = 2
    new_lianzhutime = [20] * Insert_Heat
    Insert_pour = 1
    Insert_Pouridseqs = [i+realsitu.Num_heat for i in range(Insert_Heat)]
    Insert_Pouridseqs = [10,11]
    Insert_Protime,Insert_Proseq = uni_instance_gen(Insert_Heat,realsitu.Num_process, low=35, high=40,Cct=new_lianzhutime)
    newSitu = realsitu.addOrder(Insert_Heat,InsertT,Insert_Protime,Insert_Proseq,Insert_pour,Insert_Pouridseqs)


    # # 拼接连铸时间
    # all_lianzhutime = np.concatenate((lianzhutime, new_lianzhutime), axis=0)
    #
    # # 新旧订单拼接成新的交给那个时间和机器
    # all_data0 = np.concatenate((old_data[0], new_data[0]), axis=0)
    # all_data1 = np.concatenate((old_data[1], new_data[1]), axis=0)
    # # 把加工时间最后一个阶段改为连铸时间
    # all_data0[:, -1] = all_lianzhutime
    # all_data = (all_data0, all_data1)
    #
    #
    configs.n_j = newSitu.New_Num_heat       #此处是修改网络从10*5到12*5

    # 根据干扰出现时间修改加工时间
    Pt_tmp = newSitu.New_Protime
    # 不需修改标识位：为1时当前工序不需修改
    flag_nochange = np.zeros_like(Pt_tmp)        #flag_nochange大小为工件数*阶段数
    for i in range(newSitu.Num_heat):        #遍历工件
        for j in range(newSitu.Num_process):       #遍历工序
            if mchsStartTimes[j][i]<=newSitu.InsertT:     #实际调度方案里找开始时间大于T的
                action_id = opIDsOnMchs[j][i]       #开始时间对应的工序id
                temp_n_i = action_id // newSitu.Num_process           #计算工序对应的工件号
                temp_m_j = action_id % newSitu.Num_process            #计算工序对应的阶段号
                # print("temp:",action_id,temp_n_i,temp_m_j)
                flag_nochange[temp_n_i][temp_m_j] = 1                #设置修改标识,为1代表加工完成不需要修改，为2代表正在加工
                Pt_tmp[temp_n_i][temp_m_j] = 0  # 设置对应工序的加工时间为0

                if mchsEndTimes[j][i]>newSitu.InsertT:
                    # 如果开始时间小于t，结束时间大于t，则在t时刻正在加工
                    # 令完工时间多于t的部分放到加工时间里
                    Pt_tmp[temp_n_i][temp_m_j] = mchsEndTimes[j][i] - newSitu.InsertT
                    # 标识位为2代表当前加工时间为：mchsEndTimes[j][i] - T
                    flag_nochange[temp_n_i][temp_m_j] = 2

    # print("n_p_1st:",n_p_1st)
    # opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = usenet(newSitu.New_Num_heat, newSitu.Num_process, newSitu.Mchslist, [Insert_Protime,Insert_Proseq],flag_nochange,oldsolution)
    opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = usenet(newSitu,flag_nochange, oldsolution)

    # print('mchsStartTimes/n', mchsStartTimes)
    # print('mchsEndTimes/n', mchsEndTimes)
    # print('opIDsOn_para/n', opIDsOn_para)
    # print('opIDsOnMchs:/n', opIDsOnMchs)
    # print("此时再次调度完成，但没+120")
    # plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, n_j + new_n, n_m, n_p)


    # 插入时间后的决策都是从0开始，所以在最后的方案里加上
    for j in range(newSitu.New_Num_heat):
        for i in range(newSitu.Num_process):
            mchsStartTimes[i][j] = mchsStartTimes[i][j] + newSitu.InsertT
            mchsEndTimes[i][j] = mchsEndTimes[i][j] + newSitu.InsertT

    # 修改时间,得到最终的动态调度方案信息
    for i in range(newSitu.Num_heat):
        for j in range(newSitu.Num_process):
            if flag_nochange[i][j] != 0:  # 如果该动作标识位-修改，则把开始结束和并行机器时间改为原来的
                a_id = i * newSitu.Num_process + j
                rowindex, colindex = np.where(opIDsOnMchs == a_id)  # 找到动作在新方案中对应的索引
                rowindex, colindex = rowindex[0], colindex[0]

                old_rowindex, old_colindex = np.where(oldsolution_1st.opIDsOnMchs == a_id)  # 找到动作在新方案中对应的索引
                old_rowindex, old_colindex = old_rowindex[0], old_colindex[0]

                mchsStartTimes[rowindex][colindex] = oldsolution_1st.mchsStartTimes[old_rowindex][old_colindex]  # 修改新方案中加flag的
                mchsEndTimes[rowindex][colindex] = oldsolution_1st.mchsEndTimes[old_rowindex][old_colindex]
                opIDsOn_para[rowindex][colindex] = oldsolution_1st.opIDsOn_para[old_rowindex][old_colindex]

    # print("此时修正了时间")

    # plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para,newSitu.New_Num_heat, newSitu.Num_process, newSitu.Mchslist)

    newsolution = Solution(realsitu.New_Num_heat, realsitu.Num_process, realsitu.Mchslist, realsitu.Protime, opIDsOnMchs,
                           mchsStartTimes, mchsEndTimes, opIDsOn_para)

    # print("newSitu", newSitu.New_Num_heat,newSitu.New_Pouridseqs)
    # print('mchsStartTimes\n', mchsStartTimes)
    # print('mchsEndTimes\n', mchsEndTimes)
    # print('opIDsOn_para\n', opIDsOn_para)
    # print('opIDsOnMchs:\n', opIDsOnMchs)
    # mchsStartTimes[0][0]  = 0
    # print('mchsStartTimes\n', mchsStartTimes)
    print("max:",mchsEndTimes.max())

    # with open('datafile/realsitu.pkl', 'wb') as file:
    #     pickle.dump(realsitu, file)
    # with open('datafile/oldsolution.pkl', 'wb') as file:
    #     pickle.dump(oldsolution_1st, file)
    # with open('datafile/newSitu.pkl', 'wb') as file:
    #     pickle.dump(newSitu, file)
    # with open('datafile/newsolution.pkl', 'wb') as file:
    #     pickle.dump(newsolution, file)

    opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = manuldeal(realsitu, oldsolution, newSitu, newsolution)

    final_solution = Solution(realsitu.New_Num_heat, realsitu.Num_process, realsitu.Mchslist, realsitu.New_Protime,
                           opIDsOnMchs,mchsStartTimes, mchsEndTimes, opIDsOn_para)

    # 添加解决方案
    newSitu.addSolution(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para)
    # 保存当前情况
    newSitu.save(newSitu.New_Num_heat,newSitu.Num_process)

if __name__ == '__main__':
    ds_main()