# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/5/3 20:52     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : manul_result.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :得到动态调度结果后，通过人工确定最后的工作方案
import copy
import pickle

import numpy as np

import plotgant
from Params import configs
from paper_main.newpermissibleLS import newpermissibleLS
from permissibleLS import permissibleLeftShift


# 输入：动态决策得到结果，静态调度结果,realsituation,newsitu,oldsolution,newsolution
# 输出：人工处理后得到的结果     finalsolution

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


def manuldeal(realsitu,oldsolution,newSitu,newsolution):

    # 提取静态调度各炉次的开浇时间
    stsCct_StartT = []
    stsCct_EndT = []
    stsCct_Mchids = []
    for i in range(newSitu.Num_heat):  # 遍历各个工件，找到每个工件倒数第二个，也就是连铸前一阶段的结束时间
        tempopids = (i + 1) * newSitu.Num_process - 1  # 或者   i* newSitu.Num_process + （Num_process - 2）
        rowindexs, colindexs = np.where(oldsolution.opIDsOnMchs == tempopids)
        rowindex, colindex = rowindexs[0], colindexs[0]
        tempBeforeCct = oldsolution.mchsStartTimes[rowindex][colindex]
        stsCct_StartT.append(tempBeforeCct)
        stsCct_EndT.append(oldsolution.mchsEndTimes[rowindex][colindex])
        stsCct_Mchids.append(oldsolution.opIDsOn_para[rowindex][colindex])
    # print("静态调度各炉次连铸的开始时间", stsCct_StartT)
    # print("静态调度各炉次连铸的并行机id", stsCct_Mchids)

    ### 连铸前的调度都别动
    beforeCct = []
    for i in range(newSitu.New_Num_heat):  # 遍历各个工件，找到每个工件倒数第二个，也就是连铸前一阶段的结束时间
        tempopids = (i + 1) * newSitu.Num_process - 2  # 或者   i* newSitu.Num_process + （Num_process - 2）
        rowindexs, colindexs = np.where(newsolution.opIDsOnMchs == tempopids)
        rowindex, colindex = rowindexs[0], colindexs[0]
        tempBeforeCct = newsolution.mchsEndTimes[rowindex][colindex]
        beforeCct.append(tempBeforeCct)
    # print("各炉次连铸前的结束时间", beforeCct)
    # print("浇次情况：", newSitu.Pouridseqs, newSitu.New_Pouridseqs)

    ### 确定新订单各炉次的动作id
    opIds_Cct = [((i + 1) * newSitu.Num_process - 1) for i in range(newSitu.New_Num_heat)]
    opIds_para_Cct = [-max(configs.n_p)] * newSitu.New_Num_heat
    dyCct_StartT = [-configs.high] * newSitu.New_Num_heat
    dyCct_EndT = [0] * newSitu.New_Num_heat

    ### 设定原炉次的连铸机器id为静态连铸机id
    # opIds_para_Cct[0:newSitu.Num_heat] = stsCct_Mchids

    ### 计算原浇次的延迟时间
    delaytime_pour = [0] * newSitu.Num_pour
    # 对于每个浇次分别计算，分别判断浇次中炉次就绪最晚时间，和连铸机的最晚就绪时间
    for i in range(newSitu.Num_pour):  # 对于原浇次
        jobreadytime_pour = []
        old_startCct_pour = []
        for heatId in newSitu.Pouridseqs[i]:
            jobreadytime_heat = beforeCct[heatId]  # 记录每个炉次的就绪时间,int
            jobreadytime_pour.append(jobreadytime_heat)  # 记录当前浇次的就绪时间
            old_startCct_heat = stsCct_StartT[heatId]  # 记录原方案的开始时间
            old_startCct_pour.append(old_startCct_heat)  # 记录浇次原开始时间
        time_interval = (np.array(jobreadytime_pour) - np.array(old_startCct_pour)).tolist()
        delaytime_pour[i] = max(time_interval)  # 令当前浇次的延长时间为所有炉次的就绪时间
        # 如果当前浇次是连铸机上第一个浇次，那么浇次开始的延迟时间就是自己的延迟时间，
        # 如果非第一浇次，那么浇次的延迟时间要累计前面浇次的延长时间
    # print(delaytime_pour)

    ### 计算以浇次对象的浇次就绪时间和浇次加工时间
    Rdytime_pour = [0] * newSitu.New_Num_pour  # 计算浇次就绪时间
    Protime_pour = [0] * newSitu.New_Num_pour  # 计算浇次加工时间

    # 先计算原浇次
    for i in range(newSitu.Num_pour):
        heatId_1st_pour = newSitu.Pouridseqs[i][0]      #计算浇次中第一个就绪时间
        Rdytime_pour[i] = stsCct_StartT[heatId_1st_pour] + delaytime_pour[i]
        tempProtime = 0
        for heatId in newSitu.Pouridseqs[i]:
            tempProtime += newSitu.New_Cct[heatId]
        Protime_pour[i] = tempProtime

    #再计算新浇次
    for i in list(range(newSitu.Num_pour, newSitu.New_Num_pour)):
        # 先计算新浇次加工时间
        tempProtime = 0
        heatrdytime = []        #长度为本浇次的炉次个数
        for heatId in newSitu.New_Pouridseqs[i]:
            tempProtime += newSitu.New_Cct[heatId]
            heatrdytime.append(beforeCct[heatId])       #当前浇次所有炉次的就绪时间
        Protime_pour[i] = tempProtime

        # 再计算新浇次就绪时间
        # 先计算应该的开浇时间,对于本浇次的炉次来说,按照从第一炉次就绪时间往后推的所有炉次开始时间
        pouroldstart_1st = heatrdytime[0]       #原浇次的开浇时间为第一个浇次的就绪时间
        pouroldstart = []       #长度为本浇次的炉次个数
        tempstart = pouroldstart_1st
        for heatId in newSitu.New_Pouridseqs[i]:
            pouroldstart.append(tempstart)
            tempstart = tempstart + newSitu.New_Cct[heatId]
        # 计算浇次中每个炉次对应的延迟时间
        delay_pour_heat = np.array(heatrdytime) - np.array(pouroldstart)
        delay_acc_pour = max(delay_pour_heat)
        # 浇次就绪时间为原开始时间+浇次延迟时间
        Rdytime_pour[i] = delay_acc_pour + pouroldstart_1st

    #对于浇次进行决策,看作n_m=1,n_j = New_Num_pour的决策
    Protime_pour = [[x] for x in Protime_pour]
    durMat = Protime_pour
    startTimesForMchOfa =np.array([-configs.high] * newSitu.New_Num_pour)
    opsIDsForMchOfa = np.array([-newSitu.New_Num_pour] * newSitu.New_Num_pour)
    opIDsOn_paraOfa = np.array([-max(configs.n_p)]  * newSitu.New_Num_pour)
    n_p_a = newSitu.Mchslist[-1]
    for i in range(newSitu.New_Num_pour):
        a = i
        jobRdyTime_a = Rdytime_pour[i]
        startTime_a,flag = newpermissibleLS(a, durMat, startTimesForMchOfa, opsIDsForMchOfa, opIDsOn_paraOfa, n_p_a, jobRdyTime_a)

    # print("浇次开始时间:",startTimesForMchOfa)
    # print(opsIDsForMchOfa)
    # print(opIDsOn_paraOfa)
    # 浇次开始时间
    newstart_Cct =  startTimesForMchOfa     #长度为New_Num_pour
    newpara_Cct = opIDsOn_paraOfa

    # # 计算累计延迟时间
    # sumdelaytime_pour = [0] * newSitu.Num_pour  # 累计延迟时间--真实的延迟时间
    # Mchids_Cc_set = list(set(newSitu.Mchids_Cc))
    # for item in Mchids_Cc_set:
    #     indices = [index for index, value in enumerate(newSitu.Mchids_Cc) if value == item]  # 列出当前item的所有索引
    #     sub_delayt = [delaytime_pour[index] for index in indices]  # 找到对应索引的延迟时间
    #     cumulative_delaylist = [sum(sub_delayt[:i + 1]) for i in range(len(sub_delayt))]  # 累计延迟时间
    #     for i, j in enumerate(indices):
    #         sumdelaytime_pour[j] = cumulative_delaylist[i]
    # print(sumdelaytime_pour)

    # 修改当前浇次开始时间
    # 理论上讲,同一台连铸机上的
    for i in range(newSitu.Num_pour):
        temp = newstart_Cct[i]
        for heatId in newSitu.Pouridseqs[i]:
            #修改原浇次的开始和结束时间
            dyCct_StartT[heatId] =  temp
            temp += newSitu.New_Cct[i]
            dyCct_EndT[heatId] = dyCct_StartT[heatId] + newSitu.New_Cct[i]
            opIds_para_Cct[heatId] = newpara_Cct[i]

    for i in list(range(newSitu.Num_pour, newSitu.New_Num_pour)):
        temp = newstart_Cct[i]
        # start_acc_pour =         #当前浇次的开始时间
        for heatId in newSitu.New_Pouridseqs[i]:    #计算新浇次中炉次的开始时间
            dyCct_StartT[heatId] = temp
            temp += newSitu.New_Cct[heatId]
            dyCct_EndT[heatId] = dyCct_StartT[heatId] + newSitu.New_Cct[heatId]
            opIds_para_Cct[heatId] = newpara_Cct[i]

    # print("-----------------------")
    # print(dyCct_StartT)
    # print(dyCct_EndT)
    # print(opIds_para_Cct)
    # print(opIds_Cct)
    # print("-----------------------")


    mchsStartTimes = copy.deepcopy(newsolution.mchsStartTimes)
    mchsEndTimes = copy.deepcopy(newsolution.mchsEndTimes)
    opIDsOnMchs = copy.deepcopy(newsolution.opIDsOnMchs)
    opIDsOn_para = copy.deepcopy(newsolution.opIDsOn_para)
    mchsStartTimes[-1:] = dyCct_StartT
    opIDsOnMchs[-1:] = opIds_Cct
    opIDsOn_para[-1:] = opIds_para_Cct
    mchsEndTimes[-1:] = dyCct_EndT

    """
    # 到此处，原浇次的延迟已经解决，计算插入炉次的就绪时间，计算连铸机的就绪时间，记录炉次的连铸时间
    for a in opIds_Cct[newSitu.Num_heat:newSitu.New_Num_heat]:
        startTime_a, flag = permissibleLeftShift(a=a, durMat=newSitu.New_Protime, mchMat=newSitu.New_Proseq,
                                                 mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,
                                                 opIDsOn_para=opIDsOn_para, n_p=newSitu.Mchslist[-1])
        print(startTime_a, flag)

    # 此时插入炉次的开始时间已确定,计算结束时间
    dyCct_StartT = mchsStartTimes[-1:][0].tolist()
    for heatId in list(range(newSitu.Num_heat, newSitu.New_Num_heat)):
        a = newSitu.New_Cct[heatId]
        dyCct_EndT[heatId] = dyCct_StartT[heatId] + newSitu.New_Cct[heatId]
    mchsEndTimes[-1:] = dyCct_EndT

    print("--------打印最终的决策结果---------------")
    print(mchsStartTimes)
    print(mchsEndTimes)
    print(opIDsOnMchs)
    print(opIDsOn_para)
    print("---------画图--------------")
    """

    # plotgant.figdata4SP(opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para, newSitu.New_Num_heat,
    #                     newSitu.Num_process, newSitu.Mchslist)
    # return manul_result
    return opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para


if __name__ == '__main__':

    with open('datafile/realsitu.pkl', 'rb') as file:
        realsitu = pickle.load(file)
    with open('datafile/oldsolution.pkl', 'rb') as file:
        oldsolution = pickle.load(file)
    with open('datafile/newSitu.pkl', 'rb') as file:
        newSitu = pickle.load(file)
    with open('datafile/newsolution.pkl', 'rb') as file:
        newsolution = pickle.load(file)

    manuldeal(realsitu, oldsolution, newSitu, newsolution)

    # opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para = manuldeal(realsitu,oldsolution,newSitu,newsolution)






