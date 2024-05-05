# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/5/5 10:19     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : newpermissibleLS.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :

import random

from Params import configs
import numpy as np
import plotgant

def newpermissibleLS(a, durMat,startTimesForMchOfa, opsIDsForMchOfa, opIDsOn_paraOfa,n_p_a,jobRdyTime_a):
    # print("当前动作：",a)
    # a为动作序列号，durMat, mchMat为对应动作所需的时间和阶段号， opIDsOn_para为动作的流水线id
    # mchsStartTimes为动作对应的开始时间，opIDsOnMchs为动作的序列（在某一固定阶段，同一流水线的动作序列按开始先后先后进行插入）,
    #
    # 计算工件就绪时间
    jobRdyTime_a = jobRdyTime_a
    # 计算机器就绪时间及此动作开始时间和是否插入间隙的标志,同时更新参数矩阵
    startTime_a,flag = calMchRdyAndStartTimeOfa(a, durMat, startTimesForMchOfa, opsIDsForMchOfa, opIDsOn_paraOfa,n_p_a,jobRdyTime_a)
    return startTime_a,flag

def calJobRdyTimeOfa(a, durMat, mchMat, mchsStartTimes, opIDsOnMchs):
    # cal jobRdyTime_a----计算工件当前动作就绪时间--也就是什么是时候可以开始此动作
    # 如果a是不某工件的第一道工序，则计算a所处的工序id
    jobPredecessor = a - 1 if a % mchMat.shape[1] != 0 else None
    if jobPredecessor is not None:
        # 如果不是第一阶段，则计算工件前一阶段动作所需dur和前一阶段开始时间
        durJobPredecessor = np.take(durMat, jobPredecessor)
        mchJobPredecessor = np.take(mchMat, jobPredecessor) - 1
        jobRdyTime_a = (mchsStartTimes[mchJobPredecessor][
                            np.where(opIDsOnMchs[mchJobPredecessor] == jobPredecessor)] + durJobPredecessor).item()
    else:
        # 如果是第一阶段则就绪时间为0
        jobRdyTime_a = 0
    return jobRdyTime_a

def calMchRdyTimeOfa(n_p_a, durMat,opIDsOn_paraOfa,opsIDsForMchOfa, startTimesForMchOfa):
    # 动作所处阶段的开始时间行-startTimesForMchOfa
    # 动作所处阶段操作id行-opsIDsForMchOfa
    # 动作所处阶段对应的流水线号-opIDsOn_paraOfa
    mchRdyTimeOfa =[]
    for p_index in range(n_p_a):
        # # 计算每条流水线机器就绪时间
        # # 如果此阶段(mch_a阶段)opIDsOnMchs有操作队列(已有工件在等待该阶段机器)，则返回最近的操作id
        # # 流水线未满---在此阶段中操作数小于流水线数则流水线未满
        # # 如果流水线已满，计算每条线上的最新opid和结束时间
        # if p_index not in opIDsOn_para[mch_a]:
        #     # 如果当前流水线没有操作，机器就绪时间为0，且流水线号为当前p
        #     mchRdyTime_a = 0
        # # 如果此阶段(mch_a阶段)opIDsOnMchs有操作队列(已有工件该阶段在等待机器)，则计算流水线上最新的动作及结束时间
        # # 某阶段中某条流水线的操作序列opIDsOnMchPIndex
        # opIDsOnMchPIndex = opsIDsForMchOfa[np.where(opIDsOn_para[mch_a] == p_index)]
        # # 某阶段中某条流水线的操作序列的startTimesForMchOfa
        # startTimesMchPIndex = startTimesForMchOfa[np.where(opIDsOn_para[mch_a] == p_index)]
        # # 本条流水线的最新操作
        # mchPredecessor = opIDsOnMchPIndex[-1]
        # # 取出最近等待操作dur时间
        # durMchPredecessor = np.take(durMat, mchPredecessor)
        # # 加上该阶段机器的等待开始时间  得到机器就绪时间
        # mchRdyTime_a = (startTimesMchPIndex[-1] + durMchPredecessor).item()
        # 计算每条流水线是否能插入动作a
        # 工件就绪时间是否小于动作所处阶段中的已有动作的开始时间，不包含0时刻的动作
        # 此处的mchRdyTime_a是指本条流水线对应的机器就绪时间

        # 计算每条流水线机器就绪时间
        # 如果此阶段(mch_a阶段)opIDsOnMchs有操作队列(已有工件在等待该阶段机器)，则返回最近的操作id
        # 流水线未满---在此阶段中操作数小于流水线数则流水线未满
        # 如果流水线已满，计算每条线上的最新opid和结束时间
        if p_index not in opIDsOn_paraOfa:
            # 如果当前流水线没有操作，机器就绪时间为0
            mchRdyTime_a = 0
        else:
            # 如果此阶段(mch_a阶段)opIDsOnMchs有操作队列(已有工件该阶段在使用该流水线机器)，则计算流水线上最新的动作及结束时间
            # 某阶段中某条流水线的操作序列opIDsOnMchPIndex
            opIDsOnMchPIndex = opsIDsForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
            # 某阶段中某条流水线的操作序列的startTimesForMchOfa
            startTimesMchPIndex = startTimesForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
            # 本条流水线的最新操作
            ###########################出错地方###############################
            # 取出该条流水线上最新的动作，不代表当前最晚执行结束的动作---可能有两三个该阶段动作都在运行，时间不同
            # 此时机器就绪时间应为该流水线上所有动作最晚结束时间、
            temp_end  = []
            for i in range(len(opIDsOnMchPIndex)):
                mchPredecessor = opIDsOnMchPIndex[i]
                # 取出最近等待操作dur时间
                durMchPredecessor = np.take(durMat, mchPredecessor)
                # 加上该阶段机器的等待开始时间  得到机器就绪时间
                mchRdyTime_a = (startTimesMchPIndex[i] + durMchPredecessor).item()
                temp_end.append(mchRdyTime_a)
            mchRdyTime_a = max(temp_end)
            ###################################################
            # mchPredecessor = opIDsOnMchPIndex[-1]
            # # 取出最近等待操作dur时间
            # durMchPredecessor = np.take(durMat, mchPredecessor)
            # # 加上该阶段机器的等待开始时间  得到机器就绪时间
            # mchRdyTime_a = (startTimesMchPIndex[-1] + durMchPredecessor).item()
            ###################################################
        # 此时的mchRdyTime_a_p是1*p的行向量，代表所有流水线对于a的就绪时间，且该变量的index代表了流水线号
        mchRdyTimeOfa.append(mchRdyTime_a)
    return mchRdyTimeOfa


def calLegalPos(dur_a, jobRdyTime_a, durMat, possiblePos, startTimesForMchOfa_p, opsIDsForMchOfa_p):
    # 当前阶段制定流水线的加工工序结束时间
    endtime_a_p = startTimesForMchOfa_p + np.take(durMat, opsIDsForMchOfa_p)
    # possiblePos = np.where(jobRdyTime_a < startTimesForMchOfa_p)[0]

    # 计算间隔大小
    temp_start = sorted(startTimesForMchOfa_p)
    temp_end = sorted(endtime_a_p)
    GapStartTimes = np.append(0, temp_end)[:-1]
    GapEndTimes = temp_start
    for i in range(len(GapStartTimes)):
        # 如果工件就绪时间在间隙中间，那么令间隙的开始时间为jobRdyTime_a，
        # 由于possiblePos = np.where(jobRdyTime_a < startTimesForMchOfa_p)[0]，所以不存在jobRdyTime_a = GapEndTimes[i]，
        # 如果jobRdyTime_a = GapStartTimes[i]，那么间隙开始时间可以保持原样
        if (jobRdyTime_a<GapEndTimes[i]) & (jobRdyTime_a > GapStartTimes[i]):
            GapStartTimes[i] = jobRdyTime_a
    Gaplen = np.array(GapEndTimes) - np.array(GapStartTimes)

    # 可能的插入间隙的结束时间
    a = startTimesForMchOfa_p[possiblePos]
    possibleGaps = []
    endTimesForPossiblePos = []
    # 把可能插入的间隙
    for item in a:
        possible_gapid = np.where(GapEndTimes == item)[0]
        possible_gaplen = Gaplen[possible_gapid]
        possibleGaps.append(possible_gaplen)
        endTimesForPossiblePos = GapStartTimes[possible_gapid]

    idxLegalPos = np.where(dur_a <= possible_gaplen)[0]
    legalPos = np.take(possiblePos, idxLegalPos)

    return idxLegalPos, legalPos, endTimesForPossiblePos

# 此处因为想取并行机器上的最先加工的时间，取成了最先决策的动作，不一定是时间最先的，所以会出现加工冲突的问题
def old_calLegalPos(dur_a, jobRdyTime_a, durMat, possiblePos, startTimesForMchOfa_p, opsIDsForMchOfa_p):#此处的possiblepos = np.where(jobRdyTime_a < startTimesForMchOfa_p)[0]
    # possiblePos：可能出现动作a比之早开始早结束的动作(也就是在此条流水线上a能够在某两个动作间隙完成)
    # PossiblePos：对应的开始时间
    startTimesOfPossiblePos = startTimesForMchOfa_p[possiblePos]
    # PossiblePos：对应的过程时间
    durOfPossiblePos = np.take(durMat, opsIDsForMchOfa_p[possiblePos])
    # 本阶段可能出现晚开始早结束的PossiblePos的前一动作结束时间--startTimesForMchOfa[possiblePos[0]-1] + np.take(durMat, [opsIDsForMchOfa[possiblePos[0]-1]])
    # PossiblePos的前一动作结束时间和工件就绪时间进行比较选择最大值---即为本动作的最早可能开始时间startTimeEarlst
    # 对于startTimeEarlstjob就绪而前一动作尚未结束记录上一动作的结束时间，上一动作如果结束则记录工件就绪时间

    endtime_a_p = startTimesForMchOfa_p + np.take(durMat, opsIDsForMchOfa_p)        #该阶段该流水线对应工序的结束时间

    temp_startTimeEarlstpossible = []
    for i in range(len(possiblePos)):
        if possiblePos[i] == 0:
            # startTimeEarlstpossible = 0
            temp_startTimeEarlstpossible.append(0)
        else:
            # startTimeEarlstpossible = endtime_a_p[possiblePos[i] - 1]
            temp_startTimeEarlstpossible.append(endtime_a_p[possiblePos[i] - 1])

    startTimeEarlstpossible = min(temp_startTimeEarlstpossible)



    # if possiblePos[0] != 0:
    #     # 如果该动作不是第一个动作-也就是他之前有别的动作，则工件不考虑自身就绪时间，可以开始的最早时间是之前动作的结束时间--此时的possiblePos[0]>=1
    #     startTimeEarlstpossible = startTimesForMchOfa_p[possiblePos[0] - 1] + np.take(durMat, [
    #         opsIDsForMchOfa_p[possiblePos[0] - 1]])
    # else:
    #     # 如果可能插入到某动作之前，则判断该动作前是否有动作，如果没有别的动作，由前情可知本动作的开始时间startTimesForMchOfa_p>jobRdyTime_a
    #     # 如果该动作是第一个动作-也就是他之前没有别的动作，则不考虑工件自身就绪时间情况下，可以开始的最早时间是0（也就是a想想插入到[0-startTimesForMchOfa_p]时间段之间）
    #     startTimeEarlstpossible = 0


    # print("here:",possiblePos[0] ,startTimeEarlstpossible,jobRdyTime_a)
    # if possiblePos[0] == 0:
    #     # 如果可能插入到某动作之前，则判断该动作前是否有动作，如果没有别的动作，由前情可知本动作的开始时间startTimesForMchOfa_p>jobRdyTime_a
    #     # 如果该动作是第一个动作-也就是他之前没有别的动作，则不考虑工件自身就绪时间情况下，可以开始的最早时间是0（也就是a想想插入到[0-startTimesForMchOfa_p]时间段之间）
    #     startTimeEarlstpossible = 0
    # else:
    #     # 如果该动作不是第一个动作-也就是他之前有别的动作，则工件不考虑自身就绪时间，可以开始的最早时间是之前动作的结束时间--此时的possiblePos[0]>=1
    #     startTimeEarlstpossible =  startTimesForMchOfa_p[possiblePos[0] - 1] + np.take(durMat, [opsIDsForMchOfa_p[possiblePos[0] - 1]])
    # 判断工件最早的开始时间
    startTimeEarlst = max(jobRdyTime_a,startTimeEarlstpossible)
    # 可能插入时间段的开始时间----间隙的开始时间
    endTimesForPossiblePos = np.append(startTimeEarlst, (startTimesOfPossiblePos + durOfPossiblePos))[:-1]  # end time for last ops don't care
    # startTimesOfPossiblePos为可能插入时间段的结束时间
    # possibleGaps代表两个的动作之间的间隔---也就是时间间隙的长度/时间差
    possibleGaps = startTimesOfPossiblePos - endTimesForPossiblePos
    # dur_a为a动作进行时间，如果小于时间差的话，则记录为合法插入位置索引idxLegalPos，并记录该时间差对应的合法位置legalPos
    idxLegalPos = np.where(dur_a <= possibleGaps)[0]
    legalPos = np.take(possiblePos, idxLegalPos)
    # print("gap:",possibleGaps,startTimesOfPossiblePos,endTimesForPossiblePos,possiblePos[0],startTimeEarlstpossible)

    print("可能插入的间隙大小/加工时间/允许插入/间隙开始时间", possibleGaps, dur_a,legalPos,endTimesForPossiblePos)
    print("/startTimeEarlst/jobRdyTime_a/startTimeEarlstpossible",startTimeEarlst,jobRdyTime_a,startTimeEarlstpossible)
    return idxLegalPos, legalPos, endTimesForPossiblePos

def calMchRdyAndStartTimeOfa(a, durMat, startTimesForMchOfa, opsIDsForMchOfa, opIDsOn_paraOfa,n_p_a,jobRdyTime_a):
    # 计算action所处的阶段数和动作所用时间
    dur_a = np.take(durMat, a)
    # mch_a = np.take(mchMat, a) - 1
    # cal mchRdyTime_a
    flag = False

    # # 动作所处阶段的开始时间行
    # startTimesForMchOfa = mchsStartTimes[mch_a]
    # # 动作所处阶段操作id行
    # opsIDsForMchOfa = opIDsOnMchs[mch_a]
    # # 动作所处阶段对应的流水线号行
    # opIDsOn_paraOfa =opIDsOn_para[mch_a]
    # 计算出每条流水线对于a的机器就绪时间
    mchRdyTimeOfa = calMchRdyTimeOfa(n_p_a=n_p_a, durMat=durMat, opIDsOn_paraOfa=opIDsOn_paraOfa,
                                        opsIDsForMchOfa=opsIDsForMchOfa, startTimesForMchOfa=startTimesForMchOfa)
    mchRdyTimeOfa = np.array(mchRdyTimeOfa)

    # 计算开始时间及可能插入与否
    # 以下是用来记录a在每条流水线的开始时间和四个参数行更新情况，最后选出其中starttime_a最小的对应参数进行更新
    startTime_a_temp = []
    startTimesForMchOfa_temp = []
    opsIDsForMchOfa_temp = []
    opIDsOn_paraOfa_temp = []
    flag_temp = []
    # 按照流水线计算可能插入的位置序列
    for p_index in range(n_p_a):
        # 以下变量是为了记录不同流水线修改的临时变量，深拷贝，以防修改原数据，
        # 要全部流水线计算完成修改原始数据startTimesForMchOfa，opsIDsForMchOfa，opIDsOn_paraOfa
        # 动作所处阶段的开始时间行
        startTimesForMchOfa_temp_p = startTimesForMchOfa.copy()
        # 动作所处阶段操作id行
        opsIDsForMchOfa_temp_p = opsIDsForMchOfa.copy()
        # 动作所处阶段对应的流水线号
        opIDsOn_paraOfa_temp_p = opIDsOn_paraOfa.copy()

        # 把对应的startTimesForMchOfa, opsIDsForMchOfa按照流水线都提取出来在进行计算

        startTimesForMchOfa_p = startTimesForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
        opsIDsForMchOfa_p = opsIDsForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
        # tempindex = [index for index,value in enumerate(opIDsOn_paraOfa) if value==p_index]
        # startTimesForMchOfa_p = startTimesForMchOfa[tempindex]
        # opsIDsForMchOfa_p = opsIDsForMchOfa[tempindex]

        possiblePos = np.where(jobRdyTime_a < startTimesForMchOfa_p)[0]
        # possiblePos代表本条流水线上能够实现插入a的位置
        if len(possiblePos) == 0:
            # 如果本条流水线没有可能插入的地方--则starttime设置为-工件和机器就绪时间大的那个,并且修改对应的参数矩阵
            # 开始的位置
            d = np.where(startTimesForMchOfa == -configs.high)
            b = d[0]
            c = d[0][0]
            index = np.where(startTimesForMchOfa == -configs.high)[0][0]
            # 找到本流水线的机器就绪时间
            mchRdyTime_a = mchRdyTimeOfa[p_index]
            # a的开始时间为工件和机器就绪时间大的那个
            startTime_a = max(jobRdyTime_a, mchRdyTime_a)
            # 更新startTimesForMchOfa的开始时间
            startTimesForMchOfa_temp_p[index] = startTime_a
            # 更新opsIDsForMchOfa的操作序列
            opsIDsForMchOfa_temp_p[index] = a
            # 更新动作a对应的流水线号码-本次流水线
            opIDsOn_paraOfa_temp_p[index] = p_index
        else:
            # 如果本条流水线可能可以插入，则判断插入的合法性
            # 此处的参数：possiblePos为本条流水线上可能的插入位置（此位置为jobRdyTime_a < startTimesForMchOfa_p），
            # startTimesForMchOfa_p为本阶段本流水线上的开始时间，opsIDsForMchOfa_p为本阶段本流水线上的操作序列
            idxLegalPos, legalPos, endTimesForPossiblePos = calLegalPos(dur_a, jobRdyTime_a, durMat, possiblePos,
                                                                        startTimesForMchOfa_p,opsIDsForMchOfa_p)
            # print('legalPos:', legalPos)
            if len(legalPos) == 0:
                # 对于本条流水线，如果本次动作插不到两个动作之间，则直接放到最后
                index = np.where(startTimesForMchOfa == -configs.high)[0][0]
                # 本次机器就绪时间
                mchRdyTime_a = mchRdyTimeOfa[p_index]
                startTime_a = max(jobRdyTime_a, mchRdyTime_a)
                # 更新startTimesForMchOfa的开始时间
                startTimesForMchOfa_temp_p[index] = startTime_a
                # 更新opsIDsForMchOfa的操作序列
                opsIDsForMchOfa_temp_p[index] = a
                # 更新动作a对应的流水线号码
                opIDsOn_paraOfa_temp_p[index] = p_index
            else:
                # 如果本次动作可以插到两个动作之间
                # 首先更新flag--代表动作插入
                # print("可能插入成功，动作/流水线:",a,p_index)
                flag = True
                # 最早的合法插入位置索引
                earlstIdx = idxLegalPos[0]
                # 最早的合法插入位置
                earlstPos = legalPos[0]
                # 时间间隙的开始时刻--如果是第一个动作的话，该变量代表max(0,jobreadytime)
                startTime_a = endTimesForPossiblePos[earlstIdx]
                # 插入开始时间，如果在两动作间隙可以完成动作a，则把a的操作id放到两动作之间
                startTimesForMchOfa_temp_p[:] = np.insert(startTimesForMchOfa, earlstPos, startTime_a)[:-1]
                opsIDsForMchOfa_temp_p[:] = np.insert(opsIDsForMchOfa, earlstPos, a)[:-1]
                opIDsOn_paraOfa_temp_p[:] = np.insert(opIDsOn_paraOfa, earlstPos, p_index)[:-1]
        # 每条流水线记录插入a的情况
        startTime_a_temp.append(startTime_a)
        startTimesForMchOfa_temp.append(startTimesForMchOfa_temp_p.copy())
        opsIDsForMchOfa_temp.append(opsIDsForMchOfa_temp_p.copy())
        opIDsOn_paraOfa_temp.append(opIDsOn_paraOfa_temp_p.copy())
        flag_temp.append(flag)
    # 比较多条流水线中最小开始时间
    startTime_a = min(startTime_a_temp)
    startTime_a_temp = np.array(startTime_a_temp)
    # index = np.where(startTime_a_temp == startTime_a)
    # index = index[0][0]
    # 根据startTime_a索引修改原始参数数据
    startTimesForMchOfa[:] = startTimesForMchOfa_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    opsIDsForMchOfa[:] = opsIDsForMchOfa_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    opIDsOn_paraOfa[:] = opIDsOn_paraOfa_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    flag = flag_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    # print("最终结果，动作开始时间/flag:", startTime_a,flag)
    return startTime_a,flag


if __name__ == "__main__":
    from JSSP_Env import SJSSP
    from uniform_instance_gen import uni_instance_gen
    import time

    n_j = 25
    n_m = 5
    # n_p = random.sample([i for i in range(1, 10)], n_m)
    # # 先设置成全4，代表每个阶段并行机的个数--特殊的并行机制，每个阶段都一致
    # n_p = [2,2,3]  #(**)
    # n_p = [4,4,4]
    n_p = [2]*n_m
    low = 40
    high = 45
    SEED = 10
    np.random.seed(SEED)
    env = SJSSP(n_j=n_j, n_m=n_m,n_p=n_p)   #(**)

    '''arr = np.ones(3)
    idces = np.where(arr == -1)
    print(len(idces[0]))'''

    # rollout env random action
    t1 = time.time()
    data = uni_instance_gen(n_j=n_j, n_m=n_m, low=low, high=high)
    # print('Dur')
    # print(data[0])
    # print('Mach')
    # print(data[-1])
    # print()

    # start time of operations on machines
    # print('data[0].transpose()---------',data[0].transpose())
    # mchsStartTimes = -configs.high * np.ones_like(data[0].transpose(), dtype=np.int32)
    # Ops ID on machines
    # opIDsOnMchs = -n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
    # opIDsOn_para = -max(n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)   #记录操作的并行线id(**)

    # random rollout to test
    # count = 0
    _, _, omega, mask = env.reset(data)
    rewards = []
    flags = []
    # ts = []
    while True:
        # 此处是ppo中copy过来的动作选择
        # policy_old做环境交互，生成数据
        # pi可能为动作的概率值，_是评论家计算advantage所用的b值
        # pi, _ = ppo.policy_old(x=fea_tensor_envs[i],
        #                        graph_pool=g_pool_step,
        #                        padded_nei=None,
        #                        adj=adj_tensor_envs[i],
        #                        candidate=candidate_tensor_envs[i].unsqueeze(0),
        #                        mask=mask_tensor_envs[i].unsqueeze(0))
        # action, a_idx = select_action(pi, candidate_envs[i], memories[i])

        # 此处的a是随机选择
        action = np.random.choice(omega[np.where(mask == 0)])
        print("当前动作：",action)

        # d=np.take(data[-1], action)
        mch_a = np.take(data[-1], action) - 1
        # 找到本动作所处阶段的流水线数目
        n_p_a = n_p[mch_a]
        # print(mch_a)
        # print('action:', action)
        # t3 = time.time()
        adj, _, reward, done, omega, mask = env.step(action)
        # t4 = time.time()
        # ts.append(t4 - t3)
        # jobRdyTime_a, mchRdyTime_a = calJobAndMchRdyTimeOfa(a=action, mchMat=data[-1], durMat=data[0], mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs)
        # print('mchRdyTime_a:', mchRdyTime_a)

        # startTime_a, flag = permissibleLeftShift(a=action, durMat=env.dur, mchMat=env.m,
        #                                          mchsStartTimes=env.mchsStartTimes, opIDsOnMchs=env.opIDsOnMchs,
        #                                          opIDsOn_para=env.opIDsOn_para, n_p=n_p_a)
        #
        # startTime_a, flag = permissibleLeftShift(a=action, durMat=data[0].astype(np.single), mchMat=data[-1],
        #                                            mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,opIDsOn_para=opIDsOn_para,n_p=n_p_a)
        # flags.append(flag)

        # print('startTime_a:', startTime_a)
        # print('mchsStartTimes\n', mchsStartTimes)
        # print('NOOOOOOOOOOOOO' if not np.array_equal(env.mchsStartTimes, mchsStartTimes) else '\n')
        #我的注释掉了
        # print('opIDsOnMchs\n', opIDsOnMchs)
        # print('LBs\n', env.LBs)

        rewards.append(reward)
        # print('ET after action:\n', env.LBs)
        # print()

        if env.done():
            print('opIDsOnMchs\n', env.opIDsOnMchs)
            # print('LBs\n', env.LBs)
            break
    t2 = time.time()

    # print(sum(ts))
    # print(np.sum(opIDsOnMchs // n_m, axis=1))
    # print(np.where(mchsStartTimes == mchsStartTimes.max()))
    # print(opIDsOnMchs[np.where(mchsStartTimes == mchsStartTimes.max())])
    # print(mchsStartTimes.max() + np.take(data[0], opIDsOnMchs[np.where(mchsStartTimes == mchsStartTimes.max())]))
    # np.save('sol', opIDsOnMchs // n_m)
    # np.save('jobSequence', opIDsOnMchs)
    # np.save('testData', data)
    # print(mchsStartTimes)
    durAlongMchs = np.take(data[0], env.opIDsOnMchs)
    mchsEndTimes = env.mchsStartTimes + durAlongMchs
    print('mchsStartTimes\n',env.mchsStartTimes)
    print('mchsEndTimes\n',mchsEndTimes)
    print('opIDsOnMchs\n',env.opIDsOnMchs)
    print('opIDsOn_para\n', env.opIDsOn_para)
    print("历时",t2 - t1)
    print('Cmax:',mchsEndTimes.max())



    # print('processnum\n',env.number_of_process)
    # print(env.adj)

    # print(sum(flags))
    # data = np.load('data.npy')

    # print(len(np.where(np.array(rewards) == 0)[0]))
    # print(rewards)

    # 利用结果画出甘特图
    plotgant.figdata4SP(env.opIDsOnMchs, env.mchsStartTimes, mchsEndTimes, env.opIDsOn_para, n_j, n_m, n_p)
