# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2023/5/25 13:21     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : 2222.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :用来自己实现permissibleLeftShift函数
# 自己尝试写的---初始数据和结束条件只要达到与原来一致即可，主要放在修改以下此行代码上
# startTime_a, flag = permissibleLeftShift(a=action, durMat=data[0].astype(np.single), mchMat=data[-1], mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,opIDsOn_para=opIDsOn_para,mchsStartTimes_para=mchsStartTimes_para)
import random
import numpy as np

# 此为加上并行线之后的代码和注释

def permissibleLeftShift(a, durMat, mchMat, mchsStartTimes, opIDsOnMchs, opIDsOn_para,n_p):
    # a为动作序列号，durMat, mchMat为对应动作所需的时间和阶段号， opIDsOn_para为动作的流水线id
    # mchsStartTimes为动作对应的开始时间，opIDsOnMchs为动作的序列（在某一固定阶段，同一流水线的动作序列按开始先后先后进行插入）,
    #
    # 计算工件就绪时间
    jobRdyTime_a = calJobRdyTimeOfa(a, durMat, mchMat, mchsStartTimes, opIDsOnMchs)
    # 计算机器就绪时间及此动作开始时间和是否插入间隙的标志,同时更新参数矩阵
    startTime_a,flag = calMchRdyAndStartTimeOfa(a, mchMat, durMat, mchsStartTimes, opIDsOnMchs, opIDsOn_para,n_p,jobRdyTime_a)
    return startTime_a,flag

def calJobRdyTimeOfa(a, durMat, mchMat, mchsStartTimes, opIDsOnMchs):
    # cal jobRdyTime_a----计算工件当前动作就绪时间--也就是什么是时候可以开始此动作
    # 如果a是不某工件的第一道工序，则计算a所处的工序id
    jobPredecessor = a - 1 if a % mchMat.shape[1] != 0 else None
    if jobPredecessor is not None:
        # 如果不是第一阶段，则计算工件前一阶段所需dur和前一阶段数
        durJobPredecessor = np.take(durMat, jobPredecessor)
        mchJobPredecessor = np.take(mchMat, jobPredecessor) - 1

        jobRdyTime_a = (mchsStartTimes[mchJobPredecessor][
                            np.where(opIDsOnMchs[mchJobPredecessor] == jobPredecessor)] + durJobPredecessor).item()
    else:
        jobRdyTime_a = 0
    return jobRdyTime_a

def calMchRdyTimeOfa(n_p, durMat,opIDsOn_paraOfa,opsIDsForMchOfa, startTimesForMchOfa):
    # 动作所处阶段的开始时间行-startTimesForMchOfa
    # 动作所处阶段操作id行-opsIDsForMchOfa
    # 动作所处阶段对应的流水线号-opIDsOn_paraOfa
    mchRdyTimeOfa =[]
    for p_index in range(n_p):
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
            # 如果当前流水线没有操作，机器就绪时间为0，且流水线号为当前p
            mchRdyTime_a = 0
        else:
            # 如果此阶段(mch_a阶段)opIDsOnMchs有操作队列(已有工件该阶段在等待机器)，则计算流水线上最新的动作及结束时间
            # 某阶段中某条流水线的操作序列opIDsOnMchPIndex
            opIDsOnMchPIndex = opsIDsForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
            # 某阶段中某条流水线的操作序列的startTimesForMchOfa
            startTimesMchPIndex = startTimesForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
            # 本条流水线的最新操作
            mchPredecessor = opIDsOnMchPIndex[-1]
            # 取出最近等待操作dur时间
            durMchPredecessor = np.take(durMat, mchPredecessor)
            # 加上该阶段机器的等待开始时间  得到机器就绪时间
            mchRdyTime_a = (startTimesMchPIndex[-1] + durMchPredecessor).item()
        # 此时的mchRdyTime_a_p是1*p的行向量，代表所有流水线对于a的就绪时间，且该变量的index代表了流水线号
        mchRdyTimeOfa.append(mchRdyTime_a)
    return mchRdyTimeOfa

def calLegalPos(dur_a, jobRdyTime_a, durMat, possiblePos, startTimesForMchOfa_p, opsIDsForMchOfa_p):
    # possiblePos：可能出现动作a比之晚开始早结束的动作(也就是工件就绪了，之前的已有动作也开始了，不包含0时刻的动作)（可能存在工件此动作a的完成时间比已有动作b的完成时间要小的情况--a晚开始早结束）
    # 可能出现晚开始早结束的PossiblePos：对应的开始时间
    startTimesOfPossiblePos = startTimesForMchOfa_p[possiblePos]
    # 可能出现晚开始早结束的PossiblePos：对应的过程时间
    durOfPossiblePos = np.take(durMat, opsIDsForMchOfa_p[possiblePos])
    # 本阶段可能出现晚开始早结束的PossiblePos的前一动作结束时间--startTimesForMchOfa[possiblePos[0]-1] + np.take(durMat, [opsIDsForMchOfa[possiblePos[0]-1]])
    # PossiblePos的前一动作结束时间和工件就绪时间进行比较选择最大值---即为本动作的最早可能开始时间startTimeEarlst
    # 对于startTimeEarlstjob就绪而前一动作尚未结束记录上一动作的结束时间，上一动作如果结束则记录工件就绪时间
    if (possiblePos[0] - 1)<0:
        # 如果可能插入到某动作之前，则判断该动作前是否有动作
        # 如果该动作是第一个动作-也就是他之前没有别的动作，则工件不考虑自身就绪时间，可以开始的最早时间是0
        startTimeEarlstpossible = 0
    else:
        # 如果该动作不是第一个动作-也就是他之前有别的动作，则工件不考虑自身就绪时间，可以开始的最早时间是之前动作的结束时间
        startTimeEarlstpossible =  startTimesForMchOfa_p[possiblePos[0] - 1] + np.take(durMat, [opsIDsForMchOfa_p[possiblePos[0] - 1]])
    startTimeEarlst = max(jobRdyTime_a,startTimeEarlstpossible)
    # 最早开始时间，可能晚开始早结束的PossiblePos的结束时间（不包含最后一个）
    endTimesForPossiblePos = np.append(startTimeEarlst, (startTimesOfPossiblePos + durOfPossiblePos))[:-1]  # end time for last ops don't care
    # startTimesOfPossiblePos为可能出现晚开始早结束的PossiblePos：对应开始时间，上一动作结束时间
    # possibleGaps代表两个的动作之间的间隔，之后判断dur_a若可以在此间隔中则可把本次动作插到两者之间
    possibleGaps = startTimesOfPossiblePos - endTimesForPossiblePos
    # dur_a为a动作进行时间，如果小于时间差的话，则记录为idxLegalPos，并记录该时间差对应的legalPos
    idxLegalPos = np.where(dur_a <= possibleGaps)[0]
    legalPos = np.take(possiblePos, idxLegalPos)
    return idxLegalPos, legalPos, endTimesForPossiblePos

def calMchRdyAndStartTimeOfa(a, mchMat, durMat, mchsStartTimes, opIDsOnMchs, opIDsOn_para,n_p,jobRdyTime_a):
    # 计算action所处的阶段数和动作所用时间
    dur_a = np.take(durMat, a)
    mch_a = np.take(mchMat, a) - 1
    # cal mchRdyTime_a
    flag = False

    # 动作所处阶段的开始时间行
    startTimesForMchOfa = mchsStartTimes[mch_a]
    # 动作所处阶段操作id行
    opsIDsForMchOfa = opIDsOnMchs[mch_a]
    # 动作所处阶段对应的流水线号
    opIDsOn_paraOfa =opIDsOn_para[mch_a]
    # 计算出每条流水线对于a的机器就绪时间
    mchRdyTimeOfa = calMchRdyTimeOfa(n_p=n_p, durMat=durMat, opIDsOn_paraOfa=opIDsOn_paraOfa,
                                        opsIDsForMchOfa=opsIDsForMchOfa, startTimesForMchOfa=startTimesForMchOfa)
    mchRdyTimeOfa = np.array(mchRdyTimeOfa)

    # 计算开始时间及可能插入与否

    startTime_a_temp = []
    startTimesForMchOfa_temp = []
    opsIDsForMchOfa_temp = []
    opIDsOn_paraOfa_temp = []
    flag_temp = []
    # 按照流水线计算可能插入的位置序列
    for p_index in range(n_p):
        # 以下变量是为了记录不同流水线修改的临时变量，要全部流水线计算完成修改原始数据startTimesForMchOfa，opsIDsForMchOfa，opIDsOn_paraOfa
        # 动作所处阶段的开始时间行
        startTimesForMchOfa_temp_p = startTimesForMchOfa.copy()
        # 动作所处阶段操作id行
        opsIDsForMchOfa_temp_p = opsIDsForMchOfa.copy()
        # 动作所处阶段对应的流水线号
        opIDsOn_paraOfa_temp_p = opIDsOn_paraOfa.copy()

        # 把对应的startTimesForMchOfa, opsIDsForMchOfa都提取出来在进行计算
        startTimesForMchOfa_p = startTimesForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
        opsIDsForMchOfa_p = opsIDsForMchOfa[np.where(opIDsOn_paraOfa == p_index)]
        possiblePos = np.where(jobRdyTime_a < startTimesForMchOfa_p)[0]
        if len(possiblePos) == 0:
            # 如果本条流水线没有可能插入的地方--则starttime设置为-工件和机器就绪时间大的那个,并且修改对应的参数矩阵
            # 开始的位置
            index = np.where(startTimesForMchOfa == -99)[0][0]
            # 找到该动作中机器和工件的最大就绪时间
            # 找到机器就绪时间最小的那个
            mchRdyTime_a = mchRdyTimeOfa[p_index]
            # a的开始时间为工件和机器就绪时间大的那个
            startTime_a = max(jobRdyTime_a, mchRdyTime_a)
            # 更新startTimesForMchOfa的开始时间
            startTimesForMchOfa_temp_p[index] = startTime_a
            # 更新opsIDsForMchOfa的操作序列
            opsIDsForMchOfa_temp_p[index] = a
            # 更新动作a对应的流水线号码--对应最小等待时间的索引为选择的线程，有多个等待时间一致的线程选择索引较小，也就是靠前的线程
            # p_index = np.where(mchRdyTimeOfa == mchRdyTime_a)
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
                index = np.where(startTimesForMchOfa == -99)[0][0]
                mchRdyTime_a = mchRdyTimeOfa[p_index]
                # a的开始时间为工件和机器就绪时间大的那个
                startTime_a = max(jobRdyTime_a, mchRdyTime_a)
                # 更新startTimesForMchOfa的开始时间
                startTimesForMchOfa_temp_p[index] = startTime_a
                # 更新opsIDsForMchOfa的操作序列
                opsIDsForMchOfa_temp_p[index] = a
                # 更新动作a对应的流水线号码
                opIDsOn_paraOfa_temp_p[index] = p_index
            else:
                # 如果本次动作可以插到两个动作之间
                flag = True
                earlstIdx = idxLegalPos[0]
                # print('idxLegalPos:', idxLegalPos)
                earlstPos = legalPos[0]
                startTime_a = endTimesForPossiblePos[earlstIdx]
                # print('endTimesForPossiblePos:', endTimesForPossiblePos)
                # 插入开始时间，如果在两动作间隙可以完成动作a，则把a的操作id放到两动作之间
                startTimesForMchOfa_temp_p[:] = np.insert(startTimesForMchOfa, earlstPos, startTime_a)[:-1]
                opsIDsForMchOfa_temp_p[:] = np.insert(opsIDsForMchOfa, earlstPos, a)[:-1]
                opIDsOn_paraOfa_temp_p[:] = np.insert(opIDsOn_paraOfa, earlstPos, p_index)[:-1]
        startTime_a_temp.append(startTime_a)
        startTimesForMchOfa_temp.append(startTimesForMchOfa_temp_p.copy())
        opsIDsForMchOfa_temp.append(opsIDsForMchOfa_temp_p.copy())
        opIDsOn_paraOfa_temp.append(opIDsOn_paraOfa_temp_p.copy())
        flag_temp.append(flag)
    startTime_a = min(startTime_a_temp)
    startTime_a_temp = np.array(startTime_a_temp)
    index = np.where(startTime_a_temp == startTime_a)
    index = index[0][0]
    # 修改原始数据
    startTimesForMchOfa[:] = startTimesForMchOfa_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    opsIDsForMchOfa[:] = opsIDsForMchOfa_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    opIDsOn_paraOfa[:] = opIDsOn_paraOfa_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    flag = flag_temp[np.where(startTime_a_temp == startTime_a)[0][0]]
    return startTime_a,flag

def main():
    n_j = 6
    n_m = 3
    # n_p = random.sample([i for i in range(1, 10)], n_m)
    n_p = [4, 4, 4]  # 先设置成全4，代表每个阶段并行机的个数--特殊的并行机制，每个阶段都一致

    durmat = [[10, 16, 65], [29, 90, 94], [30, 9, 74], [1, 41, 37], [17, 12, 55], [89, 63, 34]]
    mchMat = [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]]
    data = (np.array(durmat), np.array(mchMat))

    rewards = []
    flags = []
    # 对应操作的开始时间
    mchsStartTimes = -99 * np.ones_like(data[0].transpose(), dtype=np.int32)
    # Ops ID on machines
    # 每个阶段的操作id序列
    opIDsOnMchs = -n_j * np.ones_like(data[0].transpose(), dtype=np.int32)
    # 对应操作的流水线的id
    opIDsOn_para = -max(n_p) * np.ones_like(data[0].transpose(), dtype=np.int32)
    # 暂时用此来替代随机产生成的动作id
    action_random = [0, 12, 3, 9, 15, 16, 17, 10, 4, 13, 5, 1, 6, 14, 7, 2, 11, 8]
    # i用来控制结束条件
    i = 0
    while (i < 18):
        action = action_random[i]  # 按照原来生成的动作序列
        i = i + 1  # 更新i
        mch_a = np.take(mchMat, action) - 1  # 找到所处阶段
        n_p_a = n_p[mch_a]  # 找到该阶段有几条并行线
        print('aaaa', action, mch_a, n_p_a)
        startTime_a, flag = permissibleLeftShift(a=action, durMat=data[0].astype(np.single), mchMat=data[-1],
                                                 mchsStartTimes=mchsStartTimes, opIDsOnMchs=opIDsOnMchs,
                                                 opIDsOn_para=opIDsOn_para, n_p=n_p_a)
        flags.append(flag)

    print()

    durAlongMchs = np.take(data[0], opIDsOnMchs)
    mchsEndTimes = mchsStartTimes + durAlongMchs
    print('mchsStartTimes\n', mchsStartTimes)
    print('mchsEndTimes\n', mchsEndTimes)
    print('opIDsOnMchs\n', opIDsOnMchs)
    print('opIDsOn_para\n', opIDsOn_para)


if __name__ == "__main__":
    main()