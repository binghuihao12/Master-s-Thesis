# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2022/11/25 9:31     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : 1111.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :测试不懂得的py知识

# #(**)代表0510保存云盘之后修改的地方

# import numpy as np

# #SJJSP中的self.first_col
# first_col = np.arange(start=0, stop=200*50, step=1)
# print(first_col)
# first_col=first_col.reshape(50, -1)
# print(first_col)
# print(first_col.shape)
# first_col=first_col[:, 0]
# print(first_col)
# print(first_col.shape)


# #calEndTimeLB中的val = arr.shape[axis] - np.flip(mask, axis=axis).argmax(axis=axis) - 1
# arr=np.array([[1,0],[3,5]])
# mask= arr != 0
# axis=1
# val = arr.shape[axis]
# print(val)
# val1 = np.flip(mask, axis=axis)
# print(val1)
# val1 = np.flip(mask, axis=axis).argmax(axis=axis)
# print(val1)
#
#
# val = arr.shape[axis] - np.flip(mask, axis=axis).argmax(axis=axis) - 1
# print(val)

# print('---------------')
# A = np.arange(8).reshape((2,2,2))
# print("A",A)
# print("np.flip(A)")
# print(np.flip(A))
# print("np.flip(A,0)")
# print(np.flip(A,0))
# print("np.flip(A,1)")
# print(np.flip(A,1))
# print("np.flip(A,(0,2))")
# print(np.flip(A, (0, 2)))

#
# #测试gym
# import gym
# env = gym.make('CartPole-v0')
# env.reset()
# for _ in range(1000):
#     env.render()
#     env.step(env.action_space.sample()) # take a random action


#查看npy文件
#导入所需的包
# import numpy as np
#
# #导入npy文件路径位置
# test = np.load('./DataGen/generatedData6_6_Seed200.npy')
#
# print(test)
# print(test.shape)
# print(type(test))

#torch.manual_seed()：每次执行设有相同seed值的torch.manual_seed()语句后，
# 各随机函数生成的结果都能和上一次执行torch.manual_seed()语句后生成的结果相同。

# torch.manual_seed()为CPU设置随机数种子，torch.cuda.manual_seed()为GPU设置随机数种子，
# torch.cuda.manual_seed_all()为所有的GPU设置随机数种子，random.seed()为random模块的随机数种子。
# import torch
#
# print('此时的随机生成不一致')
# print(torch.randn(1, 2))
# print(torch.randn(1, 2))
#
# print('单独一次运行该函数，随机生成不一致')
# torch.manual_seed(0)
# print(torch.randn(1, 2))
# print(torch.randn(1, 2))
#
# print('再次运行该函数，随机生成一致')
# torch.manual_seed(0)
# print(torch.randn(1, 2))
# print(torch.randn(1, 2))


#np.random.sample(x.shape)
# np.argsort(a, axis=-1)将a中的元素从小到大排列，提取其在排列前对应的index(索引)输出。
# import numpy as np
# x=np.array([1,4,3,-1,6,9])
# y=np.argsort(x)
# print('一维数组的排序结果：{}'.format(y))
# x=np.array([[1,4,3,-1,6,9],[1,2,3,6,5,4]])
# y=np.argsort(x,axis=1)
# print(y)
#
# import numpy as np
# #随机生成6*6的矩阵，然后返回按从小到大排列后的源数据index
# print(np.random.sample(6))
# a=np.random.sample((6,6))
# print(a)
# print(a.argsort(axis=1))
#
# print(np.eye(3,k=-1))
# print(np.eye(3,k=1))

# import numpy as np
# a=np.array([[1,2,3,4],[4,5,6,7],[8,9,0,1]])
# b=a.reshape(-1, 1) #改成一个列向量
# # print(b)
#
# c=np.random.randint(10,size=(3,2,6,4))
# print(c)
# print('--'*10)
# print(c[-1])
# print('--'*10)
# print(c[0])

# c=np.random.randint(3,size=(2,6,3))
# c=np.array([[51,11,12],[1,2,3],[4,5,6],[7,8,9],[0,10,20]])
# action=6
# e=np.take(c, action)    #默认按照行取第action个元素
# mch_a = np.take(c, action) - 1
# print()

#
# opIDsOnMchs=[[-6,-6,-6,-6,-6,-6],[-6,-6,-6,-6,-6,-6],[-6,-6,-6,-6,-6,-6]]
# mch_a=0
# print(np.where(opIDsOnMchs[mch_a] >= 0))
# print('55555555')
# print(np.where(opIDsOnMchs[mch_a] >= 0)[0])
# print(len(np.where(opIDsOnMchs[mch_a] >= 0)[0]))
#
# mchPredecessor = opIDsOnMchs[mch_a][np.where(opIDsOnMchs[mch_a] >= 0)][-1] if \
#     len(np.where(opIDsOnMchs[mch_a] >= 0)[0]) != 0 else None

# 画出甘特图
# print('---------------------------')
# best_se=[0,3,1,2,1,5,4,0,4,5,1,2,3,1,3,2,0,0,3,5,4,1,4,0
# ,5,1,5,3,0,2,5,2,3,2,4,4,0,0,0,0,0,0,0,0,1,0,0,0
# ,0,0,1,0,0,1,0,1,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0]
# best_pt=[[0,0,0,3,6,6,0,3,6,8,14,12,13,15,18,20,13,24
# ,24,12,18,20,25,28,23,23,24,29,31,25,29,30,30,41,33,38]
# ,[3,7,6,4,14,8,6,13,18,12,15,17,17,20,24,25,22,28
# ,27,21,25,23,33,31,24,26,29,30,41,30,32,39,33,42,38,42]]
# best_ma=[3,4,2,3,3,2,5,1,7,4,5,4,1,6,7,6,2,7,2,9,3,1,9,8
# ,1,4,5,5,5,1,3,2,6,5,1,4]
#
#
#
#
# task = list(best_ma)
# start = list(best_pt[0])
# finish = list(best_pt[1])
# resource = list(best_se[:36])
#
# import pandas as pd
#
# Resource = pd.Series(resource)
# Task = pd.Series(task)
# Start = pd.Series(start)
# Finish = pd.Series(finish)
#
# df = pd.DataFrame(list(zip(Task,Start,Finish,Resource)))
# df.columns = ['Task','Start','Finish','Resource']
# print(df)
#
#
# datetime = pd.Timestamp('20190627 19:00:00')
# for i in range(len(df)):
#
#     df['Start'].loc[i] = datetime + pd.Timedelta(minutes=df['Start'].loc[i])
#     df['Finish'].loc[i] = datetime + pd.Timedelta(minutes=df['Finish'].loc[i])
#
# df['Resource'] = df['Resource'].astype(str)
#
# df.head()
#
# from plotly.figure_factory import create_gantt
#
# fig = create_gantt(df,reverse_colors=True,show_colorbar=True,group_tasks = True)
# fig.show()
# print('---------------------------')


# n_j---工件数
# n_m---每个阶段并行的机器数/共有阶段数目--还没有加上并行机
# n_p---需要经历的工序数目---阶段数
# 原来可看作是一个阶段
# 如果mask数位


# 生成多维数组，代表线程
# import numpy as np
# a=[1,2,3]
# b=[4,5,6]
# c=[7,8,9]
#
# data=np.array([a,b,c,a,b,c])
# print(data)
# mchsStartTimes = -99 * np.ones_like(data.transpose(), dtype=np.int32)
# data1 = np.array([mchsStartTimes,mchsStartTimes,mchsStartTimes])
# print(data1)
# print(data1.shape)
# p = 6
# data2 = np.array([mchsStartTimes]*p)
# print(data2[1])
# print(data2.shape)
# print(data2.shape[0])

# a = np.append(10, 27)
# b = a[:-1]
# print(a)
# a='python'
# b=a[::-1]
# print(b) #nohtyp
# c=a[::-2]
# print(c) #nhy
# #从后往前数的话，最后一个位置为-1
# d=a[:-1]  #从位置0到位置-1之前的数
# print(d)  #pytho
# e=a[:-2]  #从位置0到位置-2之前的数
# print(e)  #pyth


def permissibleLeftShift(a, durMat, mchMat, mchsStartTimes, opIDsOnMchs):
    # 此处的a是动作，durmat是工序所需的时间，mchstarttimes是
    jobRdyTime_a, mchRdyTime_a = calJobAndMchRdyTimeOfa(a, mchMat, durMat, mchsStartTimes, opIDsOnMchs)
    dur_a = np.take(durMat, a)
    mch_a = np.take(mchMat, a) - 1
    startTimesForMchOfa = mchsStartTimes[mch_a]
    opsIDsForMchOfa = opIDsOnMchs[mch_a]
    flag = False

    possiblePos = np.where(jobRdyTime_a < startTimesForMchOfa)[0]
    # print('possiblePos:', possiblePos)
    if len(possiblePos) == 0:
        startTime_a = putInTheEnd(a, jobRdyTime_a, mchRdyTime_a, startTimesForMchOfa, opsIDsForMchOfa)
    else:
        idxLegalPos, legalPos, endTimesForPossiblePos = calLegalPos(dur_a, jobRdyTime_a, durMat, possiblePos, startTimesForMchOfa, opsIDsForMchOfa)
        # print('legalPos:', legalPos)
        if len(legalPos) == 0:
            startTime_a = putInTheEnd(a, jobRdyTime_a, mchRdyTime_a, startTimesForMchOfa, opsIDsForMchOfa)
        else:
            flag = True
            startTime_a = putInBetween(a, idxLegalPos, legalPos, endTimesForPossiblePos, startTimesForMchOfa, opsIDsForMchOfa)
    return startTime_a, flag


def putInTheEnd(a, jobRdyTime_a, mchRdyTime_a, startTimesForMchOfa, opsIDsForMchOfa):
    # index = first position of -config.high in startTimesForMchOfa
    # print('Yes!OK!')
    index = np.where(startTimesForMchOfa == -configs.high)[0][0]
    startTime_a = max(jobRdyTime_a, mchRdyTime_a)
    startTimesForMchOfa[index] = startTime_a
    opsIDsForMchOfa[index] = a
    return startTime_a


def calLegalPos(dur_a, jobRdyTime_a, durMat, possiblePos, startTimesForMchOfa, opsIDsForMchOfa):
    startTimesOfPossiblePos = startTimesForMchOfa[possiblePos]
    durOfPossiblePos = np.take(durMat, opsIDsForMchOfa[possiblePos])
    startTimeEarlst = max(jobRdyTime_a, startTimesForMchOfa[possiblePos[0]-1] + np.take(durMat, [opsIDsForMchOfa[possiblePos[0]-1]]))
    endTimesForPossiblePos = np.append(startTimeEarlst, (startTimesOfPossiblePos + durOfPossiblePos))[:-1]# end time for last ops don't care
    possibleGaps = startTimesOfPossiblePos - endTimesForPossiblePos
    idxLegalPos = np.where(dur_a <= possibleGaps)[0]
    legalPos = np.take(possiblePos, idxLegalPos)
    return idxLegalPos, legalPos, endTimesForPossiblePos


def putInBetween(a, idxLegalPos, legalPos, endTimesForPossiblePos, startTimesForMchOfa, opsIDsForMchOfa):
    earlstIdx = idxLegalPos[0]
    # print('idxLegalPos:', idxLegalPos)
    earlstPos = legalPos[0]
    startTime_a = endTimesForPossiblePos[earlstIdx]
    # print('endTimesForPossiblePos:', endTimesForPossiblePos)
    startTimesForMchOfa[:] = np.insert(startTimesForMchOfa, earlstPos, startTime_a)[:-1]
    opsIDsForMchOfa[:] = np.insert(opsIDsForMchOfa, earlstPos, a)[:-1]
    return startTime_a


def calJobAndMchRdyTimeOfa(a, mchMat, durMat, mchsStartTimes, opIDsOnMchs):
    mch_a = np.take(mchMat, a) - 1
    # cal jobRdyTime_a----计算工件当前动作就绪时间--也就是什么是时候可以开始此动作
    jobPredecessor = a - 1 if a % mchMat.shape[1] != 0 else None
    if jobPredecessor is not None:
        durJobPredecessor = np.take(durMat, jobPredecessor)
        mchJobPredecessor = np.take(mchMat, jobPredecessor) - 1
        jobRdyTime_a = (mchsStartTimes[mchJobPredecessor][np.where(opIDsOnMchs[mchJobPredecessor] == jobPredecessor)] + durJobPredecessor).item()
    else:
        jobRdyTime_a = 0
    # cal mchRdyTime_a
    mchPredecessor = opIDsOnMchs[mch_a][np.where(opIDsOnMchs[mch_a] >= 0)][-1] if len(np.where(opIDsOnMchs[mch_a] >= 0)[0]) != 0 else None
    if mchPredecessor is not None:
        durMchPredecessor = np.take(durMat, mchPredecessor)
        mchRdyTime_a = (mchsStartTimes[mch_a][np.where(mchsStartTimes[mch_a] >= 0)][-1] + durMchPredecessor).item()
    else:
        mchRdyTime_a = 0

    return jobRdyTime_a, mchRdyTime_a
import numpy as np
a =1
b = [0,1,1,2,3,4]
print(a not in b)
print(b.index(a))
b = np.array(b)
print(np.where(b==a))

# 生成一个1*n_m的行向量，代表每个阶段的机器数目
# 取值范围为每个阶段最大和最小的机器数目

import random
n_m = 3
list = random.sample([i for i in range(1, 10)], n_m)
print(list)

print("----------------")

# during = [[10,16,65,29],[90,94,30,9],[74,1,41,37],[17,12,55,89],[63,34,73,79],[50,52,55,78]]

during = [[10,16,65],[29,90,94],[30,9,74],[1,41,37],[17,12,55],[89,63,34]]
data = [during,[1,1,1]]
print(data)
print(during)
for item in during:
    templen = int(len(item) / 2)
    for j in range(templen):
        temp = item[j]
        item[j] = item[len(item)- 1 - j]
        item[len(item)- 1 - j] = temp

print(during)
print(data)

print("倒序改为正序")
n_m = 3
n_j = 6
n_p = [n_j,1,1]
opIDsOnMchs=[[3,12,6,0,15,9],[10,4,1,16,13,7],[11,5,2,17,8,14]]
mchsStartTimes=[[0,0,0,0,0,0],[20,61,151,167,230,242],[61,151,180,230,319,349]]
mchsEndTimes=[[40,10,30,50,0,20],[61,151,167,230,242,251],[62,180,190,319,349,366]]
opIDsOn_para=[[0,1,2,3,4,4],[0,0,0,0,0,0],[0,0,0,0,0,0]]

during = np.zeros((n_j,n_m))
waittime = np.zeros((n_j,n_m))
for i in range(n_j):  #工件
    for j in range(n_m):    #工序
        opid = 3*i+j
        nowrowindex,nowcolindex = np.where(np.array(opIDsOnMchs)==opid)
        nowrowindex, nowcolindex =nowrowindex[0],nowcolindex[0]
        # 加工时间为该工序对应的结束时间减去该工序的开始时间
        during[i][j] = mchsEndTimes[nowrowindex][nowcolindex] - mchsStartTimes[nowrowindex][nowcolindex]
        if j!=0:
            lastrowindex, lastcolindex = np.where(np.array(opIDsOnMchs) == opid-1)
            lastrowindex, lastcolindex =lastrowindex[0], lastcolindex[0]
            # 等待时间为该工序对应的开始时间-上一工序结束时间
            waittime[i][j] = mchsStartTimes[nowrowindex][nowcolindex] - mchsEndTimes[lastrowindex][lastcolindex]

print("during:",during)
print("wait:",waittime)

end2start = [abs(item-max(mchsEndTimes[-1])) for item in mchsEndTimes[-1]]
print("end2start:",end2start)

newstarttime =np.zeros((n_j,n_m))
for i in range(n_j):
    newstarttime[i][0] = end2start[i]
newendtime = np.zeros((n_j,n_m))
opids = np.zeros((n_j,n_m))
for i in range(n_j):
    for j in range(n_m):
        newendtime[i][j] = newstarttime[i][j] + during[i][n_m-1-j]
        if j<n_m-1:
            newstarttime[i][j+1] = newendtime[i][j] + waittime[i][n_m-1-j]


print("newstarttime:",newstarttime)
print("newendtime:",newendtime)