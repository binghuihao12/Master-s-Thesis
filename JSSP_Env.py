import random

import gym
import numpy as np
from gym.utils import EzPickle
from uniform_instance_gen import override
from updateEntTimeLB import calEndTimeLB
from Params import configs
from permissibleLS import permissibleLeftShift
# from per22 import permissibleLeftShift_l
from updateAdjMat import getActionNbghs

#创建一个jssp实例---强化学习中的环境
class SJSSP(gym.Env, EzPickle):
    def __init__(self,
                 n_j,
                 n_m,
                 n_p):
        EzPickle.__init__(self)

        self.step_count = 0
        self.number_of_jobs = n_j #工件数目-20
        self.number_of_machines = n_m  # 阶段数-10
        self.number_of_process = n_p          #并行线个数(**)
        self.number_of_tasks = self.number_of_jobs * self.number_of_machines #任务量--工件数*机器数-200
        # the task id for first column----对于每个工件需要进行第一个工序的id 假设n_j=20，n_m=10下式为-20*1-[0 10 20...190]
        self.first_col = np.arange(start=0, stop=self.number_of_tasks, step=1).reshape(self.number_of_jobs, -1)[:, 0] #生成一个n_j列，n_j*n_m行的矩阵，取出第一列
        # the task id for last column----对于每个工件需要进行最后一个工序的id 假设n_j=20，n_m=10下式为-20*1-[9 19 29...199]
        self.last_col = np.arange(start=0, stop=self.number_of_tasks, step=1).reshape(self.number_of_jobs, -1)[:, -1]  #取出task矩阵的最后一列
        self.getEndTimeLB = calEndTimeLB
        self.getNghbs = getActionNbghs

    def done(self):
        if len(self.partial_sol_sequeence) == self.number_of_tasks:
            return True
        return False

    @override
    def step(self, action):
        # action is a int 0 - 224 for 15x15 for example
        # redundant action makes no effect 冗余操作不起作用
        if action not in self.partial_sol_sequeence:

            # UPDATE BASIC INFO:
            row = action // self.number_of_machines
            col = action % self.number_of_machines
            self.step_count += 1
            self.finished_mark[row, col] = 1
            dur_a = self.dur[row, col]
            self.partial_sol_sequeence.append(action)

            # UPDATE STATE:
            # permissible left shift
            mch_a = np.take(self.m, action) - 1
            # 找到本动作所处阶段的流水线数目
            n_p_a = self.number_of_process[mch_a]  # 找到该阶段有几条并行线
            startTime_a, flag = permissibleLeftShift(a=action, durMat=self.dur, mchMat=self.m, mchsStartTimes=self.mchsStartTimes, opIDsOnMchs=self.opIDsOnMchs,
                                                     opIDsOn_para=self.opIDsOn_para,n_p = n_p_a)   #(**)
            self.flags.append(flag)
            # update omega or mask   ---都是n_j*1,omega记录的是当前工件进行到的工序数，mask记录的是工件的完成状态
            if action not in self.last_col:   #如果不是最后一道工序则该工件的工序数+1
                self.omega[action // self.number_of_machines] += 1
            else:                             #如果是最后一道工序，则mask为1，表示该工件已完成
                self.mask[action // self.number_of_machines] = 1

            self.temp1[row, col] = startTime_a + dur_a

            self.LBs = calEndTimeLB(self.temp1, self.dur_cp)

            # adj matrix
            ''
            precd, succd = self.getNghbs(action, self.opIDsOnMchs)
            self.adj[action] = 0
            self.adj[action, action] = 1
            if action not in self.first_col:
                self.adj[action, action - 1] = 1
            self.adj[action, precd] = 1
            self.adj[succd, action] = 1
            if flag and precd != action and succd != action:  # Remove the old arc when a new operation inserts between two operations
                self.adj[succd, precd] = 0

        # prepare for return
        fea = np.concatenate((self.LBs.reshape(-1, 1)/configs.et_normalize_coef,
                              self.finished_mark.reshape(-1, 1)), axis=1)
        # 此处更新的lbs代表某动作后，每个工件不考虑顺序的情况下直接加工的完工时间。
        # 此动作的影响在于，该动作的加工开始时间不一定为0，导致此处计算的最大完工时间与直接从0计算的最大完工时间相比，前者较大
        # 每次更新maxendtime和下一次的相比又相差了下一个动作的开始时间，或者说是动作的空隙等待时间，所以上次的LBs.max()总比当前的LBs.max()要小/相等
        # 最初的maxend是在各工件等待时间都为0的情况下直接计算完工时间，可以认定为最优情况(不考虑机器限制)。要做的是让结果与这个靠拢
        # (self.LBs.max() - self.max_endTime)可以粗略的理解为该动作导致的等待时间。等待时间应该越小越好，所以奖励设置为该值的负值
        # reward = - (self.LBs.max() - self.max_endTime)。 奖励基本上全是负值，负值较小惩罚小，负值较大惩罚大
        # 因为最初的状态是最优状态，往后是比烂，所以烂的越小越好
        reward = - (self.LBs.max() - self.max_endTime)
        # print("reward:", reward, self.LBs.max(), self.max_endTime)
        if reward == 0:
            reward = configs.rewardscale
            self.posRewards += reward           #
        if reward!=0:
            # print("不为0数据：",self.LBs.max(),self.max_endTime,reward)
            pass
        self.max_endTime = self.LBs.max()       #记录上一次的最优结束时间
        return self.adj, fea, reward, self.done(), self.omega, self.mask


    def prestep(self,action):
        # action is a int 0 - 224 for 15x15 for example
        # redundant action makes no effect 冗余操作不起作用
        if action not in self.partial_sol_sequeence:

            # UPDATE BASIC INFO:
            row = action // self.number_of_machines
            col = action % self.number_of_machines
            self.step_count += 1
            self.finished_mark[row, col] = 1
            dur_a = self.dur[row, col]
            self.partial_sol_sequeence.append(action)

            # UPDATE STATE:
            # permissible left shift
            mch_a = np.take(self.m, action) - 1
            # 找到本动作所处阶段的流水线数目
            n_p_a = self.number_of_process[mch_a]  # 找到该阶段有几条并行线

            # startTime_a, flag = permissibleLeftShift(a=action, durMat=self.dur, mchMat=self.m,
            #                                          mchsStartTimes=self.mchsStartTimes, opIDsOnMchs=self.opIDsOnMchs,
            #                                          opIDsOn_para=self.opIDsOn_para, n_p=n_p_a)  # (**)
            # 此处更新当前动作开始时间为0，且非插入---因为都是t时刻已经固定的动作
            flag = False
            startTime_a = 0

            self.flags.append(flag)
            # update omega or mask   ---都是n_j*1,omega记录的是当前工件进行到的工序数，mask记录的是工件的完成状态
            if action not in self.last_col:  # 如果不是最后一道工序则该工件的工序数+1
                self.omega[action // self.number_of_machines] += 1
            else:  # 如果是最后一道工序，则mask为1，表示该工件已完成
                self.mask[action // self.number_of_machines] = 1

            self.temp1[row, col] = startTime_a + dur_a

            self.LBs = calEndTimeLB(self.temp1, self.dur_cp)

            # adj matrix
            ''
            precd, succd = self.getNghbs(action, self.opIDsOnMchs)
            self.adj[action] = 0
            self.adj[action, action] = 1
            if action not in self.first_col:
                self.adj[action, action - 1] = 1
            self.adj[action, precd] = 1
            self.adj[succd, action] = 1
            if flag and precd != action and succd != action:  # Remove the old arc when a new operation inserts between two operations
                self.adj[succd, precd] = 0

        # prepare for return
        fea = np.concatenate((self.LBs.reshape(-1, 1) / configs.et_normalize_coef,
                              self.finished_mark.reshape(-1, 1)), axis=1)
        # 此处更新的lbs代表某动作后，每个工件不考虑顺序的情况下直接加工的完工时间。
        # 此动作的影响在于，该动作的加工开始时间不一定为0，导致此处计算的最大完工时间与直接从0计算的最大完工时间相比，前者较大
        # 每次更新maxendtime和下一次的相比又相差了下一个动作的开始时间，或者说是动作的空隙等待时间，所以上次的LBs.max()总比当前的LBs.max()要小/相等
        # 最初的maxend是在各工件等待时间都为0的情况下直接计算完工时间，可以认定为最优情况(不考虑机器限制)。要做的是让结果与这个靠拢
        # (self.LBs.max() - self.max_endTime)可以粗略的理解为该动作导致的等待时间。等待时间应该越小越好，所以奖励设置为该值的负值
        # reward = - (self.LBs.max() - self.max_endTime)。 奖励基本上全是负值，负值较小惩罚小，负值较大惩罚大
        # 因为最初的状态是最优状态，往后是比烂，所以烂的越小越好
        reward = - (self.LBs.max() - self.max_endTime)
        # print("reward:", reward, self.LBs.max(), self.max_endTime)
        if reward == 0:
            reward = configs.rewardscale
            self.posRewards += reward  #
        if reward != 0:
            # print("不为0数据：",self.LBs.max(),self.max_endTime,reward)
            pass
        self.max_endTime = self.LBs.max()  # 记录上一次的最优结束时间
        return self.adj, fea, reward, self.done(), self.omega, self.mask

    @override
    def prereset(self,flag_nochange,oldsolution):
        actionid_nochange = []
        m,n = oldsolution.opIDsOnMchs.shape

        for i in range(n):
            for j in range(m):
                old_m_index = m-1-j
                a = oldsolution.opIDsOnMchs[old_m_index][i]       #此处由于炼钢会把阶段号搞反，所以阶段对应的动作应该反着访问
                rowindex = a //m     #想取出动作对应的标志位
                colindex = a % m
                newcolindex = np.where(self.opIDsOnMchs[j]==-self.number_of_jobs)[0][0]     #旧动作插入新方案的列索引，行索引就是当前阶段数

                if flag_nochange[rowindex][colindex] == 1:
                    self.mchsStartTimes[j][newcolindex] = 0
                    self.opIDsOnMchs[j][newcolindex] = oldsolution.opIDsOnMchs[old_m_index][i]
                    self.opIDsOn_para[j][newcolindex] = oldsolution.opIDsOn_para[old_m_index][i]
                    actionid_nochange.append(a)
                    adj, fea, reward, done, candidate, mask = SJSSP.prestep(self, a)

                elif flag_nochange[rowindex][colindex]  == 2:
                    self.mchsStartTimes[j][newcolindex] = 0
                    self.opIDsOnMchs[j][newcolindex] = oldsolution.opIDsOnMchs[old_m_index][i]
                    self.opIDsOn_para[j][newcolindex] = oldsolution.opIDsOn_para[old_m_index][i]
                    actionid_nochange.append(a)
                    adj, fea, reward, done, candidate, mask = SJSSP.prestep(self, a)

        # for item in actionid_nochange:
        #     adj, fea, reward, done, candidate, mask = SJSSP.prestep(self,item)

        return self.adj, fea, self.omega, self.mask

    @override
    def reset(self, data):

        self.step_count = 0
        #因为是批量单独循环，所以data为2*20*10，而不是100*2*20*10
        self.m = data[-1]   #取出机器序列，data[-1]*20*10
        self.dur = data[0].astype(np.single)   #取出时间序列并转化为浮点数，data[0]*20*10。转化为浮点数：.astype(np.single)
        self.dur_cp = np.copy(self.dur)       #时间副本-data[0]*20*10
        # record action history
        self.partial_sol_sequeence = []
        self.flags = []
        self.posRewards = 0

        # initialize adj matrix  初始化
        conj_nei_up_stream = np.eye(self.number_of_tasks, k=-1, dtype=np.single)  #副对角阵,主下那个,工件数*工序数
        conj_nei_low_stream = np.eye(self.number_of_tasks, k=1, dtype=np.single)  #副对角阵，主上那个
        # first column does not have upper stream conj_nei
        conj_nei_up_stream[self.first_col] = 0
        # last column does not have lower stream conj_nei
        conj_nei_low_stream[self.last_col] = 0
        self_as_nei = np.eye(self.number_of_tasks, dtype=np.single)
        self.adj = self_as_nei + conj_nei_up_stream

        # initialize features初始化特征
        self.LBs = np.cumsum(self.dur, axis=1, dtype=np.single)   #工序时间 1*20*10 --计算各元素的行累加值---代表了一个工件每道工序做完多长时间
        self.initQuality = self.LBs.max() if not configs.init_quality_flag else 0  # 1*1 如果是初始状态则返回工件最长时间
        self.max_endTime = self.initQuality  #单纯做一个工件所需要的最长时间
        self.finished_mark = np.zeros_like(self.m, dtype=np.single)  #1*20*10

        fea = np.concatenate((self.LBs.reshape(-1, 1)/configs.et_normalize_coef,   #20*10--200*1,第一列：[20个工序time][20][20]..10..[20]
                              # self.dur.reshape(-1, 1)/configs.high,
                              # wkr.reshape(-1, 1)/configs.wkr_normalize_coef,
                              self.finished_mark.reshape(-1, 1)), axis=1)     #20*10--200*1,第二列[20个finished-mask][20][20]..10..[20]
        # initialize feasible omega--初始化可行的omega
        self.omega = self.first_col.astype(np.int64)       #每个工件的第一道工序id号 10*1

        # initialize mask
        self.mask = np.full(shape=self.number_of_jobs, fill_value=0, dtype=bool)   #每个工件的完成状态 10*1 --初始化为全flase

        # start time of operations on machines
        self.mchsStartTimes = -configs.high * np.ones_like(self.dur.transpose(), dtype=np.int32)    #初始化机器开始时间：假设工序时间全是99，生成10*20的全-99矩阵
        # Ops ID on machines
        self.opIDsOnMchs = -self.number_of_jobs * np.ones_like(self.dur.transpose(), dtype=np.int32)    #初始化操作id：生成10*20的全-number_of_jobs矩阵（全工件数）

        self.opIDsOn_para =  -max(self.number_of_process) * np.ones_like(self.dur.transpose(), dtype=np.int32)  # 记录操作的并行线id(**)

        self.temp1 = np.zeros_like(self.dur, dtype=np.single)    #20*10全零矩阵

        return self.adj, fea, self.omega, self.mask


if  __name__ == '__main__':
    from uniform_instance_gen import uni_instance_gen
    data_generator = uni_instance_gen
    # 工况
    n_j=20
    n_m=10
    n_p = [4] * n_m
    # 建立一个sjssp实例
    env = SJSSP(n_j=n_j, n_m=n_m,n_p=n_p)
    #重置环境
    #adj是两个对角阵之和--200*200矩阵，feature是工序累计时间-200*1和完成标志-200*1的拼接--200*2，candidate是每个工件的第一道工序id号--20*1，mask是指每个工件的结束标志 20*1
    adj, fea, candidate, mask = env.reset(
        data_generator(n_j=n_j, n_m=n_m, low=configs.low, high=configs.high))
    print('yes!')