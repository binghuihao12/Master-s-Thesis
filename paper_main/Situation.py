# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/4/30 15:35     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : Situation.py          #文件名
# @Software : PyCharm #使用的软件
# @objective : 工况类Situation,加工时间参数生成
import copy
import pickle
from datetime import datetime

import numpy as np

#输入参数：工况类
class Situation:
    # 炉次数目/Num_heat：int
    # 加工阶段数目/Num_process：int
    # 并行机个数/Mchslist：一维list（长度为num_process）
    # 加工时间/Protime，加工顺序/Proseq /data：二维矩阵，矩阵维度为炉次数*加工阶段数
    # 连铸加工时间/Continuous casting time/Cct：一维list（长度为num_heat）
    # 浇次内炉次id顺序/Pouridseqs：list集合：[[],[]],最外围的list长度为浇次数目，且内部含元素为所有炉次id
    # 浇次加工机器的id：list，长度为浇次数目
    # 浇次数目/Num_pour：int,为Pournumseqs-list集合长度
    # 浇次内炉次数目/Pournumseqs：list，长度为Pournumseqs其中每个list的长度
    # 加工时间范围：low-high,都是int
    def __init__(self,Num_heat,Num_process,Mchslist,Protime,Proseq,Cct,Pouridseqs,Mchids_Cc,low=40,high=45):
        self.Num_heat = Num_heat
        self.Num_process = Num_process
        self.Mchslist = Mchslist
        self.Protime = Protime
        self.Proseq = Proseq
        self.Cct = self.Protime[:,-1]
        self.Pouridseqs = Pouridseqs
        self.Mchids_Cc = Mchids_Cc
        self.Num_pour = len(self.Pouridseqs)
        self.startTs_Cc = [0] * self.Num_pour  # 初始化个浇次的起始时间为0
        self.Pournumseqs = [len(Pouridseqs[k]) for k in range(self.Num_pour)]
        self.low = low
        self.high = high

    def __str__(self):
        return f"炉次数: {self.Num_heat}\t加工阶段: {self.Num_process}\t并行机数目: {self.Mchslist}\t" \
               f"加工时间范围: {self.low}-{self.high}\n浇次情况: {self.Pouridseqs}"

    def addOrder(self,Insert_Heat,InsertT,Insert_Protime, Insert_Proseq,Insert_pour,Insert_Pouridseqs):
        # 记录插入订单
        self.Insert_Heat = Insert_Heat
        self.InsertT = InsertT
        self.Insert_Protime = Insert_Protime
        self.Insert_Proseq = Insert_Proseq
        self.Insert_pour = Insert_pour
        self.Insert_Pouridseqs = Insert_Pouridseqs
        tempoldPouridseqs = copy.deepcopy(self.Pouridseqs)      #记录原浇次
        tempoldPournumseqs = copy.deepcopy(self.Pournumseqs)  # 记录原浇次

        #判断新浇次，形成新工况，添加新浇次，也可以是旧浇次，判断当New_pour = 0
        self.New_Num_heat = self.Num_heat + Insert_Heat    #更新炉次
        self.New_Protime = np.concatenate((self.Protime,Insert_Protime), axis=0)
        self.New_Proseq = np.concatenate((self.Proseq, Insert_Proseq), axis=0)            #加工阶段顺序
        self.New_Cct = self.New_Protime[:,-1]                   #新连铸时间

        # 此处是数学建模使用
        if Insert_pour == 0:    #如果不是插入新浇次，则把插入浇次放在最短浇次里，如果长度一致，放在第一个最短浇次里
            # indices = [index for index, value in enumerate(self.Pournumseqs) if value == min(self.Pournumseqs)]
            # index= indices[-1]                                        #如果长度一致，放在最后一个最短浇次里
            index = self.Pournumseqs.index(min(self.Pournumseqs))       #如果长度一致，放在第一个最短浇次里
            self.Pouridseqs[index] = self.Pouridseqs[index]+ Insert_Pouridseqs      #拼接浇次的情况
            self.New_Pouridseqs = self.Pouridseqs                    #拼接浇次赋给新浇次
        else:
            #如果是直接插入新浇次，则直接添加添加
            self.Pouridseqs.append(Insert_Pouridseqs)
            self.New_Pouridseqs = self.Pouridseqs
        self.New_Num_pour = len(self.Pouridseqs)            #更新浇次数目
        self.New_Pournumseqs = [len(self.New_Pouridseqs[k]) for k in range(self.New_Num_pour)]  # 更新浇次炉次总数
        self.Pouridseqs = tempoldPouridseqs     #恢复原浇次情况
        self.Pournumseqs = tempoldPournumseqs
        return self

    def cal_processid_CcMchID(self,processid):
        # 计算当前动作id对应的连铸机id
        # 如果是连铸阶段，找到本动作id对应的炉次id和所属浇次
        PourMchid_accHeatis = 0
        accHeatid_processid = processid // self.Num_process  # 炉次id
        for index,sublist in enumerate(self.Pouridseqs):      #遍历浇次集合，sublist为炉次集合，index为浇次index
            if accHeatid_processid in sublist:      #判断炉次id对应的浇次索引
                PourMchid_accHeatis = self.Mchids_Cc[index]     #该浇次对应的连铸机id
        return PourMchid_accHeatis

    def save(self,Num_heat,Num_process):
        # 将对象保存到pkl文件
        formatted_time = datetime.now().strftime("%d_%H_%M")
        str = "../genfile/situ_{}_{}_{}.pkl".format(Num_heat,Num_process,formatted_time)
        with open(str, 'wb') as file:
            pickle.dump(self, file)

    @staticmethod
    def load(filename):
        # 静态方法：从pkl文件中读取类
        with open(filename, 'rb') as file:
            situation = pickle.load(file)
        return situation

    def addSolution(self,opIDsOnMchs, mchsStartTimes, mchsEndTimes, opIDsOn_para):
        self.opIDsOnMchs = opIDsOnMchs
        self.mchsStartTimes = mchsStartTimes
        self.mchsEndTimes = mchsEndTimes
        self.opIDsOn_para = opIDsOn_para
        self.Cmax = mchsEndTimes.max()

