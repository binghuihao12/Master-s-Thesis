# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/4/5 15:18     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : TrainInstance.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :我的算例保存文件

import numpy as np

def my_instance(n_j, n_m, low, high,time_liianzhu):
    # 各阶段加工时间
    times = np.random.randint(low=l, high=h, size=(j, m))
    times[:, -1] = time_liianzhu
    # print(times)
    # 加工阶段顺序
    machines = np.expand_dims(np.arange(1, m + 1), axis=0).repeat(repeats=j, axis=0)
    return times,machines

j = 6       #钢水炉次数
m = 4       #加工阶段数，包含连铸
jiaoci = 1      #浇次数目
machnum = [4,4,4,1]
time_liianzhu =[10]*j #连铸阶段段加工时间
l = 40      #其他加工阶段时间下限
h = 45      #其他加工阶段时间上限
batch_size = 100        #样本数
seed = 200  #随机种子

np.random.seed(seed)

data = my_instance(n_j=j, n_m=m, low=l, high=h,time_liianzhu=time_liianzhu)
print("炉次数目：{}，加工阶段数：{}，浇次数：{}".format(j,m,jiaoci))
print("并行机数:",machnum)
print("各炉次各阶段加工时间：\n",data[0])

# 生成的训练集样本
# datas = np.array([my_instance(n_j=j, n_m=m, low=l, high=h,time_liianzhu=time_liianzhu) for _ in range(batch_size)])
# np.save('MyTrainData{}_{}_Seed{}.npy'.format(j, m, seed), datas)
