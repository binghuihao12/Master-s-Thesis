# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2024/4/22 12:03     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : test.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :
import numpy as np


class A:
    def __init__(self,value):
        self.value = value

    def func1(self):
        self.value = self.value + 1

    def func2(self):
        print("进入方法2：value-", self.value)
        self.value = self.value + 2
        print("方法2运行：value-", self.value)

    def func3(self):
        print("进入方法3：value-",self.value)
        self.value = self.value + 5
        print("方法3运行：value-", self.value)
        A.func2(self)


if __name__ == '__main__':
    # a = A(15)
    # a.func3()
    # print("调用完方法3：value-", a.value)
    # a = [1,2,5,5,4]
    # b =  [i for i, x in enumerate(a) if x == 5]
    # print(b)
    # print("------")
    # a = [[1,2],[3,4],[5,6],[7,8],[9,10]]
    # b = [1,2,3]
    # c = a[b][0]
    # print(c)
    #
    # Mchids_Cc = [0,1,0,1,2,3,1]
    # delayt = [10, 15, 20, 12, 13, 18, 10]
    # Mchids_Cc_set = list(set(Mchids_Cc))     #去重
    # # delay = [10, 15, 30, 27, 13, 18, 37]
    # sum_dalay = [0] * len(Mchids_Cc)
    #
    # for item in Mchids_Cc_set:
    #     indices = [index for index, value in enumerate(Mchids_Cc) if value == item]     # 列出当前item的所有索引
    #     sub_delayt= [delayt[index] for index in indices]                                # 找到对应索引的延迟时间
    #     cumulative_delaylist = [sum(sub_delayt[:i + 1]) for i in range(len(sub_delayt))]     # 累计延迟时间
    #     for i,j in enumerate(indices):
    #         sum_dalay[j] = cumulative_delaylist[i]
    #
    # print(sum_dalay)
    # print(Mchids_Cc)
    # print(delayt)
    print(np.where([-4,-4,-4]==-4))