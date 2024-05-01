# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2023/3/27 14:39     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : plotgant.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :测试用来的，poltgant已经完成，给出task为y轴索引，starttime为索引对应的开始时间，finialtime为结束时间，resource每个时间块对应的标签，也就是机器id，画出甘特图

import datetime
import random

import numpy as np
# 在permissible_S中最后一部分应用此方法
import pandas as pd

def poltgant(task, start, finish, resource):
    Resource = pd.Series(resource)
    Task = pd.Series(task)
    Start = pd.Series(start)
    Finish = pd.Series(finish)

    df = pd.DataFrame(list(zip(Task, Start, Finish, Resource)))
    df.columns = ['Task', 'Start', 'Finish', 'Resource']
    print(df)

    datetime = pd.Timestamp('20230327 00:00:00')
    for i in range(len(df)):
        df['Start'].loc[i] = datetime + pd.Timedelta(minutes=df['Start'].loc[i])
        df['Finish'].loc[i] = datetime + pd.Timedelta(minutes=df['Finish'].loc[i])

    df['Resource'] = df['Resource'].astype(str)

    df.head()

    from plotly.figure_factory import create_gantt

    r = lambda: random.randint(0, 255)
    # print('#%02X%02X%02X' % (r(),r(),r()))
    colors = ['#%02X%02X%02X' % (r(), r(), r())]
    for i in range(1, 15):
        colors.append('#%02X%02X%02X' % (r(), r(), r()))

    fig = create_gantt(df,colors=colors,index_col='Resource', reverse_colors=True, show_colorbar=True, group_tasks=True)
    fig.show()

def main():
    opid = np.array([[9,3,15,0,12,6],[1,7,4,13,10,16],[14,2,11,8,5,17]])
    starttime = [[0,0,0,0,1,10],[10,40,29,18,1,89],[30,26,42,49,119,152]]
    endtime = [[1,29,89,10,18,40],[26,49,119,30,42,152],[85,91,79,123,213,186]]
    opidpara = [[0,1,2,3,0,3],[0,1,0,1,2,1],[0,1,2,3,0,1]]
    # opidpara = [[0,1,2,3,0,3],[4,5,4,5,6,5],[7,8,9,10,7,8]]
    ylabel = [0,1,2,3,4,5]
    # y轴索引，ylabel2fig0是想组成一个列表
    ylabel2fig0 = [0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3,4,5]
    xlabel2fig0 = [0,3,6,9,12,15,1,4,7,10,13,16,2,5,8,11,14,17]
    starttime2fig = []
    endtime2fig = []
    mchlabelfortime = []
    for item in xlabel2fig0:
        rowindex,colindex = np.where(item==opid)
        rowindex, colindex = rowindex[0], colindex[0]
        print(rowindex,colindex)
        starttime2fig.append(starttime[rowindex][colindex])
        endtime2fig.append(endtime[rowindex][colindex])
        mchlabelfortime.append(opidpara[rowindex][colindex])

    # 画甘特图--先注释
    poltgant(ylabel2fig0, starttime2fig, endtime2fig, mchlabelfortime)

def test():
    # 测试超过十种颜色
    opid = np.array([[9, 3, 15, 0, 12, 6], [1, 7, 4, 13, 10, 16], [14, 2, 11, 8, 5, 17]])
    starttime = [[0, 0, 0, 0, 1, 10], [10, 40, 29, 18, 1, 89], [30, 26, 42, 49, 119, 152]]
    endtime = [[1, 29, 89, 10, 18, 40], [26, 49, 119, 30, 42, 152], [85, 91, 79, 123, 213, 186]]
    opidpara = [[0, 1, 2, 3, 0, 3], [0, 1, 0, 1, 2, 1], [0, 1, 2, 3, 0, 1]]
    # opidpara = [[0, 1, 2, 3, 0, 3], [4, 5, 4, 5, 6, 5], [8, 9, 10, 11, 8, 9]]
    # y轴索引，ylabel2fig0是想组成一个列表
    n_j = 6
    n_m = 3
    n_p= [4,4,4]
    ylabel2fig0 = []
    xlabel2fig0 = []
    for i in range(n_m):
        for j in range(n_j):
            ylabel2fig0.append(j)
            xlabel2fig0.append(n_m*j+i)
    print(ylabel2fig0)
    print(xlabel2fig0)
    # ylabel2fig0 = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]              #工件id，重复是为了接收工件不同工序开始时间和结束时间
    # xlabel2fig0 = [0, 3, 6, 9, 12, 15, 1, 4, 7, 10, 13, 16, 2, 5, 8, 11, 14, 17]      #工件的工序id
    starttime2fig = []
    endtime2fig = []
    mchlabelfortime = []
    for item in xlabel2fig0:
        # 找到对应工序的的索引
        rowindex, colindex = np.where(item == opid)
        rowindex, colindex = rowindex[0], colindex[0]
        print(rowindex, colindex)
        # 开始时间和结束时间不变
        starttime2fig.append(starttime[rowindex][colindex])
        endtime2fig.append(endtime[rowindex][colindex])
        processid = item % n_m                          #判断本工序属于哪个阶段
        opidpara0 = opidpara[rowindex][colindex]        #取出该工序id的对应并行机的id
        print("processid:",processid,opidpara0)
        for i in range(processid):                      #由于每个阶段的并行机id都是从0开始，所以要根据阶段加上之前的机器总数
            opidpara0 = opidpara0 + n_p[i]
            print("opars:",opidpara0)
        mchlabelfortime.append(opidpara0)
        print("mch:",mchlabelfortime)

    # 画甘特图--先注释
    poltgant(ylabel2fig0, starttime2fig, endtime2fig, mchlabelfortime)

def gantt_test():
    # 测试添加颜色
    import random

    from plotly.offline import plot
    import plotly.figure_factory as ff

    import datetime

    """Solve a small flexible jobshop problem."""
    # 解决个小的柔性作业车间问题

    # convert to date
    serial = 43466.0 # 01.01.2019 Excel
    seconds = (serial - 25569) * 86400.0 # convert to seconds
    date_date = datetime.datetime.utcfromtimestamp(seconds)
    date_string = date_date.strftime("%Y-%m-%d %H:%M:%S")

    df = [dict(Task="machine_99", Start=0, Finish=1, Resource="job_99")]
    df.clear()

    start_value = 0 # in min
    duration = 120  # in min

    # 添加颜色
    r = lambda: random.randint(0, 255)
    # print('#%02X%02X%02X' % (r(),r(),r()))
    colors = ['#%02X%02X%02X' % (r(), r(), r())]
    print("colors:",colors)
    for i in range(1, 15):

        # 生成数据
        b_dict = dict(Task="M " + str(i), Start=datetime.datetime.utcfromtimestamp(
            (serial - 25569 + (start_value / (60 * 24.0))) * 86400.0).strftime("%Y-%m-%d %H:%M:%S"),
                      Finish=datetime.datetime.utcfromtimestamp(
                          (serial - 25569 + (start_value + duration) / (60 * 24.0)) * 86400.0).strftime(
                          "%Y-%m-%d %H:%M:%S"), Resource="job " + str(i))
        df.append(b_dict)
        start_value = 10 * i

        # 生成颜色
        colors.append('#%02X%02X%02X' % (r(), r(), r()))

    print("colors:",len(colors), colors)
    fig = ff.create_gantt(df,  colors=colors,index_col='Resource', show_colorbar=True, group_tasks=True)

    plot(fig, filename='gantt-group-tasks-together.html')


if __name__=="__main__":
    test()