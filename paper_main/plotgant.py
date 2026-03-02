# -*- codeing = utf-8 -*-     #设置编码为utf-8 打印输出中文时不会出乱码
# @Time : 2023/3/27 14:39     #创建的日期 和 时间
# @Author : LBR             #作者名
# @File : plotgant.py          #文件名
# @Software : PyCharm #使用的软件
# @objective :  根据决策结果画出甘特图
import random

import numpy as np
# 在permissible_S中最后一部分应用此方法
import pandas as pd

save= True
show = True

# 给出task机器顺序，starttime某工序开始时间，finialtime某工序结束时间，resource工件并行机器id，画出甘特图
def plotgant(task, start, finish, resource):
    Resource = pd.Series(resource)
    Task = pd.Series(task)
    Start = pd.Series(start)
    Finish = pd.Series(finish)

    df = pd.DataFrame(list(zip(Task, Start, Finish, Resource)))
    df.columns = ['Task', 'Start', 'Finish', 'Resource']

    # 修改开始和结束时间的数字格式
    # datetime = pd.Timestamp('20240226 00:00:00')        #起始时间
    datetime = pd.Timestamp('00:00:00')  # 起始时间---不写日期自动生成
    for i in range(len(df)):
        df['Start'].loc[i] = datetime + pd.Timedelta(minutes=df['Start'].loc[i])
        df['Finish'].loc[i] = datetime + pd.Timedelta(minutes=df['Finish'].loc[i])

    # 修改各个色块的标签
    df['Resource'] = df['Resource'].astype(str)

    # print(df)

    # 增加对应个数的颜色
    r = lambda: random.randint(0, 255)
    colors = []
    for i in range(max(resource)+1):
        colors.append('#%02X%02X%02X' % (r(), r(), r()))
    # print("colors:",colors)
    from plotly.figure_factory import create_gantt

    fig = create_gantt(df, colors=colors, index_col='Resource', reverse_colors=True, show_colorbar=True,
                       group_tasks=True)
    num_jobs = max(Resource) + 1  # 计算炉次数为标签最大数+1
    num_process = (Resource == 0).sum()  # 计算阶段数，为某炉次加工的总次数
    if save:
        formatted_time = datetime.now().strftime("%d_%H_%M")
        pdffilename = '../genfile/sol_{}_{}_{}.pdf'.format(num_jobs, num_process,formatted_time)
        fig.write_image(pdffilename)
        # pngfilename = './genfile/solfig_stastic_{}_{}.png'.format(num_jobs, num_process)
        # plt.savefig('./Genfile/{}{}'.format('message-passing_time', save_file_type))
        # doc = fitz.open(pdffilename)
        # page = doc.load_page(0)  # 要加载的页码
        # pix = page.get_pixmap()
        # pix.save(pngfilename)
    if show:
        fig.show()


# 当前函数输入为直接决策出来的 工序id，对应工序id的开始和结束时间，对应工序的并行机器id,
# 混合流水车间调度决策结果，当前连铸阶段及其数目为虚拟数目
def figdata4SP(opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para,n_j,n_m,n_p):
    opIDsOnMchs = np.array(opIDsOnMchs)
    # 处理数据画甘特图
    elementId4Label = []  # 工件id作为标签
    processIds = []  # 工序id，输入为倒序，但图中看y轴机器号、时间块和工件id标签即可，故不做处理，此变量作用为把四个变量对应起来
    for i in range(n_m):
        for j in range(n_j):
            elementId4Label.append(j)  # elementId4Label = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]              #工件id，重复是为了接收工件不同工序开始时间和结束时间
            processIds.append(n_m * j + i)  # processIds = [0, 3, 6, 9, 12, 15, 1, 4, 7, 10, 13, 16, 2, 5, 8, 11, 14, 17]      #工件的工序id

    starttime2fig = []
    endtime2fig = []
    mchLabel4Time = []  # 时间块对应的机器id，也就是y轴
    for item in processIds:
        # 找到对应工序的的索引
        rowindex, colindex = np.where(item == opIDsOnMchs)
        rowindex, colindex = rowindex[0], colindex[0]
        # print(rowindex, colindex)
        # 开始时间和结束时间不变
        starttime2fig.append(mchsStartTimes[rowindex][colindex])
        endtime2fig.append(mchsEndTimes[rowindex][colindex])
        # mchLabel4Time.append(opIDsOn_para[rowindex][colindex])
        # 则设置阶段号-机器号,从1开始
        tempstr = str(rowindex+1) + '-' + str(opIDsOn_para[rowindex][colindex] + 1)
        mchLabel4Time.append(tempstr)
    # 标签排序
    variables = [mchLabel4Time, starttime2fig, endtime2fig, elementId4Label]
    # 按照 y轴大小 进行排序 --冒泡排序
    for i in range(len(mchLabel4Time)):
        for j in range(len(mchLabel4Time) - 1 - i):
            if mchLabel4Time[j] > mchLabel4Time[j + 1]:
                for index in range(len(variables)):
                    temp = variables[index][j + 1]
                    variables[index][j + 1] = variables[index][j]
                    variables[index][j] = temp
    mchLabel4Time, starttime2fig, endtime2fig, elementId4Label = variables[0], variables[1], variables[2], variables[3]
    plotgant(mchLabel4Time, starttime2fig, endtime2fig, elementId4Label)  # 这个按照y轴是机器id，标签是工件画的


# 当前函数输入为直接决策出来的工序id，对应工序id的开始和结束时间（时间经过倒序转正序），对应工序的并行机器id
def figdata4Steel(opIDsOnMchs,mchsStartTimes,mchsEndTimes,opIDsOn_para,n_j,n_m,n_p,fakesitu):
    opIDsOnMchs = np.array(opIDsOnMchs)
    # 处理数据画甘特图
    elementId4Label = []  # 工件id作为标签
    processIds = []  # 工序id，输入为倒序，但图中看y轴机器号、时间块和工件id标签即可，故不做处理，此变量作用为把四个变量对应起来
    for i in range(n_m):
        for j in range(n_j):
            elementId4Label.append(j)  # elementId4Label = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]              #工件id，重复是为了接收工件不同工序开始时间和结束时间
            processIds.append(n_m * j + i)  # processIds = [0, 3, 6, 9, 12, 15, 1, 4, 7, 10, 13, 16, 2, 5, 8, 11, 14, 17]      #工件的工序id

    starttime2fig = []
    endtime2fig = []
    mchLabel4Time = []  # 时间块对应的机器id，也就是y轴
    for item in processIds:
        # 找到对应工序的的索引
        rowindex, colindex = np.where(item == opIDsOnMchs)
        rowindex, colindex = rowindex[0], colindex[0]
        # print(rowindex, colindex)
        # 开始时间和结束时间不变
        starttime2fig.append(mchsStartTimes[rowindex][colindex])
        endtime2fig.append(mchsEndTimes[rowindex][colindex])
        # mchLabel4Time.append(opIDsOn_para[rowindex][colindex])
        if rowindex == 0:
            PourMchid_accHeatis = fakesitu.cal_processid_CcMchID(item)
            # # 如果是连铸阶段，找到本动作id对应的炉次id和所属浇次
            # accHeatid_processid = item // n_m          #炉次id
            # for sublist,index in fakesitu.Pouridseqs:
            #     if accHeatid_processid in sublist:
            #         Pourid_accHeatis = fakesitu.Mchids_Cc[index]
            tempstr = str(n_m) + '-' + str(PourMchid_accHeatis)  # 如果是连铸阶段，设置为一个机器，此处为单浇次处理
        else:  # 非连铸阶段则设置阶段号-机器号，此处的阶段号是倒排，，所以用n_m - rowindex
            tempstr = str(n_m - rowindex) + '-' + str(opIDsOn_para[rowindex][colindex] + 1)
        mchLabel4Time.append(tempstr)

    # 标签排序
    variables = [mchLabel4Time, starttime2fig, endtime2fig, elementId4Label]
    # 按照 y轴大小 进行排序 --冒泡排序
    for i in range(len(mchLabel4Time)):
        for j in range(len(mchLabel4Time) - 1 - i):
            if mchLabel4Time[j] > mchLabel4Time[j + 1]:
                for index in range(len(variables)):
                    temp = variables[index][j + 1]
                    variables[index][j + 1] = variables[index][j]
                    variables[index][j] = temp
    mchLabel4Time, starttime2fig, endtime2fig, elementId4Label = variables[0], variables[1], variables[2], variables[3]
    plotgant(mchLabel4Time, starttime2fig, endtime2fig, elementId4Label)  # 这个按照y轴是机器id，标签是工件画的

    ### 以下是标签为直接的机器id，纯数字，未排序，弃用了，取消注释可直接使用
    """
    # 原opIDsOn_para = [[0,1,2,3,4,5],[0,1,2,0,2,3],[0,0,1,0,1,0]],n_p=[1,4,4]/[6,4,4]
    # 需要改为opIDsOn_para = [[8,8,8,8,8,8],[4,5,6,4,4,7],[0,0,1,0,1,0]]
    for i in range(n_m):    #阶段号
        startmchid = sum(n_p)
        for index in range(i+1):
            startmchid = startmchid - n_p[index]
        for j in range(n_j):
            if i == 0:      #如果是连铸阶段，那么机器号为固定值
                opIDsOn_para[i][j] = sum(n_p)  - n_j
            else:           #非连铸，此时还是倒序
                opIDsOn_para[i][j] = opIDsOn_para[i][j] + startmchid
        # print("opidpara:",opIDsOn_para[i][j])
    print("opIDsOn_para",opIDsOn_para)

    # 处理数据画甘特图
    elementId4Label = []  # 工件id作为标签
    processIds = []  # 工序id，输入为倒序，但图中看y轴机器号、时间块和工件id标签即可，故不做处理，此变量作用为把四个变量对应起来
    for i in range(n_m):
        for j in range(n_j):
            elementId4Label.append(
                j)  # elementId4Label = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]              #工件id，重复是为了接收工件不同工序开始时间和结束时间
            processIds.append(
                n_m * j + i)  # processIds = [0, 3, 6, 9, 12, 15, 1, 4, 7, 10, 13, 16, 2, 5, 8, 11, 14, 17]      #工件的工序id

    starttime2fig = []
    endtime2fig = []
    mchLabel4Time = []  # 时间块对应的机器id，也就是y轴
    for item in processIds:
        # 找到对应工序的的索引
        rowindex, colindex = np.where(item == opIDsOnMchs)
        rowindex, colindex = rowindex[0], colindex[0]
        # print(rowindex, colindex)
        # 开始时间和结束时间不变
        starttime2fig.append(mchsStartTimes[rowindex][colindex])
        endtime2fig.append(mchsEndTimes[rowindex][colindex])
        mchLabel4Time.append(opIDsOn_para[rowindex][colindex])
    plotgant(mchLabel4Time, starttime2fig, endtime2fig, elementId4Label)
    """



if __name__ == '__main__':
    y = ['3-1', '3-1','3-1','3-1','3-1','3-1','2-2','2-1','2-1','2-2','2-1','2-2','1-1','1-1','1-1','1-2','1-1','1-2']
    start = [179, 189, 199, 209, 219, 229, 152, 99, 190, 168, 207, 89, 142, 70, 160, 167, 190, 0]
    end = [189, 199, 209, 219, 229, 239, 168, 189, 199, 209, 219, 152, 152, 99, 190, 168, 207, 89]
    label = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]
    variables = [y, start, end, label]

    # 按照 y轴大小 进行排序 --冒泡排序
    for i in range(len(y)):
        for j in range(len(y)-1-i):
            if y[j] > y[j+1]:
                for index in range(len(variables)):
                    temp = variables[index][j + 1]
                    variables[index][j + 1] = variables[index][j]
                    variables[index][j] = temp
    y, start, end, label = variables[0],variables[1],variables[2],variables[3]

    # 画出甘特图
    # plotgant(y, start, end, label)      #y轴、开始时间、结束时间、对应标签
