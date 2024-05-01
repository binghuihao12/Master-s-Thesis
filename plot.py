import numpy
import numpy as np
import matplotlib.pyplot as plt
import re

# plot parameters
x_label_scale = 15
y_label_scale = 15
anchor_text_size = 15
show = True
save = False
save_file_type = '.pdf'
# problem params
n_j = 15
n_m = 5
l = 1
h = 99
stride = 1    #代表多少个数据为一组，进行画图的统计，如有300个点，50为一组则画出来的图只有6个点
datatype = 'vali'  # 'vali', 'log'


# f = open('./Genfile/{}_{}_{}_{}_{}.txt'.format(datatype, n_j, n_m, l, h), 'r').readline()
f = open('./Genfile/{}_{}_{}_02_13_30.txt'.format(datatype, n_j, n_m), 'r').readline()
print("f:",f)
if datatype == 'vali':
    # 从字符串 f 中提取出所有的数字，并返回一个列表，其中只包含奇数索引位置的数字
    # obj = numpy.array([float(s) for s in re.findall(r'-?\d+\.?\d*', f)[1::2]])[:]
    obj = numpy.array([float(s) for s in re.findall(r'-?\d+\.?\d*', f)])
    print(obj)
    idx = np.arange(obj.shape[0])
    # plotting...
    plt.xlabel('Iteration', {'size': x_label_scale})            #标签。size设置字号
    plt.ylabel('MakeSpan', {'size': y_label_scale})
    plt.grid()          #网格图
    plt.plot(idx, obj, color='tab:blue', label='{}x{}'.format(n_j, n_m))       #x轴为idx，y轴为obj，颜色蓝色，图例标签为n_jxn_m
    plt.tight_layout()      #自动布局
    plt.legend(fontsize=anchor_text_size)    #图例大小
    if save:
        filename = './Genfile/val_fig_' + str(n_j) + '_' + str(n_m) + '__'  + '.png'
        plt.savefig(filename)
        # plt.savefig('./Genfile/{}{}'.format('message-passing_time', save_file_type))
    if show:
        plt.show()
elif datatype == 'log':
    # 整个表达式的作用是将字符串 f 中的数字提取出来，并按照每行 stride 个数字的方式进行分组，然后计算每行的均值
    obj = numpy.array([float(s) for s in re.findall(r'-?\d+\.?\d*', f)[1::2]])[:].reshape(-1, stride).mean(axis=-1)
    idx = np.arange(obj.shape[0])
    # plotting...
    plt.xlabel('Iteration', {'size': x_label_scale})
    plt.ylabel('MakeSpan', {'size': y_label_scale})
    plt.grid()
    plt.plot(idx, obj, color='tab:blue', label='{}x{}'.format(n_j, n_m))
    plt.tight_layout()
    plt.legend(fontsize=anchor_text_size)
    if save:
        filename = './Genfile/log_fig_'+ str(n_j) + '_' + str(n_m) + '_'  + '.png'
        plt.savefig(filename)
    if show:
        plt.show()
else:
    print('Wrong datatype.')

