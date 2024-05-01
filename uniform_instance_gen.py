import numpy as np


def permute_rows(x):
    '''
    x is a np array
    '''
    ix_i = np.tile(np.arange(x.shape[0]), (x.shape[1], 1)).T  #行索引,[0,0,0,0,0,0],[1,1,1,1,1,1]...[6,6,6,6,6,6]
    ix_j = np.random.sample(x.shape).argsort(axis=1)     #列索引,随机生成后进行由小到大排序的序列
    # a=[ix_i, ix_j]
    # b=x[ix_i, ix_j]
    # 本来x送进来是[1,2,3,4,5,6],[1,2,3,4,5,6]...[1,2,3,4,5,6],此函数过后随机打乱
    return x[ix_i, ix_j]

#生成新的初始state
def uni_instance_gen(n_j, n_m, low, high):
    times = np.random.randint(low=low, high=high, size=(n_j, n_m))
    machines = np.expand_dims(np.arange(1, n_m+1), axis=0).repeat(repeats=n_j, axis=0)
    # machines = np.arange(1, n_m + 1).repeat(repeats=n_j, axis=0)
    #猜测：time为工件工序需要的随机时间/实现的时间点，由于时间范围设定在1-99，会有重复，应该不是时间点，就是耗费的时间
    # machines为工序需要的机器，此处打乱了，但对于一行（也就是一个工件），不重复，应该是该工件的工序对应的机器
    #如果想从作业车间调度改成炼钢调度，需要机器序列不打乱

    """此处我把机器生成的随机打乱改成了顺序生成--车间调度和炼钢调度的差别在于此
    # machines = permute_rows(machines)
    """
    # machines = permute_rows(machines)

    return times, machines


def override(fn):
    """
    override decorator
    """
    return fn

if __name__ == '__main__':

    times,machines=uni_instance_gen(6,3, 1, 99)
    print(times.shape,machines.shape)
    print("duringtime=",times)
    print("machines=",machines)
    # .transpose()维度反转
    print("duringtime=",times.transpose())

