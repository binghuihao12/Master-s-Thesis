import numpy as np


def lastNonZero(arr, axis, invalid_val=-1):
    mask = arr != 0
    val = arr.shape[axis] - np.flip(mask, axis=axis).argmax(axis=axis) - 1
    yAxis = np.where(mask.any(axis=axis), val, invalid_val)     #mask.any(axis=axis)按轴返回，如果该轴全为flase则返回0，如果有一个true则返回1。np.where第一个参数成立返回val，不成立返回invalid_val
    xAxis = np.arange(arr.shape[0], dtype=np.int64)
    xRet = xAxis[yAxis >= 0]
    yRet = yAxis[yAxis >= 0]
    return xRet, yRet


def calEndTimeLB(temp1, dur_cp):
	#temp1为当前已采取动作的加工完工时间
    x, y = lastNonZero(temp1, 1, invalid_val=-1)
    # 令dur——cp的值，新动作的位置上时间改为该动作完成的时间值，再进行行累加可得理想的（也就是各工件在此动作情况下加工完）最大完成时间
    dur_cp[np.where(temp1 != 0)] = 0
    dur_cp[x, y] = temp1[x, y]	#当前为采取完动作后
    temp2 = np.cumsum(dur_cp, axis=1)
    temp2[np.where(temp1 != 0)] = 0
    # 最后的返回值相当于在此动作下，某个工件的加工结束时间由 从0开始直接累加各工序加工时间得到endtime 改为 从start_a开始进行累加得endtime
    ret = temp1+temp2
    return ret


if __name__ == '__main__':
    dur = np.array([[1, 2], [3, 4]])
    temp1 = np.zeros_like(dur)

    temp1[0, 0] = 1
    temp1[1, 0] = 3
    temp1[1, 1] = 5
    print(temp1)

    ret = calEndTimeLB(temp1, dur)
    print(ret)
