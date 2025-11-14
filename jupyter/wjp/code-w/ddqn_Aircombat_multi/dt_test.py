import numpy as np
# 环境参数
time = 10  # 单位未知？ 200s
n = 201  # 采样次数  200dian
t = np.linspace(0, time, n)  # 作为序列生成器，numpy.linspace()函数用于在线性空间中以均匀步长生成数字序列，返回array
dt = t[1] - t[0]  # 约为0.02 50hz 表示在空战中的时间步长
print(dt)
