import numpy as np
from uniform_instance_gen import uni_instance_gen

j = 20
m = 5
l = 1
h = 99
batch_size = 100
seed = 200

np.random.seed(seed)

#生成100*2*j*m----2是二维，分别代表times和machines，此处生成100个生产环境，每个环境里20*10的工况产生的时间和使用机器都不一样
data = np.array([uni_instance_gen(n_j=j, n_m=m, low=l, high=h) for _ in range(batch_size)])

print(data.shape)
np.save('generatedData{}_{}_Seed{}.npy'.format(j, m, seed), data)