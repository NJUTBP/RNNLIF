# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
import importlib
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# rawdata_path = os.path.join(project_root, "Get_rawdata")
# if rawdata_path not in sys.path:
#     sys.path.append(rawdata_path)
analyse = importlib.import_module('analyse')  # 同上
analyse = importlib.reload(analyse)
model = importlib.import_module('model')  # 同上
model = importlib.reload(model)
current_dir = os.path.dirname(os.path.abspath(__file__))
# 设置参数
param_ranges = {
    # 'position_isZ': [False, False, False, False, False, False, False],
    # 'is_GC2GC': [True, True, True, True, True, True, True],
    'eta_noise_E': 120,
    'paraV':0.8,
    'N_run':2
    # 'W_noise_ratio':[0],
    # 'speed_noise':[0],
    # 'HDisrand':[True]
}  # 一次读一个，没【】
T = 61  # 70*1  # 例如，60 * 2
repeat0 = 16
nums = range(0, repeat0)

# 加载数据
params = param_ranges
pars = model.G_pars(randxy0=True, **params)
folder_name = "_".join(
    [f"{key}_{value}" for key, value in params.items()])+'T='+str(T)
result_dir = os.path.join(
    current_dir, '..', 'rawdata', 'randshift', folder_name)

all_trajectories, read_xy = analyse.read_rand_shift(result_dir, repeat0)
input_xy = []
for i in range(repeat0):
    nowxy = np.array(all_trajectories[i])[:, 50::10]*100
    nowxy[0] -= nowxy[0][0]
    nowxy[1] -= nowxy[1][0]
    input_xy.append(nowxy)
print(np.shape(input_xy), np.shape(read_xy))
# %%


def distance_all(dis):
    return np.sqrt(dis[:, 0, :]**2+dis[:, 1, :]**2)


spacings = np.linspace(50, 80-1, 20)  # 看不同间距下的误差
dis_all = []
for i in range(len(spacings)):
    out_xy = read_xy/32*spacings[i]
    dis_all.append(distance_all(input_xy-out_xy))
dis_all = np.array(dis_all)
dismean = np.mean(dis_all, axis=(1, 2))
plt.figure(figsize=(8, 8))
plt.plot(spacings, dismean)
# %%
# 误差随时间曲线
real_spa = 69#69#60
dis = distance_all(input_xy-read_xy/32*real_spa)
dis2 = dis/real_spa
plt.figure(figsize=(10, 6))
plt.plot(np.linspace(0, T-1, len(dis2.T)), dis2.T)
plt.hlines(0.2, 0, T-1)
print(np.mean(dis2, axis=1))
# %%
plt.figure(figsize=(10, 6))  # 平均误差随时间变化
plt.plot(np.linspace(0, T-2, len(dis2.T)), np.mean(dis2, axis=0))
plt.hlines(0.2, 0, T-2)
# 读GC放电数据-画放电spike图
# 加载spike数据
# %%
all_spike = analyse.read_rand_gc_spike(pars, result_dir, repeat0)
all_trian = [[] for _ in range(repeat0)]
for i in range(repeat0):
    all_trian[i] = analyse.time2trainxy(
        all_spike[i], T, pars['Nx'], pars['Ny'])
all_trian = np.array(all_trian)
# %%
# 轨迹与放电
displot = 1
ncell = 25
n_plot = 5
train = all_trian[n_plot]
target_x = all_trajectories[n_plot][0]
target_y = all_trajectories[n_plot][1]
# ndis = np.shape(all_trian)[3]//ncell
# my_slice=slice(None,50*120,displot)
# my_slice = slice(50*2, None, displot)
my_slice = slice(None, None, displot)
fig, ax = plt.subplots(5, 5, figsize=(9, 9))
for i in range(5):
    for j in range(5):
        firtrian = train[5*i, 4*j][my_slice]
        sptime = np.array(list(np.where(firtrian >= 1)))
#         sptime = sptime[sptime >= 100]
        ax[i, j].scatter(target_x[my_slice], target_y[my_slice],
                         color='black', alpha=0.1, s=0.1)  # spike图
        ax[i, j].scatter(target_x[sptime], target_y[sptime],
                         color='red', alpha=0.5, s=0.5)
#     for i in range(5):
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        ax[i, j].axis('equal')
plt.subplots_adjust(hspace=0.1, wspace=0.05)
plt.show()

# %%
