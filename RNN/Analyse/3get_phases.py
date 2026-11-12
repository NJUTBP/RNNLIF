# 计算平均间距、方向-相位
# %%
import numpy as np
import matplotlib.pyplot as plt
import os
import importlib
from scipy.stats import trim_mean
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)
current_dir = os.path.dirname(os.path.abspath(__file__))

data_name = str(np.load('data_name.npy',  allow_pickle=True))
print(data_name)
# 载入数据
folder_path = os.path.join(
    current_dir, '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)

scores_dir = os.path.join(current_dir, 'data', data_name, 'scores')
cellid_dir = os.path.join(current_dir, 'data', data_name, 'cellid')
phases_dir = os.path.join(current_dir, 'data', data_name, 'phases')
os.makedirs(phases_dir, exist_ok=True)
# 加载细胞得分
grid_stats = np.load(os.path.join(
    scores_dir, 'grid_stats.npy'), allow_pickle=True)
# GC_high = np.load(os.path.join(
#     cellid_dir, 'GC_high.npy'), allow_pickle=True)
GC_real = np.load(os.path.join(
    cellid_dir, 'GC_real.npy'), allow_pickle=True)
# 计算方向与网格间距
countcell = GC_real  # GC_high  # GC_real  # GC_high2#GC_high#计算网格细胞相位，考虑全部的网格细胞，包括conj
print('len', len(countcell))
spc0, spc_valid = func.getspacing0(countcell, grid_stats)  # 间距好的GC
# spcing_cm, spc_cm = spcing0/50*220, spc0/50*220
print(len(spc_valid), len(spc0))
ori0, ori_valid = func.getori(countcell, grid_stats)  # 从放电图的角度


all_valid = func.find_common(spc_valid, ori_valid)
print(len(ori0), len(ori_valid), len(all_valid))  # 335个细胞在后面计算
GC_good = countcell[all_valid]
spcing_mean = trim_mean(spc0[all_valid], proportiontocut=0.25)
ori_mean = trim_mean(ori0[all_valid], proportiontocut=0.25)  # -13
print(spcing_mean, ori_mean)
np.save(os.path.join(phases_dir, 'spc_valid.npy'), spc0[all_valid])
np.save(os.path.join(phases_dir, 'ori_valid.npy'), ori0[all_valid])
np.save(os.path.join(phases_dir, 'spcing_mean.npy'), spcing_mean)
np.save(os.path.join(phases_dir, 'ori_mean.npy'), ori_mean)
# 粗糙的计算相位-phase00
rategood00 = func.goodGCbump(0, 0, spcing_mean, -30-ori_mean,  50)
cC = func.crossCorrelation(rnn0.rate_map[GC_good], rategood00)  # 标准细胞与其他细胞的相关图
x_values, y_values = func.detial_phase(cC)  # xy为相位
phase00 = np.array((x_values, y_values))  # 计算的时候要保证xy的顺序，最后要反过来，与ratemap一致
# phase00 = phase00[::-1, :]
# %%#-5.4,7.5=5
# rategood1 = func.goodGCbump(-5.4, 7.5, spcing_mean, -30-ori_mean,  50)
# rate_map = rnn0.rate_map[GC_good][5]
# cC1 = func.crossCorrelation(np.expand_dims(
#     rategood1, axis=0), rategood00)
# x_value1, y_value1 = func.detial_phase(cC1)
# print(x_value1, y_value1)
# plt.figure(figsize=(10, 10))
# plt.imshow(rategood1.T, origin='lower')
# plt.show()
# %%
# n_start = 0
# f_plot.drawmany(rnn0.rate_map[GC_good[n_start:n_start+9]])
# %%
# 精细地计算相位-real_phase，并得到GC_good_phase
real_phase, self_phase = func.gc_realphase(
    rnn0.rate_map[GC_good], spcing_mean, ori_mean)
# %%
# real_phase = np.load(os.path.join(
#     phases_dir, 'real_phase.npy'), allow_pickle=True)
# self_phase = np.load(os.path.join(
#     phases_dir, 'self_phase.npy'), allow_pickle=True)
# %%
# 排除自我相位大的，与real_phase大的

self_dis = np.sqrt(self_phase[0, :]**2+self_phase[0, :]**2)
phase_dis = np.sqrt(real_phase[0, :]**2+real_phase[1, :]**2)
good_phase_ind = np.where((self_dis < 0.2) & (
    phase_dis < spcing_mean/2*1.2))[0]

GC_good_phase = GC_good[good_phase_ind]
print('GC_good_phase', len(GC_good_phase))
real_phase_filter = real_phase[:, good_phase_ind]
self_phase_filter = self_phase[:, good_phase_ind]

x_values, y_values = func.fix_phase(
    real_phase_filter[0, :], real_phase_filter[1, :], spcing_mean, ori_mean)
real_phase_fixed = np.array((x_values, y_values))
# real_phase_filter = real_phase_filter[::-1, :]
# real_phase_fixed = real_phase_fixed[::-1, :]
# %%
# 保存数据-

np.save(os.path.join(phases_dir, 'rategood00.npy'), rategood00)
np.save(os.path.join(phases_dir, 'phase00.npy'), phase00)
np.save(os.path.join(phases_dir, 'GC_good.npy'), GC_good)
np.save(os.path.join(phases_dir, 'real_phase.npy'), real_phase_filter)
np.save(os.path.join(phases_dir, 'real_phase_fixed.npy'), real_phase_fixed)
np.save(os.path.join(phases_dir, 'self_phase.npy'), self_phase_filter)
np.save(os.path.join(phases_dir, 'GC_good_phase.npy'), GC_good_phase)

# %%
# plt.figure(figsize=(10, 10))  # 画图##################################
# plt.scatter(W_dis[cell, :, 3], W_dis[cell, :, 4], c=W_dis[5, :, 1])
# plt.hist(ori0, 20)
# plt.hist(spc0, 20)

# %%
