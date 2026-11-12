# 计算正负hd到GC的连接。1.先给HD分类，2.求出HD方向与GC——shift方向3.拟合出连接权重曲线
# %%
# HD到GC的连接，条带状细胞对网格连接。
# 2.非条带分成速度正负两类，对网格连接
from scipy.optimize import curve_fit
import numpy as np
import matplotlib.pyplot as plt
import copy
import os
import importlib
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
weight_shift_dir = os.path.join(current_dir, 'data', data_name, 'weight_shift')

hd2gc_dir = os.path.join(current_dir, 'data', data_name, 'hd2gc')
os.makedirs(hd2gc_dir, exist_ok=True)
GC_good_phase = np.load(os.path.join(
    phases_dir, 'GC_good_phase.npy'), allow_pickle=True)
# phase00 = np.load(os.path.join(
#     phases_dir, 'phase00.npy'), allow_pickle=True)

real_phase = np.load(os.path.join(
    phases_dir, 'real_phase.npy'), allow_pickle=True)
GC_shift = np.load(os.path.join(
    weight_shift_dir, 'GC_shift.npy'), allow_pickle=True)
shift_angles = np.load(os.path.join(
    weight_shift_dir, 'shift_angles.npy'), allow_pickle=True)
# fir_big = np.load(os.path.join(
#     cellid_dir, 'fir_big.npy'), allow_pickle=True)
HD_high = np.load(os.path.join(
    cellid_dir, 'HD_high.npy'), allow_pickle=True)
HD_real = np.load(os.path.join(
    cellid_dir, 'HD_real.npy'), allow_pickle=True)
GC_real = np.load(os.path.join(
    cellid_dir, 'GC_real.npy'), allow_pickle=True)
Conj_cell = np.load(os.path.join(
    cellid_dir, 'Conj_cell.npy'), allow_pickle=True)
grid_scores = np.load(os.path.join(
    scores_dir, 'grid_scores.npy'), allow_pickle=True)
hd_scores = np.load(os.path.join(
    scores_dir, 'hd_scores.npy'), allow_pickle=True)
use_cell = np.load(os.path.join(
    cellid_dir, 'use_cell.npy'), allow_pickle=True)
# SP_big = np.load(os.path.join(
#     cellid_dir, 'SP_big.npy'), allow_pickle=True)#放电稀疏系数
# SP_small = np.load(os.path.join(
#     cellid_dir, 'SP_small.npy'), allow_pickle=True)
Periodic_cell = np.load(os.path.join(
    cellid_dir, 'Periodic_cell.npy'), allow_pickle=True)  # 周期性
Unperiodic_cell = np.load(os.path.join(
    cellid_dir, 'Unperiodic_cell.npy'), allow_pickle=True)
fft_power = np.load(os.path.join(
    cellid_dir, 'fft_power.npy'), allow_pickle=True)
sparsity = np.load(os.path.join(
    cellid_dir, 'sparsity.npy'), allow_pickle=True)
in_used = np.zeros(len(grid_scores))  # 23/24=1275-3/4=1127
in_used[use_cell] = 1

# %%
# GC_high2 = np.where((grid_scores > 1) & (in_used == 1))[0]
# hd_high2 = np.where((hd_scores > 0.5) & (in_used == 1))[0]
# GC_count = func.find_common(GC_shift, GC_high2)
# GC_shift  # func.find_common(GC_shift, GC_real)
# GC_shift  # func.find_common(GC_shift, fir_big)
# cell_phase = GC_good_phase
GC_count = GC_shift  # func.find_common(GC_shift, GC_high2)
# GC_slice = func.find_indices(GC_shift, GC_count)

shift_gc = shift_angles/np.pi*180
# shift_gc = shift_gc[GC_slice]
# print(len(GC_shift), len(GC_count), len(hd_high2))
# 将HD分为两类得到速度兴奋、速度抑制HD[HD_p,HD_n].后续分别计算其到GC的权重
# hd_high2  # func.cut_common(HD_high)# HD_real  # HD_high  # 分成p,n
# func.find_common(HD_real, fir_big)  # Conj_cell  # # HD_real
hdcell = HD_real
hdsc_hd, _ = func.getallHDdir(
    rnn0.hd_tuning[hdcell])  # 方向分配是【0+90+180到-180+-90+0】

vslop_hd, vsta_hd = func.getallV_slop(rnn0.v_tuning[hdcell])
# vslophd,vsohd=nihe(nor_v[hdcell])
# ind_p = np.where(vslop_hd > 0.005)[0]
# ind_n = np.where(vslop_hd < -0.005)[0]
# HD_p = hdcell[ind_p]  # 存在分类阈值问题
# HD_n = hdcell[ind_n]
# print(len(GC_count), len(hdcell), len(HD_p), len(HD_n))
# dir_p = func.stat_get_hddir(hdsc_hd, ind_p)
# dir_n = func.stat_get_hddir(hdsc_hd, ind_n)


# n_hd = 6
# plt.figure(figsize=(10, 10))
# x = real_phase[0, :]
# y = real_phase[1, :]
# plt.scatter(x, y, c=hh_GCget[:, n_hd], s=200)
# %%# %%看HD对网格的连接权重，在相位上看
# n_start = 0
# # plt_cell = func.find_common(HD_n, SP_small)
# # plt_cell = func.find_common(HD_p, Periodic_cell)
# plt_cell = func.find_common(hdcell, Periodic_cell)
# hh_GCget = rnn0.W_hh[GC_good_phase, :][:, plt_cell]
# f_plot.drawmany(rnn0.rate_map[plt_cell[n_start:n_start+9]])

# fig, axs = plt.subplots(3, 3, figsize=(15, 15))

# for i, ax in enumerate(axs.flat):
#     n_hd = i+n_start
#     if i > 9:  # 如果n_hd超过了范围，则停止绘图
#         break
#     x = real_phase[0, :]
#     y = real_phase[1, :]

#     scatter = ax.scatter(x, y, c=hh_GCget[:, n_hd], s=200)
#     # ax.set_title(f'n_hd = {n_hd}')
#     # fig.colorbar(scatter, ax=ax)

# plt.tight_layout()
# plt.show()
# %%看一个hd对不同偏好角度网格的连接
# n_start = 0
# plt_cell = func.find_common(HD_p, Periodic_cell)  # SP_small
# plt_cell = HD_p2
# cell_shift = GC_shift
# hh_GCshiftget = rnn0.W_hh[cell_shift, :][:, plt_cell]
# f_plot.drawmany(rnn0.rate_map[plt_cell[n_start:n_start+9]])
# f_plot.drawHD(rnn0.hd_tuning[plt_cell[n_start:n_start+9]])
# fig, axs = plt.subplots(3, 3, figsize=(15, 15))

# for i, ax in enumerate(axs.flat):
#     n_hd = i+n_start
#     if i > 9:  # 如果n_hd超过了范围，则停止绘图
#         break
#     x = shift_angles

#     scatter = ax.scatter(x, hh_GCshiftget[:, n_hd], s=200)
#     # ax.set_title(f'n_hd = {n_hd}')
#     # fig.colorbar(scatter, ax=ax)

# plt.tight_layout()
# plt.show()
# %%
ind_p2 = np.where((vslop_hd > 0.005) & (fft_power[hdcell] < 14))[0]
ind_n2 = np.where((vslop_hd < -0.005) & (fft_power[hdcell] < 14))[0]
# ind_p2 = np.where((vslop_hd > 0.005) & (sparsity[hdcell] < 0.45))[0]
# ind_n2 = np.where((vslop_hd < -0.005) & (sparsity[hdcell] < 0.45))[0]

HD_p2 = hdcell[ind_p2]  # 存在分类阈值问题
HD_n2 = hdcell[ind_n2]
print(len(GC_count), len(hdcell), len(HD_p2), len(HD_n2))
dir_p = func.stat_get_hddir(hdsc_hd, ind_p2)
dir_n = func.stat_get_hddir(hdsc_hd, ind_n2)

diff_Dirp = np.subtract.outer(shift_gc, dir_p)  # 计算hd放电与网格偏好方向之差
diff_Dirp = np.mod(diff_Dirp + 180, 360) - 180
diff_Dirn = np.subtract.outer(shift_gc, dir_n)  # 计算hd放电与网格偏好方向之差
diff_Dirn = np.mod(diff_Dirn + 180, 360) - 180

hhGCgetHDp = copy.deepcopy(rnn0.W_hh[GC_count, :][:, HD_p2])
hhGCgetHDn = copy.deepcopy(rnn0.W_hh[GC_count, :][:, HD_n2])
# hhGCgetHDp = func.normalize_rows_minmax(hhGCgetHDp)
# hhGCgetHDn = func.normalize_rows_minmax(hhGCgetHDn)
x_data = diff_Dirp.ravel()/180
y_data = hhGCgetHDp.ravel() * 10
# popt0, pcov0 = curve_fit(func.gauss2, x_data, y_data, p0=[0.1,  -1, 0])
popt0, pcov0 = curve_fit(func.gauss, x_data, y_data, p0=[0.2, 0,  0.5, -0.1])
x_data1 = diff_Dirn.ravel()/180
y_data1 = hhGCgetHDn.ravel() * 10
# popt1, pcov1 = curve_fit(func.gauss2, x_data1, y_data1, p0=[-0.1, 1, -0.5])
popt1, pcov1 = curve_fit(func.gauss, x_data1, y_data1, p0=[-0.4, 0, 1, 0.5])
print(popt0, popt1)
np.save(os.path.join(hd2gc_dir, 'HD_p2.npy'), HD_p2)
np.save(os.path.join(hd2gc_dir, 'HD_n2.npy'), HD_n2)
np.save(os.path.join(hd2gc_dir, 'diff_Dirp.npy'), diff_Dirp)
np.save(os.path.join(hd2gc_dir, 'diff_Dirn.npy'), diff_Dirn)
np.save(os.path.join(hd2gc_dir, 'hhGCgetHDp.npy'), hhGCgetHDp)
np.save(os.path.join(hd2gc_dir, 'hhGCgetHDn.npy'), hhGCgetHDn)
np.save(os.path.join(hd2gc_dir, 'popt0.npy'), popt0)
np.save(os.path.join(hd2gc_dir, 'popt1.npy'), popt1)
np.save(os.path.join(hd2gc_dir, 'pcov0.npy'), popt0)
np.save(os.path.join(hd2gc_dir, 'pcov1.npy'), popt1)

# %%
# plt.figure(figsize=(10, 10))  # 画图##################################
# # plt.hist(dir_n)
# plt.hist(vslop_hd, 50)
# ncell_hd = len(vslop_hd)
# vslop_hd_sort = np.sort(vslop_hd)
# print(len(vslop_hd))  # , vslop_hd_sort[74-20], vslop_hd_sort[74+20])
# %%
# pcell = HD_p
# f_plot.drawmany(rnn0.rate_map[pcell])
# f_plot.drawHDp(rnn0.hd_tuning[pcell], 0.2)
# # f_plot.drawHD(rnn0.hd_tuning[pcell])
# f_plot.drawHD(rnn0.v_tuning[pcell])
# f_plot.drawmanyT(rnn0.HDV_tuning[pcell])
# %%
x = np.linspace(min(x_data), max(x_data), 100)
# y = func.gauss2(x, *popt0)
# y1 = func.gauss2(x, *popt1)
y = func.gauss(x, *popt0)
y1 = func.gauss(x, *popt1)
fig, axs = plt.subplots(1, 2, figsize=(8, 4))
axs[0].scatter(x_data, y_data, s=5, label='Data')
axs[0].plot(x, y, c='r', label='Fit')
# plt.xlabel('角度差(deg)')
axs[1].scatter(x_data1, y_data1, s=5, label='Data')
axs[1].plot(x, y1, c='r', label='Fit')
plt.show()
# %%看放电图是什么样的，相位是什么样的
# n_start = 0
# f_plot.drawmany(rnn0.rate_map[GC_good_phase[n_start:n_start+9]])
# plt.figure(figsize=(10, 10))
# x = real_phase[0, n_start:n_start+9]  # 只取前9个元素
# y = real_phase[1, n_start:n_start+9]
# # x = phase00[0, n_start:n_start+9]  # 只取前9个元素
# # y = phase00[1, n_start:n_start+9]
# scatter = plt.scatter(x, y, s=20)

# 添加编号文本
# for i in range(len(x)):
#     plt.text(x[i], y[i], str(i), color="red", fontsize=20)

# plt.colorbar(scatter)
# plt.title(f'n_hd = {n_hd}')
# plt.show()

# %%
