# %%
import os
import numpy as np
import sys
import importlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Path
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)

data_name = str(np.load('data_name.npy',  allow_pickle=True))
print(data_name)
folder_path_fig = os.path.join(
    current_dir, '..', "figures", data_name, '6HD2GC')  # 图片保存位置
if not os.path.exists(folder_path_fig):
    os.makedirs(folder_path_fig, exist_ok=True)

# 载入数据
folder_path = os.path.join(
    current_dir, '..', '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)  # rnn全部数据
# rate_map,rate_count,hd_tuning,hd_count,v_tuning,v_count,HDV_tuning,HDV_count,
# W_ih,W_hh,W_deco
scores_dir = os.path.join(current_dir, '..', 'data',
                          data_name, 'scores')  # 注意路径
cellid_dir = os.path.join(current_dir, '..', 'data', data_name, 'cellid')
phases_dir = os.path.join(current_dir, '..', 'data', data_name,  'phases')
weight_shift_dir = os.path.join(
    current_dir, '..', 'data', data_name, 'weight_shift')
HDV_input_dir = os.path.join(
    current_dir, '..', 'data', data_name, 'HDV_input')

hd2gc_dir = os.path.join(current_dir, '..', 'data', data_name, 'hd2gc')


GC_good_phase = np.load(os.path.join(
    phases_dir, 'GC_good_phase.npy'), allow_pickle=True)
real_phase = np.load(os.path.join(
    phases_dir, 'real_phase.npy'), allow_pickle=True)
HD_real = np.load(os.path.join(
    cellid_dir, 'HD_real.npy'), allow_pickle=True)
Periodic_cell = np.load(os.path.join(
    cellid_dir, 'Periodic_cell.npy'), allow_pickle=True)  # 周期性
Unperiodic_cell = np.load(os.path.join(
    cellid_dir, 'Unperiodic_cell.npy'), allow_pickle=True)
# %%# %%看HD对网格的连接权重，在相位上看

n_start = 0
plt_cell = func.find_common(HD_real, Periodic_cell)
hh_GCget = rnn0.W_hh[GC_good_phase, :][:, plt_cell]

filename = data_name+'-' + 'band_cell_ratemap' + ".png"  # 如 "J
# f_plot.drawmany_save(rnn0.rate_map[Conj_cell[:25]],  filename, folder_path_fig)
f_plot.drawmany_save(
    rnn0.rate_map[plt_cell[n_start:n_start+9]],  filename, folder_path_fig)
# f_plot.drawmany(rnn0.rate_map[plt_cell[n_start:n_start+9]])
# f_plot.drawHD(rnn0.hd_tuning[plt_cell[n_start:n_start+9]])
fig, axs = plt.subplots(3, 3, figsize=(15, 15))

for i, ax in enumerate(axs.flat):
    n_hd = i+n_start
    if i > 16:  # 如果n_hd超过了范围，则停止绘图
        break
    x = real_phase[0, :]
    y = real_phase[1, :]

    scatter = ax.scatter(x, y, c=hh_GCget[:, n_hd], s=200)
    # ax.set_title(f'n_hd = {n_hd}')
    # fig.colorbar(scatter, ax=ax)
fig.suptitle('条带状头朝细胞对不同相位网格细胞的连接情况')
plt.tight_layout()
# plt.show()
filename = data_name+'-' + '1bandHD2GC_phase' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%看一个hd对不同偏好角度网格的连接
HD_p2 = np.load(os.path.join(
    hd2gc_dir, 'HD_p2.npy'), allow_pickle=True)  # 周期性
HD_n2 = np.load(os.path.join(
    hd2gc_dir, 'HD_n2.npy'), allow_pickle=True)
GC_shift = np.load(os.path.join(
    weight_shift_dir, 'GC_shift.npy'), allow_pickle=True)
shift_angles = np.load(os.path.join(
    weight_shift_dir, 'shift_angles.npy'), allow_pickle=True)
print(len(HD_p2), len(HD_n2))
n_start = 0
# plt_cell = func.find_common(HD_n2, Periodic_cell)  # SP_small
plt_cell = HD_n2
cell_shift = GC_shift
hh_GCshiftget = rnn0.W_hh[cell_shift, :][:, plt_cell]
filename = data_name+'-' + 'nHD_rate' + ".png"  # 如 "J
# f_plot.drawmany_save(rnn0.rate_map[Conj_cell[:25]],  filename, folder_path_fig)
f_plot.drawmany_save(
    rnn0.rate_map[plt_cell[n_start:n_start+9]],  filename, folder_path_fig)
filename = data_name+'-' + 'nHD_HD' + ".png"  # 如 "J
# f_plot.drawmany_save(rnn0.rate_map[Conj_cell[:25]],  filename, folder_path_fig)
f_plot.drawHD_save(
    rnn0.hd_tuning[plt_cell[n_start:n_start+9]],  filename, folder_path_fig)

# f_plot.drawmany(rnn0.rate_map[plt_cell[n_start:n_start+9]])
# f_plot.drawHD(rnn0.hd_tuning[plt_cell[n_start:n_start+9]])
fig, axs = plt.subplots(3, 3, figsize=(15, 15))

for i, ax in enumerate(axs.flat):
    n_hd = i+n_start
    if i > 9:  # 如果n_hd超过了范围，则停止绘图
        break
    x = shift_angles
    scatter = ax.scatter(x, hh_GCshiftget[:, n_hd], s=100)
    # ax.set_title(f'n_hd = {n_hd}')
    # fig.colorbar(scatter, ax=ax)
fig.suptitle('受速度抑制的头朝细胞对不同偏好方向网格细胞的连接情况')
plt.tight_layout()
# plt.show()
filename = data_name+'-' + '2nHD2GC_shift' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%拟合HD对GC的连接
diff_Dirp = np.load(os.path.join(
    hd2gc_dir, 'diff_Dirp.npy'), allow_pickle=True)  # 周期性
diff_Dirn = np.load(os.path.join(
    hd2gc_dir, 'diff_Dirn.npy'), allow_pickle=True)
hhGCgetHDp = np.load(os.path.join(
    hd2gc_dir, 'hhGCgetHDp.npy'), allow_pickle=True)  # 周期性
hhGCgetHDn = np.load(os.path.join(
    hd2gc_dir, 'hhGCgetHDn.npy'), allow_pickle=True)
popt0 = np.load(os.path.join(
    hd2gc_dir, 'popt0.npy'), allow_pickle=True)  # 周期性
popt1 = np.load(os.path.join(
    hd2gc_dir, 'popt1.npy'), allow_pickle=True)

x_data = diff_Dirp.ravel()  # /180
y_data = hhGCgetHDp.ravel()  # * 10
x_data1 = diff_Dirn.ravel()  # /180
y_data1 = hhGCgetHDn.ravel()  # * 10
x = np.linspace(-1, 1, 100)
# y = func.gauss2(x, *popt0)
# y1 = func.gauss2(x, *popt1)
y = func.gauss(x, *popt0)/10
y1 = func.gauss(x, *popt1)/10
x = x*180
fig, axs = plt.subplots(1, 2, figsize=(16, 8))
axs[0].scatter(x_data, y_data, s=20, label='Data')
axs[0].plot(x, y, c='r', label='Fit')
axs[0].set_ylabel('连接权重')
axs[0].set_xlabel('角度差(度)')
axs[0].set_title('速度兴奋头朝向对网格细胞的连接')
axs[0].set_xticks([-180, -90, 0, 90, 180])
axs[0].legend()
# plt.xlabel('角度差(deg)')
axs[1].scatter(x_data1, y_data1, s=20, label='Data')
axs[1].plot(x, y1, c='r', label='Fit')
axs[1].set_ylabel('连接权重')
axs[1].set_xlabel('角度差(度)')
axs[1].set_title('速度抑制头朝向对网格细胞的连接')
axs[1].set_xticks([-180, -90, 0, 90, 180])
axs[1].legend()
# plt.show()

filename = data_name+'-' + '3pnHD2GC' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
# f_plot.drawmany(rnn0.rate_map[HD_p2])

# %%
filename = data_name+'-' + '受速度兴奋的头朝向几乎都是bandcell' + ".png"  # 如 "J
# f_plot.drawmany_save(rnn0.rate_map[Conj_cell[:25]],  filename, folder_path_fig)
f_plot.drawmany_save(
    rnn0.rate_map[HD_p2],  filename, folder_path_fig)

# %%
