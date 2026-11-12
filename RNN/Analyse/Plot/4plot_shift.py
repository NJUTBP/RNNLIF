# 看网格细胞连接之间的偏移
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
    current_dir, '..', "figures", data_name, '4shift')  # 图片保存位置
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
# %%
# 图1，权重连接与相位差成负相关
W_dis = np.load(os.path.join(
    weight_shift_dir, 'W_dis.npy'), allow_pickle=True)
regression = np.load(os.path.join(
    weight_shift_dir, 'regression.npy'), allow_pickle=True)  # 网格得分高
spcing_mean = np.load(os.path.join(
    phases_dir, 'spcing_mean.npy'), allow_pickle=True)
ori_mean = np.load(os.path.join(
    phases_dir, 'ori_mean.npy'), allow_pickle=True)
print(np.shape(W_dis))
plt.figure(figsize=(10, 10))  # 画图##################################
plt.scatter(W_dis[:, :, 0]/spcing_mean, W_dis[:, :, 1], s=0.1)
x_line = np.linspace(0, 0.6, 50)
plt.plot(x_line, regression[0]*x_line+regression[1],
         color='red', label="Fitted curve")
plt.xlabel('相位差')
plt.ylabel('连接权重')
plt.legend()
filename = data_name+'-' + '1weight_dphase' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
# 图2，求出来的shift角度分布，大小分布
shift_angles = np.load(os.path.join(
    weight_shift_dir, 'shift_angles.npy'), allow_pickle=True)
shift_dis = np.load(os.path.join(
    weight_shift_dir, 'shift_dis.npy'), allow_pickle=True)
GC_shift = np.load(os.path.join(
    weight_shift_dir, 'GC_shift.npy'), allow_pickle=True)

real_phase = np.load(os.path.join(
    phases_dir, 'real_phase_fixed.npy'), allow_pickle=True)
GC_good_phase = np.load(os.path.join(
    phases_dir, 'GC_good_phase.npy'), allow_pickle=True)
shiftgood_ind = func.find_indices(GC_good_phase, GC_shift)  # 有偏移在好相位的索引
plt.figure(figsize=(10, 10))  # 画图-相位分布情况
plt.scatter(shift_dis*np.cos(shift_angles)/spcing_mean,
            shift_dis*np.sin(shift_angles)/spcing_mean)
plt.axis('equal')
plt.title('偏移分布')
plt.xlabel('X-相位')
plt.ylabel('Y-相位')
filename = data_name+'-' + '2shift' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()

plt.figure(figsize=(12, 10))  # 画图##################################
fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].hist(shift_angles/np.pi*180)
axs[0].set_ylabel('单元数量')
axs[0].set_xlabel('偏移角度(度)')
axs[1].hist(shift_dis/spcing_mean)
axs[1].set_ylabel('单元数量')
axs[1].set_xlabel('偏移大小')
filename = data_name+'-' + 'shift_dis_angle' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# plt.hist(shift_angles, 20)
# plt.hist(shift_dis, 20)
# plt.hist(shift_dis_rand, 20)
# 不同相位角度
scatter = plt.scatter(real_phase[0, :][shiftgood_ind]/spcing_mean,
                      real_phase[1, :][shiftgood_ind]/spcing_mean,
                      c=shift_angles, cmap='hsv_r', s=200)

colorbar = plt.colorbar(scatter)
colorbar.set_label('偏移方向')  # 将 'Your Label Here' 替换成你想要的colorbar的标签
plt.xlabel('X-相位')
plt.ylabel('Y-相位')
plt.title('偏移方向与相位的关系')
filename = data_name+'-' + '3shift_angles' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
# 求偏移过程的细节
GC_good_phase = np.load(os.path.join(
    phases_dir, 'GC_good_phase.npy'), allow_pickle=True)
diff_phase = np.load(os.path.join(
    weight_shift_dir, 'diff_phase.npy'), allow_pickle=True)
allpopt = np.load(os.path.join(
    weight_shift_dir, 'allpopt.npy'), allow_pickle=True)
contcell = GC_good_phase
hh_ind = rnn0.W_hh[contcell, :][:, contcell].T
filtered_rows = []
for i, row in enumerate(hh_ind):
    # 移除第 i 个元素（即 i == j 的位置）
    filtered_row = np.delete(row, i)
    # 将处理后的行添加到列表中
    filtered_rows.append(filtered_row)
hh_ind_cut = np.array(filtered_rows)

# 以每个神经元自己为中心，再拟合求其他神经元的相位
plt.figure(figsize=(15, 10))
cell = 1
x_end = allpopt[cell][1] * np.cos(allpopt[cell][2])
y_end = allpopt[cell][1] * np.sin(allpopt[cell][2])

# plt.colorbar()
X, Y, Z = func.generate_parabola_points(
    allpopt[cell], num_points=100, radius_range=(0, 1.2))
X, Y = X/2, Y/2
minW = np.min(hh_ind_cut[cell, :])
maxW = np.max(hh_ind_cut[cell, :])
print(minW, maxW, np.min(Z), np.max(Z))
Z = Z*(maxW-minW)+minW
print('z', np.min(Z), np.max(Z))
contour_levels = np.linspace(Z.min(), Z.max(), 10)
cf = plt.contourf(X, Y, Z, levels=contour_levels, cmap='inferno', alpha=0.3)
# plt.scatter(allpopt[cell][1]*np.cos(allpopt[cell][2]),
#             allpopt[cell][1]*np.sin(allpopt[cell][2]), c='r')
plt.annotate('',
             xy=(x_end, y_end),  # 箭头终点
             xytext=(0, 0),      # 箭头起点
             arrowprops=dict(arrowstyle="->", lw=2, color='red'),  # 箭头样式
             )
plt.axhline(0, color='black', linewidth=1)  # Y轴
plt.xlabel('X-相位')
plt.ylabel('Y-相位')
plt.axvline(0, color='black', linewidth=1)  # X轴
diff_phase = diff_phase/spcing_mean
scatter2 = plt.scatter(diff_phase[cell, :, 0], diff_phase[cell,
                                                          :, 1], c=hh_ind_cut[cell, :], s=50)
# 添加第一个颜色条
colorbar1 = fig.colorbar(cf)
colorbar1.set_label('拟合抛物线值')

colorbar = plt.colorbar(scatter2)
colorbar.set_label('连接权重')
plt.axis('equal')

filename = data_name+'-' + '4fit' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# cbar = plt.colorbar(cf)
# cbar.set_label('拟合值')
# %%
