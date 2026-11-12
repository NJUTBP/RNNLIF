# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
import importlib
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
analyse = importlib.import_module('analyse')  # 同上
analyse = importlib.reload(analyse)
model = importlib.import_module('model')  # 同上
model = importlib.reload(model)
current_dir = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
# 参数
param_ranges = {

    'N_run': [104]
    # 可以添加更多参数及其取值范围
}
param_names = list(param_ranges.keys())
param_values = list(param_ranges.values())
assert all(len(values) == len(param_values[0])
           for values in param_values), "所有参数的长度必须一致"

params = {key: values[0] for key, values in param_ranges.items()}
folder_name = "_".join(
    [f"{key}_{value}" for key, value in params.items()])  # +'T='+str(T)
data_dir = os.path.join(
    current_dir, '..', 'rawdata', '3cell_fire', folder_name)
result_dir = os.path.join(
    current_dir, '..', 'figures', 'fig_long_gc', folder_name)
os.makedirs(result_dir, exist_ok=True)
# %%
Traj = np.load(os.path.join(data_dir, 'trajectory.npy'), allow_pickle=True)
# Count_loaded = np.load(os.path.join(result_dir2, 'Count.npy'), allow_pickle=True).item()
trE = analyse.load_sparse_matrix_int(data_dir, 'trE')  # 读放电序列数据
trConjp = analyse.load_sparse_matrix_int(data_dir, 'trConjp')  # 读放电序列数据
trConjn = analyse.load_sparse_matrix_int(data_dir, 'trConjn')  # 读放电序列数据
trI = analyse.load_sparse_matrix_int(data_dir, 'trI')  # 读放电序列数据
Tuning = np.load(os.path.join(data_dir, 'Tuning.npy'),
                 allow_pickle=True).item()
Count = np.load(os.path.join(data_dir, 'Count.npy'), allow_pickle=True).item()
# %%
cell_bin = np.shape(trE)[0]
len_time = np.shape(trE)[2]
nall = 16
nbin2 = 13
analyse.draw_spike(trE.reshape(cell_bin*cell_bin, len_time)
                   [::nbin2][:nall], Traj, 'E_spike', result_dir)
analyse.draw_spike(trConjp.reshape(cell_bin*cell_bin, len_time)
                   [::nbin2][:nall], Traj, 'Conjp_spike', result_dir)
analyse.draw_spike(trConjn.reshape(cell_bin*cell_bin, len_time)
                   [::nbin2][:nall], Traj, 'Conjn_spike', result_dir)
I_cellbinx = np.shape(trI)[0]
I_cellbiny = np.shape(trI)[1]
analyse.draw_spike(trI.reshape(I_cellbinx*I_cellbiny, len_time)
                   [::nbin2][:nall], Traj, 'I_spike', result_dir)
# %%
# 画放电图
map_bin = np.shape(Tuning['E']['rate'])[2]
analyse.drawmany_save(Tuning['E']['rate'].reshape(
    cell_bin*cell_bin, map_bin, map_bin)[::nbin2][:nall], 'rate_E', result_dir)
analyse.drawmany_save(Tuning['Conjp']['rate'].reshape(
    cell_bin*cell_bin, map_bin, map_bin)[::nbin2][:nall], 'rate_Conjp', result_dir)
analyse.drawmany_save(Tuning['Conjn']['rate'].reshape(
    cell_bin*cell_bin, map_bin, map_bin)[::nbin2][:nall], 'rate_Conjn', result_dir)
analyse.drawmany_save(Tuning['I']['rate'].reshape(
    int(cell_bin*cell_bin/4*3), map_bin, map_bin)[::nbin2][:nall], 'rate_I', result_dir)
# %%
map_bin = np.shape(Tuning['E']['hdv'])[2]
analyse.drawmany_save(Tuning['E']['hdv'].reshape(
    cell_bin*cell_bin, map_bin, map_bin)[::nbin2][:nall], 'hdv_E', result_dir)
analyse.drawmany_save(Tuning['Conjp']['hdv'].reshape(
    cell_bin*cell_bin, map_bin, map_bin)[::nbin2][:nall], 'hdv_Conjp', result_dir)
analyse.drawmany_save(Tuning['Conjn']['hdv'].reshape(
    cell_bin*cell_bin, map_bin, map_bin)[::nbin2][:nall], 'hdv_Conjn', result_dir)
analyse.drawmany_save(Tuning['I']['hdv'].reshape(
    int(cell_bin*cell_bin/4*3), map_bin, map_bin)[::nbin2][:nall], 'hdv_I', result_dir)
# %%
hdbins = np.shape(Tuning['E']['hd'])[2]
hdmax = np.max(Tuning['Conjp']['hd'])*0.8
analyse.drawHD_save(Tuning['E']['hd'].reshape(
    cell_bin*cell_bin, hdbins)[::nbin2][:nall], 'hd_E', result_dir, hdmax)
analyse.drawHD_save(Tuning['Conjp']['hd'].reshape(
    cell_bin*cell_bin, hdbins)[::nbin2][:nall], 'hd_Conjp', result_dir, hdmax)
analyse.drawHD_save(Tuning['Conjn']['hd'].reshape(
    cell_bin*cell_bin, hdbins)[::nbin2][:nall], 'hd_Conjn', result_dir, hdmax)
hdmax2 = np.max(Tuning['I']['hd'])
analyse.drawHD_save(Tuning['I']['hd'].reshape(
    int(cell_bin*cell_bin/4*3), hdbins)[::nbin2][:nall], 'hd_I', result_dir, hdmax2)

# %%
vbins = np.shape(Tuning['E']['v'])[2]
vmax = np.max(Tuning['E']['v'])*0.8
analyse.drawHD_save(Tuning['E']['v'].reshape(
    cell_bin*cell_bin, vbins)[::nbin2][:nall], 'v_E', result_dir, vmax)
analyse.drawHD_save(Tuning['Conjp']['v'].reshape(
    cell_bin*cell_bin, vbins)[::nbin2][:nall], 'v_Conjp', result_dir, vmax)
analyse.drawHD_save(Tuning['Conjn']['v'].reshape(
    cell_bin*cell_bin, vbins)[::nbin2][:nall], 'v_Conjn', result_dir, vmax)
vmax2 = np.max(Tuning['I']['v'])
analyse.drawHD_save(Tuning['I']['v'].reshape(
    int(cell_bin*cell_bin/4*3), vbins)[::nbin2][:nall], 'v_I', result_dir, vmax2)

# %%
# # 随速度总的放电率变化
# plt.figure(figsize=(10, 10))
# plt.plot(np.mean(Tuning['E']['v'].reshape(
#     cell_bin*cell_bin, vbins), axis=0), label='E')
# plt.plot(np.mean(Tuning['Conjp']['v'].reshape(
#     cell_bin*cell_bin, vbins), axis=0), label='Conjp')
# plt.plot(np.mean(Tuning['Conjn']['v'].reshape(
#     cell_bin*cell_bin, vbins), axis=0), label='Conjn')
# plt.plot(np.mean(Tuning['I']['v'].reshape(
#     int(cell_bin*cell_bin/4*3), vbins), axis=0))
# plt.legend()
# plt.ylim(0, None)

# plt.show()

# %%
plt.figure(figsize=(15, 10))

# 创建主轴
ax1 = plt.gca()

# 绘制前三条线（E, Conjp, Conjn）
ax1.plot(np.mean(Tuning['E']['v'].reshape(
    cell_bin*cell_bin, vbins), axis=0), label='GC', color='orange')
ax1.plot(np.mean(Tuning['Conjp']['v'].reshape(
    cell_bin*cell_bin, vbins), axis=0), label='Conjp', color='red')
ax1.plot(np.mean(Tuning['Conjn']['v'].reshape(
    cell_bin*cell_bin, vbins), axis=0), label='Conjn', color='blue')
ax1.set_ylim(0, 4)
# 设置 x 轴刻度和标签
x_ticks = np.linspace(0, 24-1, 5)  # 原始刻度位置
x_tick_labels = np.linspace(0, 0.4, len(x_ticks))  # 新的刻度标签
ax1.set_xticks(x_ticks)  # 设置刻度位置
ax1.set_xticklabels([f"{label:.1f}" for label in x_tick_labels])  # 设置刻度标签
# 设置主轴标签和图例
ax1.set_xlabel('速度(cm/s)')
ax1.set_ylabel('兴奋性神经元放电频率(Hz)')
ax1.legend(loc='upper left')
# 创建次轴
ax2 = ax1.twinx()

# 绘制第四条线（I），使用次轴
ax2.plot(np.mean(Tuning['I']['v'].reshape(
    int(cell_bin*cell_bin/4*3), vbins), axis=0), label='I', color='green')
ax2.set_ylim(10, 12)
# 设置次轴标签和图例
ax2.set_ylabel('抑制性神经元放电频率(Hz)')
ax2.legend(loc='upper right')

# 添加标题
plt.title('平均放电频率随速度变化曲线')

# 显示图形
# plt.show()
file_path = os.path.join(result_dir, 'mean_fir_v.png')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质

plt.close()
# 展示图形
# %%
