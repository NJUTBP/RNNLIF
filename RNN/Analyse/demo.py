# 读取数据
# %%
from scipy.stats import trim_mean
import numpy as np
import copy
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Path
import importlib
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)
current_dir = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
# 载入数据
folder_path = '../trian_rnn/rnn_data/epoch_170'
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)  # 数据为rnn0.rate_map，rnn0.hd_tuning
# rate_map,rate_count,hd_tuning,hd_count,v_tuning,v_count,HDV_tuning,HDV_count
# ,W_ih,W_hh,W_deco
N_cell = np.shape(rnn0.rate_map)[0]
W_hh_diag0 = copy.deepcopy(rnn0.W_hh)
np.fill_diagonal(W_hh_diag0, 0)
scores_dir = os.path.join(current_dir, 'data', 'scores')
os.makedirs(scores_dir, exist_ok=True)

# 读取得分数据
grid_scores = np.load(os.path.join(
    scores_dir, 'grid_scores.npy'), allow_pickle=True)
grid_stats = np.load(os.path.join(
    scores_dir, 'grid_stats.npy'), allow_pickle=True)
hd_scores = np.load(os.path.join(
    scores_dir, 'hd_scores.npy'), allow_pickle=True)
hd_stats = np.load(os.path.join(scores_dir, 'hd_stats.npy'), allow_pickle=True)
v_slop = np.load(os.path.join(scores_dir, 'v_slop.npy'), allow_pickle=True)
v_cov = np.load(os.path.join(scores_dir, 'v_cov.npy'), allow_pickle=True)
print('read scores')
# %%

# 计算网格得分
# grid_scores, grid_stats = func.getallGC(rnn0.rate_map)
grid_scores_file = os.path.join(scores_dir, 'grid_scores.npy')
grid_stats_file = os.path.join(scores_dir, 'grid_stats.npy')
# np.save(grid_scores_file, grid_scores)
# np.save(grid_stats_file, grid_stats)
grid_scores = np.load(grid_scores_file, allow_pickle=True)
grid_stats = np.load(grid_stats_file, allow_pickle=True)
# plt.hist(grid_scores,20)
# %%
hd_scores, hd_stats = func.getallHD(rnn0.hd_tuning)
hd_scores_file = os.path.join(scores_dir, 'hd_scores.npy')
hd_stats_file = os.path.join(scores_dir, 'hd_stats.npy')
# np.save(hd_scores_file, hd_scores)
# np.save(hd_stats_file, hd_stats)
# %%
v_slop, v_cov = func.getallV_slop(rnn0.v_tuning)
v_slop_file = os.path.join(scores_dir, 'v_slop.npy')
v_cov_file = os.path.join(scores_dir, 'v_cov.npy')
# np.save(v_slop_file, v_slop)
# np.save(v_cov_file, v_cov)


# %%
# 给单元分类
matrices = rnn0.HDV_tuning
hdvbin = np.shape(matrices)[1]*np.shape(matrices)[2]
zero_counts = [np.sum(matrix == 0) for matrix in matrices]  # 记录hdv调谐中放电为0的个数

use_cell = np.array([i for i in range(len(zero_counts))
                    if zero_counts[i] < 1])  # 速度方向空间中，15/16的区域全为0，就排除
# used_cell2=np.array([i for i in range(len(zero_counts)) if zero_counts[i]<=24*23])
in_used = np.zeros(len(zero_counts))
in_used[use_cell] = 1
cell_dir = os.path.join(current_dir, 'data', 'cellid')
os.makedirs(cell_dir, exist_ok=True)
print(use_cell.shape)
# np.save(os.path.join(cell_dir, 'use_cell.npy'), use_cell)
# %%
plt.figure(figsize=(5, 5))
plt.hist(zero_counts, 50)
# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
# 第一个子图
axs[0].hist(grid_scores[use_cell], 20)
axs[0].vlines(0.6, 0, np.max(axs[0].get_ylim()), colors='r')
axs[0].set_ylabel('单元数量')
axs[0].set_xlabel('网格得分')
# axs[0].set_title('所有单元')

# 第二个子图
axs[1].hist(hd_scores[use_cell], 20)  # 替换 'subset1' 为实际的数据键
axs[1].vlines(0.3, 0, np.max(axs[1].get_ylim()), colors='r')
axs[1].set_ylabel('单元数量')
axs[1].set_xlabel('头朝向得分')
# axs[1].set_title('子集1')

# 第三个子图
axs[2].hist(v_slop[use_cell], 20)  # 替换 'subset2' 为实际的数据键
axs[2].vlines(0, 0, np.max(axs[2].get_ylim()), colors='r')
axs[2].set_ylabel('单元数量')
axs[2].set_xlabel('速度斜率')
# axs[2].set_title('子集2')
plt.tight_layout()
plt.show()

# %%
# 单元得分之间的关系
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
# 第一个子图
axs[0].scatter(hd_scores[use_cell], v_slop[use_cell])
axs[0].set_xlabel('头朝向')
axs[0].set_ylabel('速度')
axs[0].axhline(y=0, color='r', linestyle='--', label='y = 0')

# 第二个子图
# 替换 'subset1' 为实际的数据键
axs[1].scatter(grid_scores[use_cell], hd_scores[use_cell])
axs[1].set_xlabel('网格')
axs[1].set_ylabel('头朝向')
# axs[1].set_title('子集1')

# 第三个子图
axs[2].scatter(grid_scores[use_cell], v_slop[use_cell])  # 替换 'subset2' 为实际的数据键
axs[2].set_xlabel('网格')
axs[2].set_ylabel('速度')
axs[2].axhline(y=0, color='r', linestyle='--', label='y = 0')
# axs[2].set_title('子集2')
plt.tight_layout()
plt.show()
# %%
# 网格细胞、头朝向的标准是什么。0.6gc/0.3hd
GC_high = np.where((grid_scores > 0.6) & (in_used == 1))[0]
HD_high = np.where((hd_scores > 0.3) & (in_used == 1))[0]  # 后续研究
Conj_cell = func.find_common(GC_high, HD_high)

GC_real = func.cut_common(GC_high, HD_high)
HD_real = func.cut_common(HD_high, GC_high)
None_real = func.cut_common(func.cut_common(use_cell, GC_high), HD_high)
print(GC_high.shape, HD_high.shape, Conj_cell.shape, None_real.shape)
# %%
labels = ['GC', 'Conj', 'HD', 'None']
sizes = [len(GC_real), len(Conj_cell), len(HD_real), len(None_real)]
plt.figure(figsize=(5, 5))
plt.pie(sizes, labels=labels,  autopct=lambda p: '{:.0f} ({:.1f}%)'.format(
    p * sum(sizes) / 100, p), startangle=90)
# for i, size in enumerate(sizes):
#     plt.text(x=0.5, y=0.5, s=str(size), color='white', fontsize=12, ha='center', va='center')
plt.title('单元分布')
plt.axis('equal')  # 使饼状图为正圆
plt.show()

# %%
# 求标准网格间距、朝向，得到每个网格细胞的相位差
# 计算所有网格间距
countcell = GC_high  # GC_high2#GC_high
print('len', len(countcell))

spc0, spc_valid = func.getspacing0(countcell, grid_stats)  # 间距好的GC
# spcing_cm, spc_cm = spcing0/50*220, spc0/50*220
print(len(spc_valid), len(spc0))
ori0, ori_valid = func.getori(countcell, grid_stats)  # 从放电图的角度
print(len(ori0), len(ori_valid))
# %%

all_valid = func.find_common(spc_valid, ori_valid)
GC_good = countcell[all_valid]
spcing_mean = trim_mean(spc0[all_valid], proportiontocut=0.25)
ori_mean = trim_mean(ori0[all_valid], proportiontocut=0.25)  # -13
# spcing_median = np.median(spc0[all_valid])
# ori_median = np.median(ori0[all_valid])
# %%
func.fix_phase00(0, 0, spcing_mean, ori_mean)
# %%##############################
# 标准网格细胞
bins_map = np.shape(rnn0.rate_map)[1]
rategood = func.goodGCbump(0, 0, spcing_mean, -30-ori_mean,  50)
rategood2 = func.goodGCbump(1, 2, spcing_mean, -30-ori_mean,  50)
rategood4 = func.goodGCbump(3, 6, spcing_mean, -30-ori_mean,  50)
# gc,sta=func.getallGC([rategood15,rategood16])

# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
# 第一个子图
axs[0].imshow(rategood)
axs[1].imshow(rategood2)
axs[2].imshow(rategood4)
# axs[1].imshow(rnn0.rate_map[GC_good][2])
# axs[2].imshow(rnn0.rate_map[countcell[ori_valid][ncel]])
# plt.show()
cC2 = func.crossCorrelation(np.expand_dims(rategood, axis=0), rategood)

# cC2 = func.crossCorrelation(
#     [rategood, rategood2, rategood4], rategood)  # 标准细胞与其他细胞的相关图
x_values2, y_values2 = func.detial_phase(cC2)
# %%
cC = func.crossCorrelation(rnn0.rate_map[GC_good], rategood)  # 标准细胞与其他细胞的相关图
x_values, y_values = func.detial_phase(cC)  # xy为相位
# x_values, y_values = func.fix_phase(
#     x_values, y_values, spcing_mean, ori_mean)
phase0 = np.array((x_values, y_values))
print(phase0[:, 10])
# %%
# 画图，相位分布图
# x = phase0[0, :]
# y = phase0[1, :]
x = real_phase_filter[0, :]
y = real_phase_filter[1, :]
plt.figure(figsize=(6, 6))
plt.scatter(x/(spcing_mean/2), y/(spcing_mean/2))
# plt.scatter(x, y)

hexagon_radius = 2/np.sqrt(3)
hexagon_center = (0, 0)
hexagon_angle = np.radians(-ori_mean)  # 主轴与y轴方向，逆时针为正 # 六边形对称轴与x轴的角度
# hexagon_angle = np.radians(30+ori_mean)
# 计算六边形的顶点坐标（通过旋转矩阵）
rotation_matrix = np.array([
    [np.cos(hexagon_angle), -np.sin(hexagon_angle)],
    [np.sin(hexagon_angle), np.cos(hexagon_angle)]
])
# 计算六边形的顶点坐标
hexagon_vertices = np.array([
    hexagon_center + np.dot(rotation_matrix, np.array(
        [hexagon_radius * np.cos(angle), hexagon_radius * np.sin(angle)]))
    for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False)
])
# 将六边形添加到图中
hexagon = Polygon(hexagon_vertices, closed=True,
                  edgecolor='red', linewidth=2, facecolor='none')
plt.gca().add_patch(hexagon)

plt.xlabel('X-相位')
plt.ylabel('Y-相位')
# plt.xlim(-1.5, 1.5)
# plt.ylim(-1.5, 1.5)
plt.show()
# %%
# 根据phase00求出标准相位，以每个神经元的标准相位得到的标准放电图，要求：求得自己的相位为0.
# 求以每个神经元为中心，求其他的相位，再求偏移
rategood00 = func.goodGCbump(0, 0, spcing_mean, -30-ori_mean,  50)
cC = func.crossCorrelation(rnn0.rate_map[GC_good], rategood)  # 标准细胞与其他细胞的相关图
x_values, y_values = func.detial_phase(cC)  # xy为相位
phase00 = np.array((x_values, y_values))
# %%
real_phase, self_phase = func.gc_realphase(
    rnn0.rate_map[GC_good], spcing_mean, ori_mean)
# %%
self_dis = np.sqrt(self_phase[0, :]**2+self_phase[0, :]**2)
phase_dis = np.sqrt(real_phase[0, :]**2+real_phase[1, :]**2)
good_phase_ind = np.where((self_dis < 0.2) & (
    phase_dis < spcing_mean/2*1.4))[0]
GC_good_phase = GC_good[good_phase_ind]
print(len(GC_good_phase))
real_phase_filter = real_phase[:, good_phase_ind]
self_phase_filter = self_phase[:, good_phase_ind]
# %%
current_dir = os.path.dirname(os.path.abspath(__file__))
pahse_dir = os.path.join(current_dir, 'data', 'pahse')
os.makedirs(pahse_dir, exist_ok=True)
# np.save(os.path.join(pahse_dir, 'GC_good_phase.npy'), GC_good_phase)
# np.save(os.path.join(pahse_dir, 'real_phase_filter.npy'), real_phase_filter)
# np.save(os.path.join(pahse_dir, 'self_phase_filter.npy'), self_phase_filter)
# cell_goodind=np.where((phase_dis<spcing_mean/2*1.2))[0]
# %%
self_dis_filter = np.sqrt(
    self_phase_filter[0, :]**2+self_phase_filter[0, :]**2)
phase_dis_filter = np.sqrt(
    real_phase_filter[0, :]**2+real_phase_filter[0, :]**2)
plt.figure(figsize=(6, 6))
plt.hist(self_dis_filter, 20)
# %%
np.mean(self_dis)

# %%
