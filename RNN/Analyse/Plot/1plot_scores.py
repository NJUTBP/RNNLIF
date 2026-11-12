# 1.单元得分分布，饼图
# %%
import os
import numpy as np
import sys
import importlib
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)

# data_name = '1epoch_166'
# os.path.join(phases_dir, 'spc_valid.npy')
# np.save(os.path.join('Plot', 'data_name.npy'), data_name)
# np.save('data_name.npy', data_name)
data_name = str(np.load('data_name.npy',  allow_pickle=True))
print(data_name)
print(data_name)
folder_path_fig = os.path.join(
    current_dir, '..', "figures", data_name, '1fig_score_cell')  # 保存位置
if not os.path.exists(folder_path_fig):
    os.makedirs(folder_path_fig, exist_ok=True)


# 载入数据
folder_path = os.path.join(
    current_dir, '..', '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)  # rnn全部数据
# rate_map,rate_count,hd_tuning,hd_count,v_tuning,v_count,HDV_tuning,HDV_count
scores_dir = os.path.join(current_dir, '..', 'data',
                          data_name, 'scores')  # 注意路径
cellid_dir = os.path.join(current_dir, '..', 'data',  data_name, 'cellid')
# 加载细胞得分
grid_scores = np.load(os.path.join(
    scores_dir, 'grid_scores.npy'), allow_pickle=True)
grid_stats = np.load(os.path.join(
    scores_dir, 'grid_stats.npy'), allow_pickle=True)
hd_scores = np.load(os.path.join(
    scores_dir, 'hd_scores.npy'), allow_pickle=True)
hd_stats = np.load(os.path.join(
    scores_dir, 'hd_stats.npy'), allow_pickle=True)
v_slops = np.load(os.path.join(
    scores_dir, 'v_slops.npy'), allow_pickle=True)
v_stats = np.load(os.path.join(
    scores_dir, 'v_stats.npy'), allow_pickle=True)

# 细胞分类
use_cell = np.load(os.path.join(
    cellid_dir, 'use_cell.npy'), allow_pickle=True)
GC_high = np.load(os.path.join(
    cellid_dir, 'GC_high.npy'), allow_pickle=True)  # 网格得分高
HD_high = np.load(os.path.join(
    cellid_dir, 'HD_high.npy'), allow_pickle=True)
Conj_cell = np.load(os.path.join(
    cellid_dir, 'Conj_cell.npy'), allow_pickle=True)
GC_real = np.load(os.path.join(
    cellid_dir, 'GC_real.npy'), allow_pickle=True)  # 纯网格
HD_real = np.load(os.path.join(
    cellid_dir, 'HD_real.npy'), allow_pickle=True)
None_real = np.load(os.path.join(
    cellid_dir, 'None_real.npy'), allow_pickle=True)
# 1.得分分布##########################################################
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
# 第一个子图
axs[0].hist(grid_scores[use_cell], 20)
axs[0].vlines(0.6, 0, np.max(axs[0].get_ylim()), colors='r')
axs[0].set_ylabel('单元数量')
axs[0].set_xlabel('网格得分')
# x_min, x_max = axs[0].get_xlim()

# 手动设置更多的刻度
new_xticks = np.linspace(-0.5, 1.5, 5)  # 生成10个均匀分布的刻度
axs[0].set_xticks(new_xticks)
# axs[0].set_title('所有单元')

# 第二个子图
axs[1].hist(hd_scores[use_cell], 20)  # 替换 'subset1' 为实际的数据键
axs[1].vlines(0.3, 0, np.max(axs[1].get_ylim()), colors='r')
axs[1].set_ylabel('单元数量')
axs[1].set_xlabel('头朝向得分')
# axs[1].set_title('子集1')

# 第三个子图

axs[2].hist(v_slops[use_cell], 40)  # 替换 'subset2' 为实际的数据键
bmax = np.max(axs[2].get_ylim())
# axs[2].vlines(0.005, 0, bmax, colors='r')
# axs[2].vlines(-0.005, 0, bmax, colors='r')
axs[2].vlines(0, 0, np.max(axs[2].get_ylim()), colors='r')
axs[2].set_ylabel('单元数量')
axs[2].set_xlabel('速度调谐斜率')
# axs[2].set_title('子集2')
plt.tight_layout()

filename = data_name+'-' + '3scores' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()


# 2.单元得分之间的关系#################################################
fig, axs = plt.subplots(1, 3, figsize=(18, 6))
# 第一个子图
axs[0].scatter(hd_scores[use_cell], v_slops[use_cell])
axs[0].set_xlabel('头朝向得分')
axs[0].set_ylabel('速度调谐斜率')
axs[0].axhline(y=0, color='r', linestyle='--', label='y = 0')

# 第二个子图
# 替换 'subset1' 为实际的数据键
axs[1].scatter(grid_scores[use_cell], hd_scores[use_cell])
axs[1].set_xlabel('网格得分')
axs[1].set_ylabel('头朝向得分')
# axs[1].set_title('子集1')

# 第三个子图
# 替换 'subset2' 为实际的数据键
axs[2].scatter(grid_scores[use_cell], v_slops[use_cell])
axs[2].set_xlabel('网格得分')
axs[2].set_ylabel('速度调谐斜率')
axs[2].axhline(y=0, color='r', linestyle='--', label='y = 0')
# axs[2].set_title('子集2')
plt.tight_layout()
filename = data_name+'-' + 'score_relation' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
print('use_cell', len(use_cell))
# 3.分布饼图#################################################
labels = ['GC', 'Conj', 'HD', 'None']
sizes = [len(GC_real), len(Conj_cell), len(HD_real), len(None_real)]
plt.figure(figsize=(6, 6))
plt.pie(sizes, labels=labels,  autopct=lambda p: '{:.0f} ({:.1f}%)'.format(
    p * sum(sizes) / 100, p), startangle=90)
# for i, size in enumerate(sizes):
#     plt.text(x=0.5, y=0.5, s=str(size), color='white', fontsize=12, ha='center', va='center')
plt.title('单元类别分布')
plt.axis('equal')  # 使饼状图为正圆

filename = data_name+'-' + 'pie_cells' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%头朝向细胞受速度调节大
plt.figure(figsize=(10, 10))
labels = ['GC', 'HD', 'HD', 'None']
colors = ['blue', 'red', 'green', 'green']
cell_plot = func.merge_arrays(GC_real, HD_real)
bins = np.linspace(v_slops[cell_plot].min(), v_slops[cell_plot].max(), 30)

# 绘制每个类别的直方图
for i, key in enumerate([GC_real, HD_real]):
    plt.hist(v_slops[key], bins=bins, alpha=0.5,
             color=colors[i], label=labels[i])

# 添加图例
plt.legend()
plt.xlabel('速度调谐斜率')
plt.ylabel('单元数量')
plt.title('网格细胞、头朝向细胞受速度调节情况对比')
filename = data_name+'-' + 'slop_gc_hd' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# plt.hist(v_slops[GC_real])
# plt.hist(v_slops[Conj_cell])
# plt.hist(v_slops[HD_real])
# plt.hist(v_slops[None_real])
# %%
# # 4.纯网格、纯头朝向、联合、none的空间、hd、v调谐########################
# filename = 'epoch_170-' + 'gc_rate' + ".png"  # 如 "J
# f_plot.drawmany_save3(rnn0.rate_map[GC_real[:25]], rnn0.rate_map[HD_real[:25]],
#                       rnn0.rate_map[Conj_cell[:25]], filename, folder_path_fig)
# 放电频率累加图
cumulative_contribution = np.load(os.path.join(
    cellid_dir, 'cumulative_contribution.npy'), allow_pickle=True)
# total = np.sum(fir_mean)

# sorted_indices = np.argsort(fir_mean)[::-1]  # 使用argsort获得排序后的索引，[::-1]实现降序

# cumulative_sum = np.cumsum(fir_mean[sorted_indices])

# cumulative_contribution = cumulative_sum / total
plt.figure(figsize=(8, 8))
plt.plot(cumulative_contribution)
filename = data_name+'-' + 'fir_cumsum' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.hlines(0.99, 0, 2048, color='r')
plt.xlabel('单元数量')
plt.ylabel('放电率之和')
plt.title('累计贡献曲线')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()

# %%
