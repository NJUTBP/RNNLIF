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

# 设置参数#############
param_ranges = {
    # 'position_isZ': [False, False, False, False, False, False, False],
    # 'is_GC2GC': [True, True, True, True, True, True, True],
    # 'eta_noise_E': 120,
    # 'paraV': 0.8,
    'N_run': 106,
    # 'W_noise_ratio':[0],
    # 'speed_noise':[0],
    # 'HDisrand':[True]
    # 可以添加更多参数及其取值范围
}


T = 61  # 70*1  # 例如，60 * 2#61
repeat0 = 6  # 32#6
nums = range(0, repeat0)
# 加载数据# 加载数据###
params = param_ranges
pars = model.G_pars(randxy0=True, **params)
folder_name = "_".join(
    [f"{key}_{value}" for key, value in params.items()])  # +'T='+str(T)
result_dir = os.path.join(
    current_dir, '..', 'rawdata', 'randshift', folder_name)

all_trajectories, read_xy = analyse.read_rand_shift(result_dir, repeat0)
input_xy = []
tstart = 1
for i in range(repeat0):
    nowxy = np.array(all_trajectories[i])[:, tstart*50::10]*100
    nowxy[0] -= nowxy[0][0]
    nowxy[1] -= nowxy[1][0]
    input_xy.append(nowxy)
# print(np.shape(input_xy), np.shape(read_xy))

all_spike = analyse.read_rand_gc_spike(pars, result_dir, repeat0)
all_trian = [[] for _ in range(repeat0)]
for i in range(repeat0):
    all_trian[i] = analyse.time2trainxy(
        all_spike[i], T, pars['Nx'], pars['Ny'])
all_trian = np.array(all_trian)
# 画shift与时间图
# 69.3  # 60  # 69  # 网格间距#######################
# %%
result_dir_hdspeed = os.path.join(
    current_dir, '..', 'rawdata', 'speedhd', folder_name)
# real_spa = np.load(os.path.join(
#     result_dir_hdspeed, 'GC_spacing.npy'), allow_pickle=True)
real_spa = 67
print(real_spa)


def distance_all(dis):
    return np.sqrt(dis[:, 0, :]**2+dis[:, 1, :]**2)


dis = distance_all(input_xy-read_xy/32*real_spa)
dis2 = dis/real_spa
plt.figure(figsize=(10, 6))
plt.plot(np.linspace(0, T-tstart, len(dis2.T)), dis2.T)
plt.hlines(0.2, 0, T-tstart)
plt.xlabel('时间s')
plt.ylabel('误差(周期)')

folder_name = "_".join([f"{key}_{value}" for key, value in params.items()])
folder_path_fig = os.path.join(
    current_dir, '..', "figures", 'fig_randshift', folder_name)
if not os.path.exists(folder_path_fig):
    os.makedirs(folder_path_fig, exist_ok=True)

# filename = "_".join(
#     [f"{key}_{value}" for key, value in params.items()]) + 'shift' + ".png"  # 如 "J
# filename
file_path = os.path.join(folder_path_fig, 'many_shift.png')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质

plt.close()
print(np.mean(dis2, axis=1))
# %%
# 轨迹与放电
displot = 1
n_plot = np.argmin(np.mean(dis2, axis=1))
# n_plot = 15
train = all_trian[n_plot]
target_x = all_trajectories[n_plot][0]
target_y = all_trajectories[n_plot][1]
my_slice = slice(None, None, displot)
fig, ax = plt.subplots(5, 5, figsize=(9, 9))
plt.suptitle('模拟随机行走的网格细胞放电图', fontsize=16)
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

filename = "_".join(
    [f"{key}_{value}" for key, value in params.items()]) + 'spike' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()

# %%
# 平均漂移值随时间变化
mean_dis = np.mean(dis2, axis=0)
std_dis = np.std(dis2, axis=0)
plt_slce = 10
plt_mean = mean_dis[::plt_slce]
plt_std = std_dis[::plt_slce]
x_positions = np.linspace(0, 60-60/len(plt_mean), len(plt_mean))
fig, ax = plt.subplots(figsize=(10, 8))

# 绘制误差线图
ax.errorbar(
    x_positions,
    plt_mean,
    yerr=plt_std,  # 竖直方向上的误差线长度
    fmt='o',  # 数据点标记样式
    ecolor='red',  # 误差线颜色
    capsize=5,  # 误差线端点大小
    linestyle='',  # 不连接数据点的线
    # label='Mean with Std'
)

# 设置标题和标签
ax.set_title('漂移随时间变化')
ax.set_xlabel('时间(秒)')
ax.set_ylabel('漂移大小(周期)')

# 设置X轴刻度
ax.set_xticks(x_positions)
ax.set_xticklabels([f'{x:.1f}' for x in x_positions], rotation=45)  # 旋转标签避免重叠

# 添加图例
# ax.legend()

# 显示网格
# ax.grid(True, linestyle='--', alpha=0.7)

# 自动调整布局
plt.tight_layout()
file_path = os.path.join(folder_path_fig, 'mean_shift.png')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质

plt.close()
# 展示图形
# plt.show()
# %%
