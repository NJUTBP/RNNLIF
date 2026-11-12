# %%#看网格细胞的场边缘场中心调谐
# import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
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

    'N_run': [0]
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
    current_dir, '..', 'figures', 'fig_center_pre', folder_name)
os.makedirs(result_dir, exist_ok=True)
#

# %%
trE = analyse.load_sparse_matrix_int(data_dir, 'trE')
Tuning = np.load(os.path.join(data_dir, 'Tuning.npy'),
                 allow_pickle=True).item()
Traj = np.load(os.path.join(data_dir, 'trajectory.npy'), allow_pickle=True)
result_dir_hdspeed = os.path.join(
    current_dir, '..', 'rawdata', 'speedhd', folder_name)
real_spa = np.load(os.path.join(
    result_dir_hdspeed, 'GC_spacing.npy'), allow_pickle=True)
# %%
box = 0.6
cell_bin = np.shape(Tuning['E']['rate'])[0]
nbins = np.shape(Tuning['E']['rate'])[2]
cC = analyse.apply_gaussian_smoothing(Tuning['E']['rate'], 2)
x_values, y_values = analyse.find_center(cC)  # xy为相位
center_gc = (np.array((x_values, y_values))-(nbins/2-1))/nbins*box*2  # 改变xy坐标
# 求出每个网格细胞放电图中的一个场中心
# 求每一个时刻，对每个细胞场中心的一个头朝向角度差。
angle2center, dis2center = analyse.angle2center(center_gc, Traj[0], Traj[1])
dis_angle = analyse.angle_difference(
    angle2center, Traj[2][np.newaxis, np.newaxis, :])
# [32,32,45000]每个时刻32*32个细胞头朝向对centers的角度
# %%
# spc9=62
# condition0=[[0,spc9/12],[spc9/12,2*spc9/12],[2*spc9/12,3*spc9/12],[3*spc9/12,4*spc9/12]]#弄出在不同距离的切片
condition0 = [[0, 1/12], [1/12, 2/12], [2/12, 3/12],
              [3/12, 4/12]]*real_spa/100
in_interst = []
for i in range(len(condition0)):
    condition = (dis2center > condition0[i][0]) & (
        dis2center <= condition0[i][1])
    in_interst .append(np.where(condition, 1, 0))
in_interst = np.array(in_interst)
hdtuning = []
hdcount = []
for i in range(len(condition0)):
    # print(i)
    hdtuning_t, hdcount_t = analyse.HDtuning2center(
        trE, dis_angle, in_interst[i])
    hdtuning.append(hdtuning_t)
    hdcount.append(hdcount_t)
hdtuning = np.array(hdtuning)
hdcount = np.array(hdcount)
# %%

plt.figure(figsize=(10, 10))
labels = ['0-1/12', '1/12-2/12', '2/12-3/12', '3/12-4/12']
cmap = LinearSegmentedColormap.from_list("", ["darkblue", "lightblue"])
colors = [cmap(i) for i in np.linspace(0, 1, 4)]
# plt.plot(np.linspace(0, 180-180/(len(hdtuning.T)), len(hdtuning.T)), hdtuning.T)
for i in range(hdtuning.T.shape[1]):
    plt.plot(np.linspace(0, 180-180/(len(hdtuning.T)),
             len(hdtuning.T)), hdtuning.T[:, i], label=labels[i], color=colors[i])
plt.xlabel('角度差(度)')
plt.ylabel('放电频率(Hz)')
plt.title('放电频率受朝向场中心的角度差调谐')
plt.legend()
file_path = os.path.join(result_dir, 'center_pre.png')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# plt.hist(angle2center[10,10])
# %%#放电场边缘示意图
size = 50
sigma_x = 6  # 高斯分布沿x轴的标准差
sigma_y = 6  # 高斯分布沿y轴的标准差
center_x, center_y = 25, 25  # 中心位置
# 创建网格点坐标
x = np.linspace(0, size-1, size)
y = np.linspace(0, size-1, size)
x, y = np.meshgrid(x, y)
# 计算高斯函数值
bump = np.exp(-((x - center_x)**2 / (2 * sigma_x**2) +
                (y - center_y)**2 / (2 * sigma_y**2)))
bump = bump*12
# 绘制高斯波包
plt.figure(figsize=(10, 10))
plt.imshow(bump)
# plt.imshow(bump, cmap='magma')
# plt.colorbar(label='放电频率(Hz)')

plt.scatter(25, 25, s=100, c='red')
# 定义圆的半径
radii = [3, 6, 9, 12]

cmap = LinearSegmentedColormap.from_list("", ["black", "lightgray"])
# 使用cmap方法为每个圆生成颜色
colors = [cmap(i) for i in np.linspace(0, 1, len(radii))]

# 添加四个不同半径和颜色的圆
for radius, color in zip(radii, colors):
    circle = Circle((center_x, center_y), radius, edgecolor=color,
                    facecolor='none', linewidth=2, linestyle='-')
    plt.gca().add_patch(circle)

# plt.title('放电场示意图')
plt.axis('equal')
plt.axis('off')
file_path = os.path.join(result_dir, 'show_bump.png')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.show()

# %%
# plt.figure(figsize=(10, 10))  # 单个神经元放电图，看求的中心是否正确
# # plt.plot(np.mean(Tuning['E']['v'].reshape(
# #     cell_bin*cell_bin, vbins), axis=0), label='E')
# # plt.imshow(Tuning['E']['rate'][10, 10], origin='lower')
# cellx = 25
# celly = 20
# firtrian = trE[cellx, celly]
# sptime = np.array(list(np.where(firtrian >= 1)))
# plt.scatter(Traj[0], Traj[1], color='black', alpha=0.1, s=0.1)  # spike图
# plt.scatter(Traj[0][sptime], Traj[1][sptime], color='red', alpha=1, s=2)
# plt.scatter(center_gc[0, cellx, celly], center_gc[1, cellx, celly], s=100)
# plt.imshow(cC[25, 25])
# %%
# plt.figure(figsize=(10, 10))
# # plt.scatter(x_values, y_values)
# plt.scatter(center_gc[0, :, :], center_gc[1, :, :])
# %%
