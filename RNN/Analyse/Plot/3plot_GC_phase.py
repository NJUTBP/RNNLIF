# 网格细胞相位
# %%
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.patches import Polygon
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
    current_dir, '..', "figures", data_name, '3gc_phase')  # 图片保存位置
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

# 1.求所有GC_high的间距、方向。只有一部分合理【网格间距不过大】
# 2.根据上面部分网格求间距、方向的去边平均数，
# 3.得到平均网格间距，得到标准网格放电图，开始求相位
# %%
# 图1，网格间距、方向分别
spc_valid = np.load(os.path.join(
    phases_dir, 'spc_valid.npy'), allow_pickle=True)
ori_valid = np.load(os.path.join(
    phases_dir, 'ori_valid.npy'), allow_pickle=True)  # 网格得分高
fig, axs = plt.subplots(1, 2, figsize=(10, 5))
axs[0].hist(spc_valid/50*220, 20)
axs[0].set_ylabel('单元数量')
axs[0].set_xlabel('网格间距(厘米)')
# x_min, x_max = axs[0].get_xlim()

# 手动设置更多的刻度
# new_xticks = np.linspace(-0.5, 1.5, 5)  # 生成10个均匀分布的刻度
# axs[0].set_xticks(new_xticks)
# axs[0].set_title('所有单元')

# 第二个子图
axs[1].hist(ori_valid, 20)
axs[1].set_ylabel('单元数量')
axs[1].set_xlabel('网格主轴朝向(度)')


plt.tight_layout()
# plt.show()
filename = data_name+'-' + '1spc_ori' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()

# %%
# 图2，相位分布
phase00 = np.load(os.path.join(
    phases_dir, 'phase00.npy'), allow_pickle=True)
real_phase = np.load(os.path.join(
    phases_dir, 'real_phase_fixed.npy'), allow_pickle=True)
real_phase_fixed = np.load(os.path.join(
    phases_dir, 'real_phase_fixed.npy'), allow_pickle=True)
spcing_mean = np.load(os.path.join(
    phases_dir, 'spcing_mean.npy'), allow_pickle=True)
ori_mean = np.load(os.path.join(
    phases_dir, 'ori_mean.npy'), allow_pickle=True)
# 画图，相位分布图
# x = phase0[0, :]
# y = phase0[1, :]
x = real_phase[0, :]
y = real_phase[1, :]
plt.figure(figsize=(10, 10))
plt.scatter(x/(spcing_mean), y/(spcing_mean), s=100)
# plt.scatter(x, y)

# hexagon_radius = 2/np.sqrt(3)
hexagon_radius = 1/np.sqrt(3)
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
# plt.show()
filename = data_name+'-' + '2gc_phase' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
# 求相位的细节
GC_good_phase = np.load(os.path.join(
    phases_dir, 'GC_good_phase.npy'), allow_pickle=True)
rategood00 = np.load(os.path.join(
    phases_dir, 'rategood00.npy'), allow_pickle=True)
# rategood00 = func.goodGCbump(0, 0, spcing_mean, -30-ori_mean,  50)  # 标准网格细胞相位
plt.figure(figsize=(10, 10))
plt.imshow(rategood00.T, origin='lower')
filename = data_name+'-' + '3standard_gc00' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
sample_cell = GC_good_phase[:16]
cC = func.crossCorrelation(
    rnn0.rate_map[sample_cell], rategood00)  # 与标准网格图求互相关.求互相关图最接近中心的bump的位置，为相位
x_values, y_values = func.detial_phase(cC)  # xy为相位
phase = np.array((x_values, y_values))  # 相位

filename = data_name+'-' + 'sample_ratemap' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.rate_map[sample_cell],  filename, folder_path_fig)
filename = data_name+'-' + 'sample_Correlation' + ".png"  # 如 "J
f_plot.drawmany_save(cC,  filename, folder_path_fig)
# %%
# plt.figure(figsize=(10, 10))
# plt.imshow(rnn0.rate_map[GC_good_phase[0]].T)

# %%画RNN中网格细胞的放电随时间变换，按照相位排布
all_fire = rnn0.firing_rate  # 计算后的结果
inputs = rnn0.v_inputs
# inputs = np.array([[item.cpu().numpy() if item.is_cuda else item.numpy() for item in sublist] for sublist in inputs])
print(all_fire.shape, inputs.shape)  # 20时间步长，100次尝试，朝同一方向运动

# %%


def plot_hexagon_scatters_in_one_figure(x, y, all_fire, spcing, orita, nrows, ncols, batch, n):
    # 创建一个具有指定行数和列数的大图
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 4))

    # 确保 axs 是一个二维数组，即使只有一行或一列
    if not isinstance(axs, np.ndarray) or axs.ndim == 1:
        axs = np.array([axs]) if axs.ndim == 0 else axs.reshape(-1,
                                                                1) if axs.ndim == 1 else axs

    # 对于每一个 tn 值绘制子图
    for i in range(nrows * ncols):
        row, col = divmod(i, ncols)
        ax = axs[row, col]

        # 检查是否还有更多的子图需要绘制
        if i < 100:
            tn = 2*i+0
#             print(tn)
            # 绘制散点图

            sc = ax.scatter(x / (spcing), y / (spcing),
                            c=all_fire[0, tn, batch, n], s=50)

            # 计算并添加六边形
            hexagon_radius = 1 / np.sqrt(3)
            hexagon_center = (0, 0)
            hexagon_angle = np.radians(-orita)
            rotation_matrix = np.array([
                [np.cos(hexagon_angle), -np.sin(hexagon_angle)],
                [np.sin(hexagon_angle), np.cos(hexagon_angle)]
            ])
            hexagon_vertices = np.array([
                hexagon_center + np.dot(rotation_matrix, np.array(
                    [hexagon_radius * np.cos(angle), hexagon_radius * np.sin(angle)]))
                for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False)
            ])
            hexagon = Polygon(hexagon_vertices, closed=True,
                              edgecolor='red', linewidth=2, facecolor='none')
            ax.add_patch(hexagon)

            # 设置标签和范围
            # ax.set_xlabel('X-相位')
            # ax.set_ylabel('Y-相位')
            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(-0.6, 0.6)
            ax.set_title(f't={tn}')

            # 如果需要颜色条，可以在最后一个子图上添加
            if i == 100:
                fig.colorbar(sc, ax=ax)
        else:
            # 如果没有更多的数据，则隐藏多余的子图
            ax.axis('off')
    fig.suptitle('网格细胞的放电随时间变化情况')
    # 调整子图之间的间距
    plt.tight_layout()
    # 显示整个图形
    # plt.show()
    filename = data_name+'-' + '4RNN_gc_fire' + ".png"  # 如 "J
    file_path = os.path.join(folder_path_fig, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
    plt.close()


def plot_hexagon_scatters_in_one_figure2(x, y, all_fire, spcing, orita, nrows, ncols, batch, n):
    # 创建一个具有指定行数和列数的大图
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 6))

    # 确保 axs 是一个二维数组，即使只有一行或一列
    if not isinstance(axs, np.ndarray) or axs.ndim == 1:
        axs = np.array([axs]) if axs.ndim == 0 else axs.reshape(-1,
                                                                1) if axs.ndim == 1 else axs
    if nrows == 1:
        axs = axs.flatten()  # 将 axs 转换为一维数组
    # 对于每一个 tn 值绘制子图
    sc = None  # 初始化sc，用于保存第一个散点图对象以便创建共用的颜色条
    for i in range(nrows * ncols):
        row, col = divmod(i, ncols)
        if nrows == 1:
            ax = axs[col]
        else:
            ax = axs[row, col]

        # 检查是否还有更多的子图需要绘制
        if i < 100:
            tn = 4*i + 0
            # 绘制散点图
            sc = ax.scatter(x / (spcing), y / (spcing),
                            c=all_fire[0, tn, batch, n], s=100)

            # 计算并添加六边形
            hexagon_radius = 1 / np.sqrt(3)
            hexagon_center = (0, 0)
            hexagon_angle = np.radians(-orita)
            rotation_matrix = np.array([
                [np.cos(hexagon_angle), -np.sin(hexagon_angle)],
                [np.sin(hexagon_angle), np.cos(hexagon_angle)]
            ])
            hexagon_vertices = np.array([
                hexagon_center + np.dot(rotation_matrix, np.array(
                    [hexagon_radius * np.cos(angle), hexagon_radius * np.sin(angle)]))
                for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False)
            ])
            hexagon = Polygon(hexagon_vertices, closed=True,
                              edgecolor='red', linewidth=2, facecolor='none')
            ax.add_patch(hexagon)

            # 设置标签和范围
            ax.set_xlim(-0.6, 0.6)
            ax.set_ylim(-0.6, 0.6)
            ax.set_aspect('equal')  # 确保x和y轴的比例相同
            ax.set_title(f't={tn}')
        else:
            # 如果没有更多的数据，则隐藏多余的子图
            ax.axis('off')

    # 添加一个颜色条，所有子图共享
    if sc is not None:
        # 选择最后一个子图来附加颜色条
        if nrows == 1:
            divider = make_axes_locatable(axs[-1])
            cax = divider.append_axes("right", size="5%", pad=0.1)
            cbar = fig.colorbar(sc, cax=cax)
        else:

            divider = make_axes_locatable(axs[-1, -1])
            cax = divider.append_axes("right", size="5%", pad=0.1)
            cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label('单元活动强度', fontsize=20)
    fig.suptitle('全部网格细胞的活动强度随时间变化')
    # 调整子图之间的间距
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    # plt.ax

    # 保存图片
    filename = data_name+'-' + '4RNN_gc_fire' + ".png"  # 如 "J
    file_path = os.path.join(folder_path_fig, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质量
    plt.close()


x = real_phase[0, :]
y = real_phase[1, :]
ntry = 3
plot_hexagon_scatters_in_one_figure2(
    x, y, all_fire, spcing_mean, ori_mean, 1, 5, ntry, GC_good_phase)

# %%
