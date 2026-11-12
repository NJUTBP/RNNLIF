# %%
import os
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
current_dir = os.path.dirname(os.path.abspath(__file__))

T = 6
param = {
    # 'paraV': 0.8,
    # # 'position_isZ': False,
    # 'eta_noise_E': 120,
    'N_run': 12
}
# [0, 90, 180, 270]  # np.linspace(0, 360-30, 12)
hds =np.linspace(0, 360-15, 24)# np.linspace(0, 360-30, 12)  # [0, 7.5, 15, 22.5, 90, 180, 270]
speeds = np.linspace(0, 80, 17)  # np.linspace(0, 80, 17)

# 加载数据
folder_name = "_".join([f"{key}_{value}" for key, value in param.items()])
folder_path = os.path.join(
    current_dir, '..', 'rawdata', 'speedhd', folder_name)
results_path = os.path.join(folder_path, 'hd_speeds.npy')
results = np.load(results_path, allow_pickle=True)
# 改变顺序
resultst = np.zeros_like(results)
repeat = len(hds)
n_speed = int(len(results)/repeat)
for i in range(n_speed):
    for j in range(repeat):
        resultst[repeat*i+j] = results[j*n_speed+i]
results = resultst
results = np.array(results, dtype=float)
# 最终位置
final_pos = results[:, :, -1].reshape(len(speeds), len(hds), 2)

# 画不同速度下的距离
hds_rad = np.deg2rad(hds)
unit_vectors = np.array([(np.cos(theta), np.sin(theta)) for theta in hds_rad])
projected_distances = np.zeros((final_pos.shape[0], final_pos.shape[1]))
for i in range(final_pos.shape[0]):  # 遍历速度
    for j in range(final_pos.shape[1]):  # 遍历方向
        # 计算内积
        projected_distances[i, j] = np.dot(final_pos[i, j], unit_vectors[j])
x = np.repeat(speeds, len(hds))  # results排布的速度
# 距离为最终位置在输入方向上的投影############################################
dis = projected_distances

x2 = x.reshape(len(speeds), len(hds))  # 改变形状[速度、方向
dis2 = dis.reshape(len(speeds), len(hds))
# plt.figure(figsize=(8, 8))
# plt.scatter(x2, dis2)
# plt.xlim(0, None)
# # plt.ylim(0, None)
# plt.show()


x_data = x
y_data = dis.flatten()/(T-1)/32  # 神经片上移动长度转换成以周期为单位
x_line = np.linspace(0, np.max(speeds), 50)

slice_speed = slice(None, len(hds) * int((len(speeds)+1)/2),
                    1)  # 用 0-40cm/s 的数据拟合曲线

# 使用 numpy.polyfit 拟合直线
slope, intercept = np.polyfit(x_data[slice_speed], y_data[slice_speed], deg=1)

GC_spacing2 = 20/np.mean(y_data[:int(len(hds) * int((len(speeds)+1)/2))])
# 计算 GC_spacing
GC_spacing = 1 / slope
print(GC_spacing2)

folder_name = "_".join([f"{key}_{value}" for key, value in param.items()])
result_dir = os.path.join(
    current_dir, '..', 'rawdata', 'speedhd', folder_name)
os.makedirs(result_dir, exist_ok=True)
result_file = os.path.join(result_dir, 'GC_spacing.npy')
np.save(result_file, GC_spacing2)
# %%
# 画出原始数据和拟合曲线
plt.figure(figsize=(8, 8))
plt.scatter(x_data, y_data, label="Data")
plt.plot(x_line, slope*x_line+intercept, color='red', label="Fitted curve")
plt.xlabel('输入速度(cm/s)')
plt.ylabel('波包运行速度(周期每秒)')
plt.xlim(0, None)
# plt.ylim(0,None)
plt.title(f'运行速度与在一定范围内与输入成正比-网格间距{GC_spacing:.2f}cm', fontsize=16)
plt.legend()

folder_name = "_".join([f"{key}_{value}" for key, value in param.items()])
folder_path = os.path.join(
    current_dir, '..', "figures", 'fig_hdspeed', folder_name)
if not os.path.exists(folder_path):
    os.makedirs(folder_path, exist_ok=True)

# filename = "_".join(
#     [f"{key}_{value}" for key, value in param.items()]) + ".png"  # 如 "J
file_path = os.path.join(folder_path, '1speed_hd.png')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
y_data2 = y_data.reshape(len(speeds), len(hds))
# 计算统计量
# 创建图形和坐标轴
fig, ax = plt.subplots(figsize=(10, 10))

x_positions = np.linspace(0, 80, len(y_data2))
x_labels = [f"{int(x)}" for x in x_positions]

# 绘制箱线图
box = ax.boxplot(
    y_data2.T,  # 需要将数据转置为 (12, 17)
    positions=x_positions,  # x轴位置
    widths=2,  # 箱子的宽度
    patch_artist=True,  # 填充箱子颜色
    boxprops=dict(facecolor='lightgrey', linewidth=1.2),  # 箱子属性
    whiskerprops=dict(linewidth=1.2),  # 须线属性
    capprops=dict(linewidth=1.2),  # 顶部和底部横线属性
    medianprops=dict(color='black', linewidth=1),  # 中位数线属性
    flierprops=dict(marker='o', markersize=5,
                    markerfacecolor='none', markeredgecolor='black')  # 异常值属性
)
plt.plot(x_line, slope*x_line+intercept, color='red', label="0-40cm/s数据拟合直线")
plt.legend()
# x轴位置和标签
# 设置坐标轴
ax.set_xlim(-5, 85)
ax.set_ylim(np.min(y_data2)-0.02, np.max(y_data2)+0.2)  # 根据数据调整y轴范围
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels)
ax.set_xlabel('速度(cm/s)', labelpad=10)
ax.set_ylabel('每秒移动周期数', labelpad=10)

# 设置网格线
ax.yaxis.grid(True, linestyle='--', alpha=0.6)

# 优化布局并保存
plt.tight_layout()
# plt.savefig('boxplot_paper_quality.pdf', dpi=300, bbox_inches='tight')
# plt.savefig('boxplot_paper_quality.png', dpi=600, bbox_inches='tight')
file_path = os.path.join(folder_path, '2box_line.png')
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# plt.show()

# %%
