
# 加载距离
# %%
import os
import numpy as np
import matplotlib.pyplot as plt
current_dir = os.path.dirname(os.path.abspath(__file__))

# %%
##
T = 6
param = {
    'paraV': 1,
    # 'position_isZ': False,
    # 'eta_noise_E': 120,
    'N_run': 2
}
# np.linspace(0, 360-45, 8)#np.linspace(0, 360-30, 12)  # [0, 90, 180,270]  # [0, 90, 180, 270]
hds = [0, 7.5, 15, 22.5, 90, 180, 270]
# hds = [0, 90, 180, 270]
# [10,20,30,40,50]  # [5, 10, 15, 20, 25, 30, 35, 40, 50]
# np.linspace(0, 70, 8)#np.linspace(0, 70, 15)
speeds = np.linspace(0, 70, 15)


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

final_pos = results[:, :, -1].reshape(len(speeds), len(hds), 2)
print(results.shape, final_pos.shape)
# 画不同速度下的距离
hds_rad = np.deg2rad(hds)
unit_vectors = np.array([(np.cos(theta), np.sin(theta)) for theta in hds_rad])
projected_distances = np.zeros((final_pos.shape[0], final_pos.shape[1]))
for i in range(final_pos.shape[0]):  # 遍历速度
    for j in range(final_pos.shape[1]):  # 遍历方向
        # 计算内积
        projected_distances[i, j] = np.dot(final_pos[i, j], unit_vectors[j])

x = np.repeat(speeds, len(hds))  # results排布的速度
# dis = np.sqrt(results[:, 0, -1]**2+results[:, 1, -1]**2)  # 不同情况的距离
dis = projected_distances

x2 = x.reshape(len(speeds), len(hds))  # 改变形状[速度、方向
dis2 = dis.reshape(len(speeds), len(hds))
print(dis.shape)
plt.figure(figsize=(8, 8))
plt.scatter(x2, dis2)
plt.xlim(0, None)
plt.ylim(0, None)
plt.show()

# %%
# 不同速度的斜率
plt.figure(figsize=(8, 8))
slop = np.mean(dis2, axis=1)/speeds
plt.plot(slop, '*')
plt.ylim(0, None)
print(slop)
# %%
# 用不同参数来拟合，求斜率
x_data = x
y_data = dis.flatten()/(T-2)/32
x_line = np.linspace(0, np.max(speeds), 50)
slice_speed = my_slice = slice(None, len(hds)*9, 1)  # 用0-40cm/s的数据拟合曲线

A = np.column_stack((x_data[slice_speed], np.ones_like(x_data[slice_speed])))
# 使用 numpy.linalg.lstsq 求解斜率
result, residuals, rank, s = np.linalg.lstsq(
    A[slice_speed], y_data[slice_speed], rcond=None)
slope = result[0]  # 斜率
intercept = result[1]  # 截距
GC_spacing = 1/slope


# 画出原始数据和拟合曲线
plt.figure(figsize=(8, 8))
plt.scatter(x_data, y_data, label="Data")
plt.plot(x_line, slope*x_line+intercept, color='red', label="Fitted curve")
plt.xlim(0, None)
# plt.ylim(0,None)
plt.title(f'网格间距{GC_spacing:.2f}', fontsize=16)
plt.legend()
plt.show()
print('间距', 1/slope)  # 网格间距61cm-0.3[0.23]#80cm
# print(f"斜率: {slope[0]}")
# %%
# 把不同数量的拿来拟合，看斜率
slopes = []  # {0.6-45}
# onepoint=24
for i in range(1, len(speeds)+1):
    slice_speed = my_slice = slice(None, len(hds)*i, 1)
    slope2, residuals, rank, s = np.linalg.lstsq(
        A[slice_speed], y_data[slice_speed], rcond=None)
    slopes.append(slope2)

plt.figure(figsize=(8, 8))
# plt.scatter(np.linspace(0,i*5,len(popt1)),1/(np.array(popt1)))
plt.scatter(speeds, 1/np.array(slopes))
plt.ylim(0, None)
print(np.array(slopes).ravel())
print('间距', (1/(np.array(slopes))).ravel())  # 50
# %%
