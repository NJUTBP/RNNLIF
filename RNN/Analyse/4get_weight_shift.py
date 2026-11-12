# %%
import numpy as np
import matplotlib.pyplot as plt
import os
import importlib
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)
current_dir = os.path.dirname(os.path.abspath(__file__))
np.set_printoptions(suppress=True, precision=3)

data_name = str(np.load('data_name.npy',  allow_pickle=True))
print(data_name)
# 载入数据
folder_path = os.path.join(
    current_dir, '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)

scores_dir = os.path.join(current_dir, 'data', data_name, 'scores')
cellid_dir = os.path.join(current_dir, 'data', data_name, 'cellid')
phases_dir = os.path.join(current_dir, 'data', data_name,  'phases')
weight_shift_dir = os.path.join(current_dir, 'data', data_name, 'weight_shift')
os.makedirs(weight_shift_dir, exist_ok=True)
# 加载相位
GC_good_phase = np.load(os.path.join(
    phases_dir, 'GC_good_phase.npy'), allow_pickle=True)
spcing_mean = np.load(os.path.join(
    phases_dir, 'spcing_mean.npy'), allow_pickle=True)
ori_mean = np.load(os.path.join(
    phases_dir, 'ori_mean.npy'), allow_pickle=True)
real_phase = np.load(os.path.join(
    phases_dir, 'real_phase.npy'), allow_pickle=True)
# self_phase = np.load(os.path.join(
#     phases_dir, 'self_phase.npy'), allow_pickle=True)
print(len(GC_good_phase))
# 计算相位差W_dis，【294,293,5】相位差，权重，归一权重，dx,dy.
W_dis = func.compute_weights_and_distances(
    GC_good_phase, real_phase, spcing_mean, ori_mean, rnn0.W_hh)
# %%
# 使用 numpy.polyfit 拟合直线
# x_data = (W_dis[:, :, 0]/spcing_mean*2).ravel()#相差一个相位，表示位置相同
x_data = (W_dis[:, :, 0]/spcing_mean).ravel()
y_data = (W_dis[:, :, 1]).ravel()
# slope, intercept = np.polyfit(x_data, y_data, deg=1)
# slope, intercept, t_statistic, p_value, log_p_value = func.linear_regression_and_t_test(
#     x_data, y_data)
regression = func.linear_regression_and_t_test(
    x_data, y_data)  # slope, intercept, t_statistic, p_value, log_p_value
print(regression)
np.save(os.path.join(weight_shift_dir, 'W_dis.npy'), W_dis)
np.save(os.path.join(weight_shift_dir, 'regression.npy'), regression)
# 保存W_dis，拟合数据
# %%
# plt.figure(figsize=(10, 10))  # 画图##################################
# plt.scatter(W_dis[:, :, 0]/spcing_mean*2, W_dis[:, :, 1], s=0.1)
# x_line = np.linspace(0, 1.2, 50)
# plt.plot(x_line, regression[0]*x_line+regression[1], color='red', label="Fitted curve")

# %%#以自己的相位为中心，求其他单元相对相位。得到W[dx,dy,w],形状【294,294,2】
contcell = GC_good_phase
diff_phase = W_dis[:, :, -2:]
np.save(os.path.join(weight_shift_dir, 'diff_phase.npy'), diff_phase)
# d_phase = func.all_dis_phase(
#     rnn0.rate_map[contcell], real_phase, spcing_mean, ori_mean)
# np.save(os.path.join(weight_shift_dir, 'd_phase.npy'), d_phase)
# d_phase = np.load(os.path.join(weight_shift_dir, 'd_phase.npy'))
# %%
# 从所有的相位差，加上权重，通过求质心得到shift
hh_ind = rnn0.W_hh[contcell, :][:, contcell].T
filtered_rows = []
for i, row in enumerate(hh_ind):
    # 移除第 i 个元素（即 i == j 的位置）
    filtered_row = np.delete(row, i)
    # 将处理后的行添加到列表中
    filtered_rows.append(filtered_row)
hh_ind_cut = np.array(filtered_rows)

# hh_ind=np.random.rand(*hh_ind.shape)
all_shift, allpopt, allpopv = func.get_allshift(
    diff_phase, hh_ind_cut, spcing_mean)
# shift_angles = np.arctan2(all_shift[:, 1], all_shift[:, 0])
# shift_dis = np.sqrt(all_shift[:, 0]**2+all_shift[:, 1]**2)
shift_dis0 = all_shift[:, 0]
shift_angles0 = all_shift[:, 1]
shift_angles0 = np.mod(shift_angles0, 2 * np.pi)
shift_angles0 = np.where(shift_angles0 > np.pi,
                         shift_angles0-2*np.pi, shift_angles0)
significant_r0 = func.is_r0_greater_than_zero(
    allpopt, allpopv, W_dis, alpha=0.05)
print(np.mean(allpopt, axis=0))
print(np.sum(significant_r0))
GC_shift1 = contcell[significant_r0]
shift_dis1 = shift_dis0[significant_r0]
shift_angles1 = shift_angles0[significant_r0]
np.save(os.path.join(weight_shift_dir, 'allpopt.npy'), allpopt)
np.save(os.path.join(weight_shift_dir, 'allpopv.npy'), allpopv)
# %%
# plt.figure(figsize=(10, 10))  # 画图##################################
# plt.scatter(d_phase[10, :, 0], d_phase[10, :, 1])
# plt.colorbar()
# %%
#
# 1.排除shift小的，得到GC_bigshift,2.GC得到的HDV按偏移方向偏移
# 排除shift太大的，排除
indice_shiftgood = np.where(
    (shift_dis1 > spcing_mean/40) & (shift_dis1 < spcing_mean/4))[0]
GC_shift = GC_shift1[indice_shiftgood]
# all_shift_big = all_shift[indice_shiftgood]
shift_angles = shift_angles1[indice_shiftgood]
shift_dis = shift_dis1[indice_shiftgood]
print('GC_shift', len(GC_shift), np.min(shift_dis))

np.save(os.path.join(weight_shift_dir, 'GC_shift.npy'), GC_shift)
np.save(os.path.join(weight_shift_dir, 'shift_dis.npy'), shift_dis)
np.save(os.path.join(weight_shift_dir, 'shift_angles.npy'), shift_angles)
# %%####画图
# cell = 5
plt.figure(figsize=(10, 10))  # 画图##################################
# plt.scatter(W_dis[cell, :, 3], W_dis[cell, :, 4], c=W_dis[5, :, 1])
# plt.scatter(shift_dis*np.cos(shift_angles),
#             shift_dis*np.sin(shift_angles))  # ,c=shift_angles)
# plt.scatter(rand_shift[:, 0], rand_shift[:, 1])

# plt.hist(shift_angles, 20)
# plt.hist(shift_dis, 20)
# plt.hist(shift_dis_rand, 20)
# 不同相位角度
plt.scatter(real_phase[0, :][significant_r0][indice_shiftgood],
            real_phase[1, :][significant_r0][indice_shiftgood], c=shift_angles, cmap='hsv_r', s=50)
# plt.scatter(real_phase[0, :],
#             real_phase[1, :], c=shift_angles0, cmap='hsv_r', s=50)
# plt.colorbar()
# print(np.mean(all_shift[:, 0]), np.mean(all_shift[:, 1]))
# n = GC_good_phase  # 求不同相位间的权重
# W_dis2 = []
plt.show()
# %%#相位权重-与拟合的抛物线#################################################
# plt.figure(figsize=(10, 10))

# cell = 2
# print(allpopt[cell][2]/np.pi*180)
# mask = np.ones(d_phase.shape[1], dtype=bool)  # 创建一个全True的布尔数组
# mask[cell] = False  # 将cell位置设置为False
# plt.scatter(d_phase[cell, mask, 0], d_phase[cell,
#             mask, 1], c=hh_ind[mask, cell], s=50)

# # plt.colorbar()
# X, Y, Z = func.generate_parabola_points(
#     allpopt[cell], num_points=100, radius_range=(0, 1))
# X, Y = X*(spcing_mean/2), Y*(spcing_mean/2)
# contour_levels = np.linspace(Z.min(), Z.max(), 10)
# cf = plt.contourf(X, Y, Z, levels=contour_levels, cmap='plasma', alpha=0.1)
# plt.scatter(allpopt[cell][1]*np.cos(allpopt[cell][2])*(spcing_mean/2),
#             allpopt[cell][1]*np.sin(allpopt[cell][2])*(spcing_mean/2), c='r')
# plt.axhline(0, color='black', linewidth=1)  # Y轴
# plt.axvline(0, color='black', linewidth=1)  # X轴
# cbar = plt.colorbar(cf)
# cbar.set_label('Parabola Value')
# %%求shift，有问题，直接求dx,dy
# shift#相位差dx,dy，从real_phase得到，不需要考虑self_phase
# ncell = len(W_dis)
# all_xyW = np.array([W_dis[:, :, 3], W_dis[:, :, 4],
#                    W_dis[:, :, 1]]).transpose((1, 2, 0))
# all_shift = np.zeros((ncell, 2))  # np.random.rand(*shape)

# # original_slice = W_dis[:, :, 1].copy()
# # flattened = original_slice.flatten()
# # np.random.shuffle(flattened)  # 注意：shuffle 直接在原数组上修改
# # shuffled_slice = flattened.reshape(original_slice.shape)
# all_xyW_rand = np.array([W_dis[:, :, 3], W_dis[:, :, 4],
#                          np.random.rand(*W_dis[:, :, 1].shape)]).transpose((1, 2, 0))
# # all_xyW_rand = np.array([W_dis[:, :, 3], W_dis[:, :, 4],
# #                          shuffled_slice]).transpose((1, 2, 0))
# rand_shift = np.zeros((ncell, 2))
# print(np.mean(np.abs(all_xyW[:, :, 0])), np.mean(
#     np.abs(all_xyW[:, :, 1])), np.mean(np.abs(all_xyW[:, :, 2])))
# for i in range(len(W_dis)):
#     # print(np.shape(all_xyW[i]))
#     all_shift[i, 0], all_shift[i, 1] = func.calculate_centroid(
#         all_xyW[i],  spcing_mean)
#     rand_shift[i, 0], rand_shift[i, 1] = func.calculate_centroid(
#         all_xyW_rand[i], spcing_mean)
# # all_shift = all_shift-self_phase.transpose((1, 0))
# # rand_shift = rand_shift-self_phase.transpose((1, 0))
# shift_angles = np.arctan2(all_shift[:, 1], all_shift[:, 0])
# shift_dis = np.sqrt(all_shift[:, 0]**2+all_shift[:, 1]**2)

# shift_angles_rand = np.arctan2(rand_shift[:, 1], rand_shift[:, 0])
# shift_dis_rand = np.sqrt(rand_shift[:, 0]**2+rand_shift[:, 1]**2)
# print(np.mean(all_shift, axis=0), np.mean(
#     np.abs(all_shift), axis=0), np.mean(shift_dis))
