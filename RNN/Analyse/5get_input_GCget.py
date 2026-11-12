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

data_name = str(np.load('data_name.npy',  allow_pickle=True))
print(data_name)
# 载入数据
folder_path = os.path.join(
    current_dir, '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)

scores_dir = os.path.join(current_dir, 'data', data_name, 'scores')
cellid_dir = os.path.join(current_dir, 'data', data_name, 'cellid')
phases_dir = os.path.join(current_dir, 'data', data_name, 'phases')
weight_shift_dir = os.path.join(current_dir, 'data', data_name, 'weight_shift')
HDV_input_dir = os.path.join(current_dir, 'data', data_name, 'HDV_input')
os.makedirs(HDV_input_dir, exist_ok=True)
###############
GC_shift = np.load(os.path.join(
    weight_shift_dir, 'GC_shift.npy'), allow_pickle=True)
shift_dis = np.load(os.path.join(
    weight_shift_dir, 'shift_dis.npy'), allow_pickle=True)
shift_angles = np.load(os.path.join(
    weight_shift_dir, 'shift_angles.npy'), allow_pickle=True)

# 求网格细胞接收到输入的角度

HDV_input = func.RNN_inputcells(nbins=24)
# 得到网格细胞接受到的外界输入，已经来自rnn层内部的输入。
ncells = np.shape(rnn0.W_hh)[0]
allcell = np.linspace(0, ncells-1, ncells).astype(int)
OUT_cells = allcell
get_input_cells = GC_shift
HDV_from_input = func.cellget_input(get_input_cells, rnn0.W_ih, HDV_input)
HDV_from_rnn = func.get_rnnHDV(
    get_input_cells, rnn0.W_hh, OUT_cells, rnn0.HDV_tuning)

# %%
# 将得到的HDV按照偏移旋转，后叠加
HDV_from_input_shift = func.HDV_shift(HDV_from_input, shift_angles)
HDV_from_rnn_shift = func.HDV_shift(HDV_from_rnn, shift_angles)
sumHDV = func.stack_and_normalize(
    HDV_from_input_shift+HDV_from_rnn_shift, nor=True)
sumHDV_input = func.stack_and_normalize(
    HDV_from_input_shift, nor=True)  # False
sumHDV_rnn = func.stack_and_normalize(HDV_from_rnn_shift, nor=True)
line_2 = func.lines_0_180(sumHDV)
np.save(os.path.join(HDV_input_dir, 'HDV_from_input.npy'), HDV_from_input)
np.save(os.path.join(HDV_input_dir, 'HDV_from_rnn.npy'), HDV_from_rnn)
np.save(os.path.join(HDV_input_dir, 'HDV_from_input_shift.npy'),
        HDV_from_input_shift)
np.save(os.path.join(HDV_input_dir, 'HDV_from_rnn_shift.npy'), HDV_from_rnn_shift)
np.save(os.path.join(HDV_input_dir, 'sumHDV.npy'), sumHDV)
np.save(os.path.join(HDV_input_dir, 'sumHDV_input.npy'), sumHDV_input)
np.save(os.path.join(HDV_input_dir, 'sumHDV_rnn.npy'), sumHDV_rnn)
np.save(os.path.join(HDV_input_dir, 'line_2.npy'), line_2)
diff_slop = func.dis_slop(line_2[0], line_2[1])
np.save(os.path.join(HDV_input_dir, 'diff_slop.npy'), diff_slop)
# %%#如果angle是随机的.随机情况下求直线的平均值，标准差。
try_time = 200
bins = np.shape(HDV_from_input)[1]
shift_angles_rand = np.random.uniform(-np.pi,
                                      np.pi, (try_time, len(shift_angles)))
line_2_rand = np.zeros((try_time, 2, bins))
for i in range(try_time):
    HDV_rand = func.HDV_shift(
        HDV_from_input+HDV_from_rnn, shift_angles_rand[i])
    sumHDV_r = func.stack_and_normalize(HDV_rand, nor=True)
    line_2_rand[i] = func.lines_0_180(sumHDV_r)
mean_line_2 = np.mean(line_2_rand, axis=0)  # 形状 [2, 24]
std_line_2 = np.std(line_2_rand, axis=0)
np.save(os.path.join(HDV_input_dir, 'line_2_rand.npy'), line_2_rand)
np.save(os.path.join(HDV_input_dir, 'mean_line_2.npy'), mean_line_2)
np.save(os.path.join(HDV_input_dir, 'std_line_2.npy'), std_line_2)
diff_slop_rand = np.zeros(try_time)
for i in range(try_time):
    diff_slop_rand[i] = func.dis_slop(line_2_rand[i, 0], line_2_rand[i, 1])
np.save(os.path.join(HDV_input_dir, 'diff_slop_rand.npy'), diff_slop_rand)
# %%#网格细胞的放电也有一定的HD调节
HDV_gc_shift = func.HDV_shift(rnn0.HDV_tuning[GC_shift], shift_angles)
sumHDV_gc = func.stack_and_normalize(
    HDV_gc_shift, nor=True)
plt.figure(figsize=(10, 10))
# plt.pcolormesh(sumHDV_rnn.T)
# plt.pcolormesh(sumHDV_input.T)
plt.pcolormesh(sumHDV_gc.T)
plt.colorbar()
plt.show()
# %%
f_plot.drawmanyT(rnn0.HDV_tuning[GC_shift][:36])
# f_plot.drawmanyT(HDV_gc_shift[:36])
# %%
# plt.figure(figsize=(10, 10))  # 画图##################################
# plt.plot(line_2.T)
# x = np.arange(mean_line_2.shape[1])

# # 绘制第一个序列的平均值及其标准差范围
# plt.plot(x, mean_line_2[0], label='Mean of Sequence 1', color='blue')
# plt.fill_between(x, mean_line_2[0] - std_line_2[0], mean_line_2[0] +
#                  std_line_2[0], color='blue', alpha=0.3, label='Std Dev of Sequence 1')

# # 绘制第二个序列的平均值及其标准差范围
# plt.plot(x, mean_line_2[1], label='Mean of Sequence 2', color='red')
# plt.fill_between(x, mean_line_2[1] - std_line_2[1], mean_line_2[1] +
#                  std_line_2[1], color='red', alpha=0.3, label='Std Dev of Sequence 2')
# plt.imshow(HDV_input[2])
# plt.imshow(HDV_from_rnn_shift[6])
# plt.pcolormesh(sumHDV.T)
# plt.plot(line_2.T)
# plt.plot(mean_line_2.T)
# plt.pcolormesh(sumHDV_r.T)
# plt.imshow(np.mean(HDV_from_rnn, axis=0))
# plt.colorbar()
# plt.scatter(W_dis[cell, :, 3], W_dis[cell, :, 4], c=W_dis[5, :, 1])
# plt.scatter(all_shift[:, 0], all_shift[:, 1])
# plt.scatter(rand_shift[:, 0], rand_shift[:, 1])
# plt.hist(shift_angles)
# %%
# f_plot.drawmanyT(HDV_from_rnn[:25]+HDV_from_input[:25])HDV_from_input_shift
# f_plot.drawmanyT(HDV_from_rnn_shift[:36]+HDV_from_input_shift[:36])
# f_plot.drawmanyT(HDV_from_input_shift[:36])
# %%
# f_plot.drawmanyT(HDV_from_rnn_shift[:36]+HDV_from_input_shift[:36])
# f_plot.drawmanyT(HDV_from_rnn_shift[:36])
# f_plot.drawmanyT(HDV_from_input_shift[:36])
# %%
plt.figure(figsize=(10, 10))
# plt.pcolormesh(sumHDV_rnn.T)
# plt.pcolormesh(sumHDV_input.T)
plt.pcolormesh(sumHDV.T)
plt.colorbar()
plt.show()
# %%
# grid_stats = np.load(os.path.join(
#     scores_dir, 'grid_stats.npy'), allow_pickle=True)
# %%
