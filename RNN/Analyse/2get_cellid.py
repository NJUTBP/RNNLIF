# 根据得分给神经元分类，得到cell_id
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
# 载入数据

data_name = str(np.load('data_name.npy',  allow_pickle=True))
# data_name = 'epoch_140'
print('use_data_file:', data_name)
folder_path = os.path.join(
    current_dir, '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)

scores_dir = os.path.join(current_dir, 'data', data_name, 'scores')
cellid_dir = os.path.join(current_dir, 'data', data_name, 'cellid')
os.makedirs(cellid_dir, exist_ok=True)
# 加载细胞得分
grid_scores = np.load(os.path.join(
    scores_dir, 'grid_scores.npy'), allow_pickle=True)
# grid_stats = np.load(os.path.join(scores_dir, 'grid_stats.npy'), allow_pickle=True)
hd_scores = np.load(os.path.join(
    scores_dir, 'hd_scores.npy'), allow_pickle=True)
v_slop = np.load(os.path.join(scores_dir, 'v_slops.npy'), allow_pickle=True)


# %%
# 根据平均放电频率，分类.后续分类只考虑放电率较大的
fir_mean = np.mean(rnn0.hd_tuning, axis=1)
# weight_out_mean = np.mean(np.abs(rnn0.W_hh), axis=0)
# used_score = fir_mean*weight_out_mean
# total = np.sum(used_score)
# sorted_indices = np.argsort(used_score)[::-1]  # 使用argsort获得排序后的索引，[::-1]实现降序
# cumulative_sum = np.cumsum(used_score[sorted_indices])
# cumulative_contribution = cumulative_sum / total
# threshold_index = np.argmax(cumulative_contribution >= 0.99)

# required_neurons = threshold_index + 1
# # 获取对应的原始索引
# use_cell = sorted_indices[:required_neurons]

total = np.sum(fir_mean)
sorted_indices = np.argsort(fir_mean)[::-1]  # 使用argsort获得排序后的索引，[::-1]实现降序
cumulative_sum = np.cumsum(fir_mean[sorted_indices])
cumulative_contribution = cumulative_sum / total
threshold_index = np.argmax(cumulative_contribution >= 0.99)
required_neurons = threshold_index + 1
use_cell = sorted_indices[:required_neurons]

np.save(os.path.join(cellid_dir, 'cumulative_contribution.npy'),
        cumulative_contribution)
np.save(os.path.join(cellid_dir, 'fir_mean.npy'), fir_mean)
# np.save(os.path.join(cellid_dir, 'used_score.npy'), used_score)
np.save(os.path.join(cellid_dir, 'use_cell.npy'), use_cell)
print(len(use_cell))

# 在不同速度、方向hdv的放电区域小于1/16则被排除掉,得到use_cell
# matrices = rnn0.HDV_tuning
# hdvbin = np.shape(matrices)[1]*np.shape(matrices)[2]
# zero_counts = [np.sum(matrix == 0) for matrix in matrices]  # 记录hdv调谐中放电为0的个数
# use_cell = np.array([i for i in range(len(zero_counts))
#                     if zero_counts[i] < hdvbin*90/100])  # hdvbin*3/4  # 速度方向空间中，15/16的区域全为0，就排除
in_used = np.zeros(len(fir_mean))  # 23/24=1275-3/4=1127
in_used[use_cell] = 1
print('used cell', len(use_cell))
##
# %%
# 网格细胞、头朝向的标准是什么。0.6gc/0.3hd
# 计算相位时用GC_real，HD用HD_high
GC_high = np.where((grid_scores > 0.6) & (in_used == 1))[0]
HD_high = np.where((hd_scores > 0.3) & (in_used == 1))[0]  # 后续研究
Conj_cell = func.find_common(GC_high, HD_high)
GC_real = func.cut_common(GC_high, HD_high)  # 纯网格
HD_real = func.cut_common(HD_high, GC_high)  # 纯头朝向
None_real = func.cut_common(func.cut_common(use_cell, GC_high), HD_high)

# np.save(os.path.join(cellid_dir, 'use_cell.npy'), use_cell)
np.save(os.path.join(cellid_dir, 'GC_high.npy'), GC_high)
np.save(os.path.join(cellid_dir, 'HD_high.npy'), HD_high)
np.save(os.path.join(cellid_dir, 'Conj_cell.npy'), Conj_cell)
np.save(os.path.join(cellid_dir, 'GC_real.npy'), GC_real)
np.save(os.path.join(cellid_dir, 'HD_real.npy'), HD_real)
np.save(os.path.join(cellid_dir, 'None_real.npy'), None_real)

# 排序
interested_scores = grid_scores[GC_real]
sorted_indices_in_interested = np.argsort(interested_scores)
GC_real_sorted = GC_real[sorted_indices_in_interested]

interested_scores = hd_scores[HD_real]
sorted_indices_in_interested = np.argsort(interested_scores)
HD_real_sorted = HD_real[sorted_indices_in_interested]
np.save(os.path.join(cellid_dir, 'GC_real_sorted.npy'), GC_real_sorted)
np.save(os.path.join(cellid_dir, 'HD_real_sorted.npy'), HD_real_sorted)
# %%
# # 分析bandcell,求2维傅里叶变换
# imgs = rnn0.rate_map
# plot_cell = GC_high[1]
# # 对每张图片进行2D傅里叶变换
# fft_results0 = np.zeros_like(imgs, dtype=complex)
# for i in range(imgs.shape[0]):
#     fft_results0[i] = np.fft.fft2(imgs[i])

# # 如果你只关心幅度谱，可以计算如下：
# magnitude_spectrum = np.abs(fft_results0)

# # 若要查看结果，比如第一张图片的幅度谱
# fig, axs = plt.subplots(1, 2, figsize=(10, 5))
# axs[0].imshow(imgs[plot_cell])
# # 使用对数缩放以便更好地可视化
# # plt.imshow(np.log(magnitude_spectrum[plot_cell]), cmap='gray')
# plt.imshow(magnitude_spectrum[plot_cell], cmap='gray')
# plt.title('Magnitude Spectrum of the First Image')
# plt.show()


# %%#求傅里叶频谱
fft_power = func.get_allmaxfft_power(rnn0.rate_map)
# shuffle_hold = func.fft_p_threshold(rnn0.rate_map[use_cell], n_shuffles=200)

# %%
power_shuffle_hold = 14
Periodic_cell = np.where(np.array(fft_power) > power_shuffle_hold)[0]
# periodic_ind = np.where(np.array(fft_power) > power_shuffle_hold)
# Periodic_cell = use_cell[periodic_ind]
Unperiodic_cell = func.cut_common(use_cell, Periodic_cell)
HD_peri = func.find_common(HD_high, Periodic_cell)
HD_unperi = func.find_common(HD_high, Unperiodic_cell)
print(len(use_cell), len(Periodic_cell), len(Unperiodic_cell))
print(len(HD_high), len(HD_peri), len(HD_unperi))
np.save(os.path.join(cellid_dir, 'power_shuffle_hold.npy'), power_shuffle_hold)
np.save(os.path.join(cellid_dir, 'fft_power.npy'), fft_power)
np.save(os.path.join(cellid_dir, 'Periodic_cell.npy'), Periodic_cell)
np.save(os.path.join(cellid_dir, 'Unperiodic_cell.npy'), Unperiodic_cell)
np.save(os.path.join(cellid_dir, 'HD_peri.npy'), HD_peri)
np.save(os.path.join(cellid_dir, 'HD_unperi.npy'), HD_unperi)
# %%
# f_plot.drawmany(rnn0.rate_map[HD_unperi])
# f_plot.drawHD(rnn0.hd_tuning[HD_unperi])
# f_plot.drawHD(rnn0.v_tuning[HD_unperi])
# %%
sparsity = func.calculate_sparsity(rnn0.rate_map, rnn0.rate_count)
# sparsity_rand = func.calculate_sparsity(
#     np.random.rand(1000, 50, 50), np.ones_like(rnn0.rate_count))
sparsity_threshold = 0.4
SP_big = np.where(sparsity > sparsity_threshold)[0]
SP_small = np.where(sparsity <= sparsity_threshold)[0]
print(len(SP_small), len(func.find_common(SP_small, use_cell)))
sparse_HD = func.find_common(SP_big, HD_high)
nosparse_HD = func.find_common(SP_small, HD_high)
print(len(HD_high), len(sparse_HD), len(nosparse_HD), sparsity_threshold)
np.save(os.path.join(cellid_dir, 'sparsity.npy'), sparsity)
np.save(os.path.join(cellid_dir, 'SP_big.npy'), SP_big)
np.save(os.path.join(cellid_dir, 'SP_small.npy'), SP_small)
np.save(os.path.join(cellid_dir, 'sparse_HD.npy'), sparse_HD)
np.save(os.path.join(cellid_dir, 'nosparse_HD.npy'), nosparse_HD)

# spatial_information = func.calculate_spatial_information(
#     rnn0.rate_map, rnn0.rate_count)
# SI_rand = func.calculate_spatial_information(
#     np.random.rand(1000, 50, 50), np.ones_like(rnn0.rate_count))
# SI_hold = 0.15
# SI_big = np.where(spatial_information > SI_hold)[0]
# SI_small = np.where(spatial_information <= SI_hold)[0]
# %%
# f_plot.drawmany(rnn0.rate_map[HD_peri[:25]])
# %%
# plt.figure(figsize=(10, 10))
# plt.hist(sparsity[use_cell], 20)
# plt.hist(sparsity_rand, 20)
# plt.hist(SI_rand, 20)
# plt.hist(fft_power, 20)
# plt.hist(shuffle_hold, 20)
# plt.hist(zero_counts, 100)
# # plt.hist(fir_mean[use_cell], 100)
# plt.plot(cumulative_contribution)

# %%
# fir_mean=np.mean(rnn0.hd_tuning,axis=1)
# %%
# f_plot.drawmany(rnn0.rate_map[func.find_common(SP_small, use_cell)][:36])
# f_plot.drawmany(rnn0.rate_map[sparse_HD][:49])
# f_plot.drawmany(rnn0.rate_map[nosparse_HD])
# f_plot.drawHD(rnn0.hd_tuning[nosparse_HD])
# f_plot.drawHD(rnn0.v_tuning[nosparse_HD])
# %%
# f_plot.drawmany(rnn0.rate_map[sparse_HD][:49])

# %%
