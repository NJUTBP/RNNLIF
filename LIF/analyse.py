from skimage import transform
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.optimize import curve_fit
from scipy.signal import correlate2d
from scipy.stats import pearsonr, multivariate_normal
from scipy import ndimage
from scipy import signal
import scipy
from scipy.interpolate import griddata
from cv2 import connectedComponentsWithStats
from scipy import sparse
from scipy.ndimage import convolve1d
from scipy.ndimage import shift, gaussian_filter
import opexebo
import numpy as np
import os
import sys
import copy
import concurrent.futures
from concurrent.futures import ProcessPoolExecutor
# used
import matplotlib.pyplot as plt
import importlib
import model
importlib.reload(model)


# import multiprocessing
# from multiprocessing import Pool
# from multiprocessing import set_start_method

# ####处理放电spike#####


def f_gaussian(x, sig):  # 高斯函数
    return np.exp(-x**2/(2*sig**2))/(sig*np.sqrt(2*np.pi))


def f_gaussian1(x, sig):  # 高斯函数[0-1]
    return np.exp(-x**2/(2*sig**2))


def time2trainxy(sptime, T, Nx, Ny, t_l=20):
    # 计算时间区间
    n_t = int(T * 1000 / t_l)
    bins = np.arange(0, T * 1000 + t_l, t_l)  # 定义区间边界
    train = np.zeros((Nx, Ny, n_t), dtype=int)
    for i in range(Nx):
        for j in range(Ny):
            # 使用 np.digitize 将 spike 时间分配到区间
            indices = np.digitize(sptime[i, j], bins) - 1
            # 使用 np.bincount 统计每个区间的 spike 数量
            train[i, j] = np.bincount(indices, minlength=n_t)

    return train


def time2train_1(sptime, T, N_i=256, t_l=20):  # 处理一维序列
    n_t = int(T*1000/t_l)
    train = np.zeros((N_i, n_t))
    for i in range(N_i):
        train[i], _ = np.histogram(
            sptime[i], bins=range(0, T*1000 + t_l, t_l))
    return train


def get_gauss_core(dt_bin, t_smooth=100):
    # 计算高斯核
    xsig = int(6 * t_smooth / dt_bin)  # 滑窗口的长度
    co_x = np.arange(-xsig, xsig + 1) * dt_bin / 1000  # 计算时间，单位秒
    core = f_gaussian(co_x, t_smooth / 1000)
    return core


def train2rate(train, core):
    # 使用 scipy.ndimage.convolve1d 进行卷积
    return convolve1d(train, core, axis=2, mode='constant')

# ######求轨迹函数########


def rate2square(pars, rateE):  # 把正方形叠加，2*3块，方便后续求位置
    nx = np.shape(rateE)[0]
    ny = np.shape(rateE)[1]
    Ntime = 3
    # 第一步，单纯地重复，扭曲的正方形
    if len(np.shape(rateE)) == 3:
        tt = np.shape(rateE)[2]
        rate_squ = np.zeros((Ntime*nx, Ntime*ny, tt))
        rate_squ[:, :ny, :] = np.tile(rateE, ((Ntime), 1, 1))
        rate_squ[:, ny:2*ny, :] = np.tile(rateE, ((Ntime), 1, 1))
#         rate_squ[int(nx/2):int(nx/2)+nx*2,ny:2*ny,:]=np.tile(rateE, (2, 1,1))
        rate_squ[:, 2*ny:, :] = np.tile(rateE, ((Ntime), 1, 1))
    if len(np.shape(rateE)) == 2:
        rate_squ = np.zeros(((Ntime)*nx, Ntime*ny))
        rate_squ[:, :ny] = np.tile(rateE, ((Ntime), 1))
        rate_squ[:, ny:2*ny] = np.tile(rateE, ((Ntime), 1))
#         rate_squ[int(nx/2):int(nx/2)+nx*2,ny:2*ny]=np.tile(rateE, (2, 1))
        rate_squ[:, 2*ny:] = np.tile(rateE, ((Ntime), 1))
    # 上面矩阵值，在神经片上的位置.
    # xplt3, yplt3 = np.mgrid[:(Ntime)*nx, :Ntime*ny]
    # xplt3 = xplt3 + yplt3/2  # *Nx/Ny
    # yplt3 = yplt3*(np.sqrt(3)/2)
    # points = np.vstack((xplt3.ravel(), yplt3.ravel())).T

    points_ij = model.get_points_ij(pars, int(Ntime*nx), int(Ntime*ny))
    points = points_ij.reshape(-1, 2)

    # 设定新的更大矩阵的大小，新的位置
    Nx_new, Ny_new = int(nx*(Ntime)*1.5) + 1, int(ny *
                                                  Ntime/2*np.sqrt(3))+1
#     x_new = np.linspace(xplt3.min(), xplt3.max(), Nx_new)
#     y_new = np.linspace(yplt3.min(), yplt3.max(), Ny_new)
    x_new = range(Nx_new)
    y_new = range(Ny_new)
    x_new, y_new = np.meshgrid(x_new, y_new)  # 注意这里交换顺序
    # 有一堆值value，它们的位置是points。
    # 现在我要把它们映射到(x_new, y_new)上，得到(x_new, y_new)上每处的值
    if len(np.shape(rateE)) == 2:
        return griddata(points, rate_squ.ravel(), (x_new, y_new), method='cubic')
    A_new_all = np.empty((Ny_new, Nx_new, tt))
    for i in range(tt):
        values = rate_squ[:, :, i].ravel()
        A_new_all[:, :, i] = griddata(
            points, values, (x_new, y_new), method='cubic')
    return A_new_all

# 配套getP，得到xi,新位置在xreal上修改。


def adjust_value(xreal, xi, dn=32):
    # 计算 xi 和 xreal 的差值
    diff = xi - xreal
    # 计算差值除以32的最接近的整数
    n = round(diff / dn)
    # 计算调整后的 xi 值
    adjusted_xi = xi - n * dn
    return adjusted_xi


def getrealP(pars, F):  # 先高斯平滑。找到离中间最近的bump的中心位置,得到真实位置
    Nx = pars['Nx']
    Ny = pars['Ny']
    n = np.shape(F)[0]
    boxx = np.shape(F)[1]
    boxy = np.shape(F)[2]

    x = np.zeros(n)
    y = np.zeros(n)
    x_real = np.zeros(n)
    y_real = np.zeros(n)
    target_point = np.array([(boxx) / 2, (boxy) / 2]) - 1
    if pars['position_isZ']:
        dy = Ny
    else:
        dy = Ny/2*np.sqrt(3)  # 六边形排布
    for i in range(n):
        array_2d = F[i]
        binary_image = (array_2d > 0.5).astype(
            np.uint8)  # array经过归一化了，取最大的几个bump
        # 连通区域分析
        num_labels, labels, stats, _ = connectedComponentsWithStats(
            binary_image)
        # 提取所有前景像素的坐标和权重
        y_indices, x_indices = np.where(labels > 0)
        labels_flat = labels[y_indices, x_indices] - 1  # 转换为0-based索引
        weights = array_2d[y_indices, x_indices]

        # 计算每个标签的加权总和
        valid_labels = np.unique(labels_flat)
        sum_weights = np.bincount(
            labels_flat, weights=weights, minlength=num_labels-1)[valid_labels]
        mask = sum_weights > 0
        valid_labels = valid_labels[mask]
        sum_weights = sum_weights[mask]
        sum_x = np.bincount(labels_flat, weights=x_indices *
                            weights, minlength=num_labels-1)[valid_labels]
        sum_y = np.bincount(labels_flat, weights=y_indices *
                            weights, minlength=num_labels-1)[valid_labels]
        centroids = np.column_stack((sum_x / sum_weights, sum_y / sum_weights))

        # 计算最近质心
        distances = np.linalg.norm(centroids - target_point, axis=1)
        closest_idx = np.argmin(distances)
        closest_centroid = centroids[closest_idx]
        x[i] = closest_centroid[0]
        y[i] = closest_centroid[1]

        if i == 0:
            x_real[0] = x[0]
            y_real[0] = y[0]
        if i > 0:  # 根据上时刻bump位置，与这时刻位置得到x,y_real
            x_real[i] = adjust_value(x_real[i-1], x[i], Nx/2)
            y_real[i] = adjust_value(y_real[i-1], y[i], dy)
#         print(x[i],y[i],x_real[i],y_real[i])
    x_real = x_real-x_real[0]
    y_real = y_real-y_real[0]
    return x_real, y_real


def getrealP_old(pars, F):
    Nx = pars['Nx']
    Ny = pars['Ny']
    n = np.shape(F)[0]
    boxx = np.shape(F)[1]
    boxy = np.shape(F)[2]

    x = np.zeros(n)
    y = np.zeros(n)
    x_real = np.zeros(n)
    y_real = np.zeros(n)
    if pars['position_isZ']:
        dy = Ny
    else:
        dy = Ny/2*np.sqrt(3)  # 六边形排布
#     dy=Ny
    for i in range(n):
        array_2d = F[i]
#         if i==8 or i==9:
#             plt.figure(figsize=(6,6))
#             plt.pcolormesh(array_2d)

        binary_image = (array_2d > 0.5).astype(
            np.uint8)  # array经过归一化了，取最大的几个bump
        # 连通区域分析
        _, labels, stats, centroids = connectedComponentsWithStats(
            binary_image)
        # 计算每个连通区域的中心坐标
        centers = centroids[1:]  # 跳过背景连通区域

        target_point = np.array([boxy/2, boxx/2])
        distances = np.linalg.norm(centers - target_point, axis=1)
        closest_center_index = np.argmin(distances)

        closest_gaussian_center2 = tuple(
            map(float, centers[closest_center_index]))  # 得到最近最大的位置#########
        x[i] = closest_gaussian_center2[0]
        y[i] = closest_gaussian_center2[1]

        if i == 0:
            x_real[0] = x[0]
            y_real[0] = y[0]
        if i > 0:  # 根据上时刻bump位置，与这时刻位置得到x,y_real
            x_real[i] = adjust_value(x_real[i-1], x[i], Nx/2)
            y_real[i] = adjust_value(y_real[i-1], y[i], dy)
#         print(x[i],y[i],x_real[i],y_real[i])
    x_real = x_real-x_real[0]
    y_real = y_real-y_real[0]
    return x_real, y_real


def rate2xy(pars, rateE, t_start=1, nslice=10):  # 先把rate放在N*2的正方形上#减去开头的也减去最后1秒
    # rateE输入的放电频率，序列。t_start：开始时间秒。nslice:切片间隔
    rate_squ = rate2square(pars,
                           rateE[:, :, t_start*int(1000/pars['dt_bin'])::nslice])
    rate_squ = np.nan_to_num(rate_squ, nan=0.0)

#     plt.figure(figsize=(6,6))
#     plt.pcolormesh(rate_squ[:,:,5])
#     plt.figure(figsize=(6,6))
#     plt.pcolormesh(rate_squ[:,:,6])
#     print(rate_squ.shape)

#     rate_squ = rate_squ.transpose(1, 0, 2)
#     print(rate_squ.shape)
    smoothed_img = gaussian_filter(
        rate_squ, (4, 4, 0), mode='constant', cval=0)  # 平滑
    img_reshaped = np.transpose(smoothed_img, (2, 0, 1))
    # 归一化
    nor_img = (img_reshaped - img_reshaped.min(axis=(1, 2))[:, np.newaxis, np.newaxis]) / (img_reshaped.max(
        axis=(1, 2))[:, np.newaxis, np.newaxis] - img_reshaped.min(axis=(1, 2))[:, np.newaxis, np.newaxis])
    x_values, y_values = getrealP(pars, nor_img)
    return np.array(x_values), np.array(y_values)

# #####读rand_shift的轨迹数据xy#######


def spike2float32(spike, Nx, Ny):
    for i in range(Nx):
        for j in range(Ny):
            spike[i, j] = np.array(spike[i, j], dtype=np.float32)
    return spike


def read_rand_shift(result_dir, repeat0):
    all_trajectories = []
    all_xy = []
    for i in range(repeat0):
        # 加载轨迹数据
        trajectory_path = f'{result_dir}/trajectory0{i}.npy'  # 移除 ntime
        trajectory = np.load(trajectory_path, allow_pickle=True).item()

        all_trajectories.append(
            [trajectory['target_x'], trajectory['target_y']])
        xy_path = f'{result_dir}/xy_value0{i}.npy'  # 移除 ntime
        all_xy.append(np.load(xy_path, allow_pickle=True))
    return all_trajectories, np.array(all_xy)


def read_rand_gc_spike(pars, result_dir, repeat0):
    all_GC_spike = [[[[] for _ in range(pars['Ny'])] for _ in range(
        pars['Nx'])] for _ in range(repeat0)]
    for i in range(repeat0):
        spike_path = f'{result_dir}/sptime_GC0{i}.npy'
        all_GC_spike[i] = np.load(spike_path, allow_pickle=True)
    return all_GC_spike


def diff_tra_sheet(scale, trax, tray, x_values, y_values):
    n = np.shape(x_values)
    err = np.sqrt((x_values*scale-trax)**2+(y_values*scale-tray)**2)
    err_mean = np.sum(np.sqrt((x_values*scale-trax) **
                      2+(y_values*scale-tray)**2))/n
    return err, err_mean

# ############读取pool模拟的长轨迹数据，多段数据拼接来，模拟误差校正###############
# def adjust_spike_times(sptime_GC, T,cutT, i):#减去cutT以前的放电数据，在加上时长i
#     adjusted_sptime_GC = np.empty_like(sptime_GC, dtype=object)

#     for row_idx in range(sptime_GC.shape[0]):
#         for col_idx in range(sptime_GC.shape[1]):
#             # 获取当前列表
#             current_list = sptime_GC[row_idx, col_idx]
#             current_list = [num-cutT*1000 for num in current_list if num >= cutT*1000]

#             # 将常数加到列表中的每个元素上
#             adjusted_list = [elem + i * 1000 * (T-cutT) for elem in current_list]

#             # 将调整后的列表放入新数组
#             adjusted_sptime_GC[row_idx, col_idx] = adjusted_list

#     return adjusted_sptime_GC


def adjust_spike_times(sptime_GC, T, cutT, i):
    # 预计算常量
    cutT_ms = cutT * 1000  # 将 cutT 转换为毫秒
    offset = i * 1000 * (T - cutT)  # 计算偏移量

    # 初始化结果数组
    adjusted_sptime_GC = np.empty_like(sptime_GC, dtype=object)

    # 遍历每个元素
    for row_idx in range(sptime_GC.shape[0]):
        for col_idx in range(sptime_GC.shape[1]):
            # 将列表转换为 numpy 数组
            current_array = np.array(sptime_GC[row_idx, col_idx])

            # 过滤和调整时间
            filtered_array = current_array[current_array >= cutT_ms]  # 过滤
            adjusted_array = filtered_array - cutT_ms + offset  # 调整时间

            # 将结果放回数组
            adjusted_sptime_GC[row_idx, col_idx] = adjusted_array.tolist()

    return adjusted_sptime_GC


def adjust_spike_times_one(sptime_GC, cutT):
    cutT_ms = cutT * 1000
    adjusted_sptime_GC = np.empty_like(sptime_GC, dtype=object)
    for row_idx in range(sptime_GC.shape[0]):
        for col_idx in range(sptime_GC.shape[1]):
            current_array = np.array(sptime_GC[row_idx, col_idx])
            adjusted_array = current_array - cutT_ms
            adjusted_array = adjusted_array[adjusted_array >= 0]
            adjusted_sptime_GC[row_idx, col_idx] = adjusted_array.tolist()
    return adjusted_sptime_GC


def read_place_fire(pars, folder_path, n_file, cutT):
    trajectory_path = os.path.join(
        folder_path, f'trajectory_{n_file}.npy')
    trajectory = np.load(trajectory_path, allow_pickle=True).item()

    sptime_GC_path = os.path.join(
        folder_path, f'sptime_GC_{n_file}.npy')
    sptime_GC = np.load(sptime_GC_path, allow_pickle=True)

    sptime_CONJp_path = os.path.join(
        folder_path, f'sptime_CONJp_{n_file}.npy')
#         trajectory_path = f'pool/trajectory_{seeds[i]}.npy'
    sptime_CONJp = np.load(sptime_CONJp_path, allow_pickle=True)

    sptime_CONJn_path = os.path.join(
        folder_path, f'sptime_CONJn_{n_file}.npy')
#         trajectory_path = f'pool/trajectory_{seeds[i]}.npy'
    sptime_CONJn = np.load(sptime_CONJn_path, allow_pickle=True)

    sptime_pre_path = os.path.join(
        folder_path, f'sptime_pre_{n_file}.npy')
#         trajectory_path = f'pool/trajectory_{seeds[i]}.npy'
    sptime_pre = np.load(sptime_pre_path, allow_pickle=True)

    sptime_I_path = os.path.join(
        folder_path, f'sptime_I_{n_file}.npy')
#         trajectory_path = f'pool/trajectory_{seeds[i]}.npy'
    sptime_I = np.load(sptime_I_path, allow_pickle=True)
    sptime_GC = adjust_spike_times_one(sptime_GC, cutT)
    sptime_CONJp = adjust_spike_times_one(sptime_CONJp, cutT)
    sptime_CONJn = adjust_spike_times_one(sptime_CONJn, cutT)
    sptime_pre = adjust_spike_times_one(sptime_pre, cutT)
    sptime_I = adjust_spike_times_one(sptime_I, cutT)
    return trajectory, sptime_GC, sptime_CONJp, sptime_CONJn, sptime_pre, sptime_I


def read_saved_files(pars, folder_path, seeds, T,  cutT=5):
    Nx = pars['Nx']
    Ny = pars['Ny']
    NIx = pars['NIx']
    NIy = pars['NIy']

    all_trajectories = []
    all_sptime_GC = [[[] for _ in range(Ny)] for _ in range(Nx)]
    all_sptime_CONJp = [[[] for _ in range(Ny)] for _ in range(Nx)]
    all_sptime_CONJn = [[[] for _ in range(Ny)] for _ in range(Nx)]
    # all_sptime_I = [[[] for _ in range(28+28+28)] for _ in range(32)]
    all_sptime_I = [[[] for _ in range(NIy)] for _ in range(int(3*NIx))]
    # all_sptime_I = [[[] for _ in range(NIy*3)] for _ in range(NIx)]
    all_sptime_pre = [[[] for _ in range(Ny)] for _ in range(Nx)]
    for i in range(len(seeds)):
        # 加载轨迹数据
        trajectory_path = os.path.join(
            folder_path, f'trajectory_{seeds[i]}.npy')
#         trajectory_path = f'pool/trajectory_{seeds[i]}.npy'
        trajectory = np.load(trajectory_path, allow_pickle=True).item()
        all_trajectories.append(trajectory)

        # 加载 GC spike times
        sptime_GC_path = os.path.join(folder_path, f'sptime_GC_{seeds[i]}.npy')
#         sptime_GC_path = f'pool/sptime_GC_{seeds[i]}.npy'
        sptime_GC = np.load(sptime_GC_path, allow_pickle=True)
        sptime_GC = adjust_spike_times(sptime_GC, T, cutT,  i)
        for row_idx in range(sptime_GC.shape[0]):
            for col_idx in range(sptime_GC.shape[1]):
                # 将调整后的列表添加到 all_sptime_GC 的对应位置
                all_sptime_GC[row_idx][col_idx].extend(
                    sptime_GC[row_idx, col_idx])
#         all_sptime_GC.append(sptime_GC)

        # 加载 CONJp spike times
        sptime_CONJp_path = os.path.join(
            folder_path, f'sptime_CONJp_{seeds[i]}.npy')
#         sptime_CONJp_path = f'pool/sptime_CONJp_{seeds[i]}.npy'
        sptime_CONJp = np.load(sptime_CONJp_path, allow_pickle=True)
        sptime_CONJp = adjust_spike_times(sptime_CONJp, T, cutT,  i)
#         all_sptime_CONJp.append(sptime_CONJp)
        for row_idx in range(sptime_CONJp.shape[0]):
            for col_idx in range(sptime_CONJp.shape[1]):
                # 将调整后的列表添加到 all_sptime_GC 的对应位置
                all_sptime_CONJp[row_idx][col_idx].extend(
                    sptime_CONJp[row_idx, col_idx])

        # 加载 CONJn spike times
        sptime_CONJn_path = os.path.join(
            folder_path, f'sptime_CONJn_{seeds[i]}.npy')
#         sptime_CONJn_path = f'pool/sptime_CONJn_{seeds[i]}.npy'
        sptime_CONJn = np.load(sptime_CONJn_path, allow_pickle=True)
        sptime_CONJn = adjust_spike_times(sptime_CONJn, T, cutT,  i)
        for row_idx in range(sptime_CONJn.shape[0]):
            for col_idx in range(sptime_CONJn.shape[1]):
                # 将调整后的列表添加到 all_sptime_GC 的对应位置
                all_sptime_CONJn[row_idx][col_idx].extend(
                    sptime_CONJn[row_idx, col_idx])

        sptime_pre_path = os.path.join(
            folder_path, f'sptime_pre_{seeds[i]}.npy')
#         sptime_pre_path = f'pool/sptime_pre_{seeds[i]}.npy'
        sptime_pre = np.load(sptime_pre_path, allow_pickle=True)
        sptime_pre = adjust_spike_times(sptime_pre, T, cutT,  i)
        for row_idx in range(sptime_pre.shape[0]):
            for col_idx in range(sptime_pre.shape[1]):
                # 将调整后的列表添加到 all_sptime_GC 的对应位置
                all_sptime_pre[row_idx][col_idx].extend(
                    sptime_pre[row_idx, col_idx])

        # 加载 I spike times
        sptime_I_path = os.path.join(
            folder_path, f'sptime_I_{seeds[i]}.npy')
        # sptime_I_path = f'pool/sptime_I_{seeds[i]}.npy'
        sptime_I = np.load(sptime_I_path, allow_pickle=True)
        sptime_I = adjust_spike_times(sptime_I, T, cutT, i)
        for row_idx in range(sptime_I.shape[0]):
            for col_idx in range(sptime_I.shape[1]):
                # 将调整后的列表添加到 all_sptime_GC 的对应位置
                all_sptime_I[row_idx][col_idx].extend(
                    sptime_I[row_idx, col_idx])

    sptime_GC = np.empty((Nx, Ny), dtype=object)
    for i in range(Nx):
        for j in range(Ny):
            sptime_GC[i, j] = all_sptime_GC[i][j]

    sptime_CONJp = np.empty((Nx, Ny), dtype=object)
    for i in range(Nx):
        for j in range(Ny):
            sptime_CONJp[i, j] = all_sptime_CONJp[i][j]

    sptime_CONJn = np.empty((Nx, Ny), dtype=object)
    for i in range(Nx):
        for j in range(Ny):
            sptime_CONJn[i, j] = all_sptime_CONJn[i][j]

    sptime_pre = np.empty((Nx, Ny), dtype=object)
    for i in range(Nx):
        for j in range(Ny):
            sptime_pre[i, j] = all_sptime_pre[i][j]

    sptime_I = np.empty((3*NIx, Ny), dtype=object)
    for i in range(3*NIx):
        for j in range(NIy):
            sptime_I[i, j] = all_sptime_I[i][j]
    # return all_trajectories, np.array(all_sptime_GC), np.array(all_sptime_CONJp), np.array(all_sptime_CONJn)#, all_sptime_I
    # return all_trajectories, all_sptime_GC, all_sptime_CONJp, all_sptime_CONJn, all_sptime_pre  # , all_sptime_I
    return all_trajectories, sptime_GC, sptime_CONJp, sptime_CONJn, sptime_pre, sptime_I
# 将删去输入轨迹部分


def cut_target(target, T, cutT, n, bins=20):
    data_list = list(target)
    inter = int((T-cutT)*1000/(bins))
    rem = int((cutT)*1000/(bins))
    # interval_start = 0
    for i in range(n):
        # 计算要删除的起始位置和结束位置
        start_remove = i*inter
        end_remove = i*inter + rem
        # 检查是否越界
        if end_remove > len(data_list):
            end_remove = len(data_list)
        # 使用切片删除元素
        del data_list[start_remove:end_remove]

        # 更新下一个区间的起始位置
#         interval_start += inter-rem  # 注意：由于我们删除了部分元素，实际移动的距离会小于6000
    return np.array(data_list)

# 保存放电序列


def save_sparse_matrix(matrix, result_dir, filename_prefix='trE'):
    """
    将三维矩阵转换为稀疏矩阵并保存。

    参数:
    - matrix: 要保存的三维 numpy 数组。
    - result_dir: 保存文件的目录。
    - filename_prefix: 文件名前缀，默认为 'trE'。
    """
    # 确保保存目录存在
    os.makedirs(result_dir, exist_ok=True)

    # 将三维矩阵展平为一维数组
    flattened_matrix = matrix.reshape(-1)

    # 将展平后的数组转换为稀疏矩阵 (CSR 格式)
    sparse_matrix = sparse.csr_matrix(flattened_matrix)

    # 保存稀疏矩阵
    sparse_filename = f"{filename_prefix}_sparse.npz"
    sparse_filepath = os.path.join(result_dir, sparse_filename)
    sparse.save_npz(sparse_filepath, sparse_matrix)

    # 保存原始形状信息
    shape_filename = f"{filename_prefix}_shape.npy"
    shape_filepath = os.path.join(result_dir, shape_filename)
    np.save(shape_filepath, matrix.shape)


def load_sparse_matrix_int(result_dir, filename_prefix='trE'):
    """
    从文件中加载稀疏矩阵并恢复为原始形状的三维 numpy 数组。

    参数:
    - result_dir: 保存文件的目录。
    - filename_prefix: 文件名前缀，默认为 'trE'。

    返回:
    - 恢复后的三维 numpy 数组。
    """
    # 构建文件路径
    sparse_filename = f"{filename_prefix}_sparse.npz"
    shape_filename = f"{filename_prefix}_shape.npy"
    sparse_filepath = os.path.join(result_dir, sparse_filename)
    shape_filepath = os.path.join(result_dir, shape_filename)

    # 加载稀疏矩阵
    sparse_matrix_loaded = sparse.load_npz(sparse_filepath)

    # 加载原始形状信息
    original_shape = tuple(np.load(shape_filepath))

    # 转换回密集矩阵并恢复原始形状
    dense_flattened_matrix = sparse_matrix_loaded.toarray().astype(int)
    matrix_loaded = dense_flattened_matrix.reshape(original_shape)

    # print(f"稀疏矩阵已从 {sparse_filepath} 加载")
    # print(f"原始形状信息已从 {shape_filepath} 加载")

    return matrix_loaded


# 通过放电序列得到各种调谐曲线
def compute_ratemaps_and_tuning(train1, trajectory, spatial_bins=24, hd_bins=24, v_bins=24, xbox=0.6, vmax=0.4):
    """
    计算空间放电图（ratemap）、方向调谐曲线和速度调谐曲线。
    #x,y,hd,v
    参数:
    - train1: (32, 32, 40000) 放电序列数据
    - x, y: (40000,) 运动位置数据
    - hd: (40000,) 运动方向数据（角度，范围[0, 360)）
    - v: (40000,) 运动速度数据
    - spatial_bins: 空间分bin数量，默认为24
    - hd_bins: 方向分bin数量，默认为24
    - v_bins: 速度分bin数量，默认为24

    返回:
    - ratemap: (32, 32, spatial_bins, spatial_bins) 空间放电图
    - hd_tuning: (32, 32, hd_bins) 方向调谐曲线
    - v_tuning: (32, 32, v_bins) 速度调谐曲线
    """
    # 确保方向数据在[0, 360)范围内
    xcell = np.shape(train1)[0]
    ycell = np.shape(train1)[1]

    x, y, hd, v = trajectory
    hd = hd / np.pi * 180+180
    hd = hd % 360

    # 创建分bin边界
    # x_edges = np.linspace(x.min(), x.max(), spatial_bins + 1)
    # y_edges = np.linspace(y.min(), y.max(), spatial_bins + 1)
    x_edges = np.linspace(-xbox, xbox, spatial_bins + 1)
    y_edges = np.linspace(-xbox, xbox, spatial_bins + 1)
    hd_edges = np.linspace(0, 360, hd_bins + 1)
    v_edges = np.linspace(0, vmax, v_bins + 1)

    # 计算occupancy map（驻留时间图）
    occupancy, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    occupancy = occupancy.T  # 转置以匹配坐标方向

    HDV_occupancy, _, _ = np.histogram2d(hd, v, bins=[hd_edges, v_edges])
    HDV_occupancy = HDV_occupancy.T

    # 计算方向、速度的驻留时间
    hd_occupancy, _ = np.histogram(hd, bins=hd_edges)
    v_occupancy, _ = np.histogram(v, bins=v_edges)

    # 初始化结果数组
    ratemap = np.zeros((xcell, ycell, spatial_bins, spatial_bins))
    HDV_tuing = np.zeros((xcell, ycell, hd_bins, v_bins))
    hd_tuning = np.zeros((xcell, ycell, hd_bins))
    v_tuning = np.zeros((xcell, ycell, v_bins))

    # 计算每个细胞的响应特征
    for i in range(xcell):
        for j in range(ycell):
            # 获取当前细胞的放电数据
            spikes = train1[i, j, :]

            # 计算空间放电图
            spike_counts, _, _ = np.histogram2d(
                x, y, bins=[x_edges, y_edges], weights=spikes)
            spike_counts = spike_counts.T

            # 计算平均放电率并处理零除问题
            with np.errstate(divide='ignore', invalid='ignore'):
                rm = spike_counts / occupancy
            rm[np.isnan(rm) | (occupancy == 0)] = np.nan
            ratemap[i, j] = rm
# HDV
            HDV_counts, _, _ = np.histogram2d(
                hd, v, bins=[hd_edges, v_edges], weights=spikes)
            HDV_counts = HDV_counts.T
            with np.errstate(divide='ignore', invalid='ignore'):
                hdv_t = HDV_counts / HDV_occupancy
            hdv_t[np.isnan(hdv_t) | (HDV_occupancy == 0)] = np.nan
            HDV_tuing[i, j] = hdv_t

            # 计算方向调谐曲线
            hd_spikes, _ = np.histogram(hd, bins=hd_edges, weights=spikes)
            with np.errstate(divide='ignore', invalid='ignore'):
                hd_tc = hd_spikes / hd_occupancy
            hd_tc[np.isnan(hd_tc) | (hd_occupancy == 0)] = 0
            hd_tuning[i, j] = hd_tc

            # 计算速度调谐曲线
            v_spikes, _ = np.histogram(v, bins=v_edges, weights=spikes)
            with np.errstate(divide='ignore', invalid='ignore'):
                v_tc = v_spikes / v_occupancy
            v_tc[np.isnan(v_tc) | (v_occupancy == 0)] = 0
            v_tuning[i, j] = v_tc
    ratemap = ratemap*50  # bin的时间间隔20ms
    hd_tuning = hd_tuning*50
    v_tuning = v_tuning*50
    HDV_tuing = HDV_tuing*50

    return ratemap, hd_tuning, v_tuning, HDV_tuing, occupancy, hd_occupancy,  v_occupancy, HDV_occupancy,


def draw_spike(train, Traj, filename, folder_path_fig):
    grid_size = int(np.sqrt(len(train)))
    # 创建一个大图
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for i in range(grid_size):
        for j in range(grid_size):
            firtrian = train[i * grid_size + j]
            sptime = np.array(list(np.where(firtrian >= 1)))
            ax[i, j].scatter(Traj[0], Traj[1],
                             color='black', alpha=0.1, s=0.2)  # spike图
            ax[i, j].scatter(Traj[0][sptime], Traj[1][sptime],
                             color='red', alpha=1, s=2)
    #     for i in range(5):
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            ax[i, j].axis('equal')
    plt.subplots_adjust(hspace=0.1, wspace=0.05)
    file_path = os.path.join(folder_path_fig, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
    plt.close()


def drawmany_save(images, filename, folder_path_fig):
    selected_images = images
    grid_size = int(np.sqrt(len(selected_images)))
    # 创建一个大图
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))

    # 遍历并在子图中显示每个图像
    for i in range(grid_size):
        for j in range(grid_size):
            #             ax[i, j].imshow(selected_images[i * grid_size + j])
            # ax[i, j].pcolormesh(selected_images[i * grid_size + j])
            ax[i, j].imshow(
                selected_images[i * grid_size + j], origin='lower')
            ax[i, j].axis('off')

    file_path = os.path.join(folder_path_fig, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
    plt.close()


def drawHD_save(tuning, filename, folder_path_fig, ma=0.4, mi=0):
    n = np.shape(tuning)[-1]
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)

    grid_size = int(np.sqrt(np.shape(tuning)[0]))
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for i in range(grid_size):
        for j in range(grid_size):
            data = tuning[i * grid_size + j]

            # 画图
            ax[i, j].plot(angles, data)
            ax[i, j].set_ylim(mi, ma)
            # ax[i, j].axhline(y=0, color='red', linestyle='--')
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])

    file_path = os.path.join(folder_path_fig, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
    plt.close()


def apply_gaussian_smoothing(images, sigma=1.0):
    """
    对每个24x24图像应用高斯平滑。

    参数:
    - images: 形状为 [32, 32, 24, 24] 的 NumPy 数组，表示 32x32 幅 24x24 像素的图像。
    - sigma: 高斯核的标准差（控制平滑程度），默认值为 1.0。

    返回:
    - smoothed_images: 经过高斯平滑后的图像，形状与输入相同。
    """
    # 确保输入是 NumPy 数组
    # images = np.asarray(images)
    images = np.nan_to_num(images, nan=0)

    # 创建一个与输入形状相同的数组来存储平滑后的图像
    smoothed_images = np.zeros_like(images)

    # 遍历所有图像并应用高斯平滑
    for i in range(images.shape[0]):
        for j in range(images.shape[1]):
            smoothed_images[i, j, :, :] = gaussian_filter(
                images[i, j, :, :], sigma=sigma)

    return smoothed_images


def find_center(F):  # 使用图像处理=找到最近的bump，再拟合求bump中心。注意xy是否弄反##################
    n = np.shape(F)[0]  # F为互相关图
    box = np.shape(F)[3]
    x = np.zeros((n, n))
    y = np.zeros((n, n))
    target_point = np.array([box/2, box/2])-1
    for i in range(n):
        for j in range(n):
            array_2d = F[i, j]
            biggest = np.max(array_2d)
            array_2d = array_2d/biggest  # 预处理###########
            binary_image = (array_2d > 0.5).astype(np.uint8)
            # 连通区域分析
            num_labels, labels, stats, _ = connectedComponentsWithStats(
                binary_image)
            # 提取所有前景像素的坐标和权重
            y_indices, x_indices = np.where(labels > 0)
            labels_flat = labels[y_indices, x_indices] - 1  # 转换为0-based索引
            weights = array_2d[y_indices, x_indices]
            # 计算每个标签的加权总和
            valid_labels = np.unique(labels_flat)
            sum_weights = np.bincount(
                labels_flat, weights=weights, minlength=num_labels-1)[valid_labels]
            mask = sum_weights > 0
            valid_labels = valid_labels[mask]
            sum_weights = sum_weights[mask]
            sum_x = np.bincount(labels_flat, weights=x_indices *
                                weights, minlength=num_labels-1)[valid_labels]
            sum_y = np.bincount(labels_flat, weights=y_indices *
                                weights, minlength=num_labels-1)[valid_labels]
            centroids = np.column_stack(
                (sum_x / sum_weights, sum_y / sum_weights))

            # 计算最近质心
            distances = np.linalg.norm(centroids - target_point, axis=1)
            closest_idx = np.argmin(distances)
            closest_centroid = centroids[closest_idx]  # 得到最近最大的位置#########

            x[i, j] = closest_centroid[0]  # 你可以根据需要修改这个值
            y[i, j] = closest_centroid[1]  # 你可以根据需要修改这个值

    return x, y  # ,


# 现在位置到center的角度center_gc[2,32,32],x[45000],得到【32，32,45000】
def angle2center(center_gc, x, y):
    center_gc_expanded = center_gc[..., np.newaxis]  # 结果形状为 (2, 32, 28, 1)

    # 将 target_x 和 target_y 转换成 (1, 1, 1, 36000) 形状，以匹配中心点的维度
    # 一半的宽度  # 结果形状为 (1, 1, 1, 36000)
    target_x_expanded = x[np.newaxis, np.newaxis, np.newaxis, :]  # *100
    target_y_expanded = y[np.newaxis, np.newaxis,
                          np.newaxis, :]  # *100  # 结果形状为 (1, 1, 1, 36000)

    # 计算 x 方向和 y 方向上的差值
    dx = center_gc_expanded[0, ...] - \
        target_x_expanded  # 结果形状为 (32, 28, 36000)
    dy = center_gc_expanded[1, ...] - \
        target_y_expanded  # 结果形状为 (32, 28, 36000)
    # 计算欧几里得距离
    distances = np.sqrt(dx**2 + dy**2)  # 结果形状为 (32, 28, 36000)
    # 与场中心的距离##################################################
    distances = np.squeeze(distances)

    angles = np.arctan2(dy, dx)  # 结果形状为 (32, 28, 36000)
    # angles_degrees = np.degrees(angles)  # 结果形状为 (32, 28, 36000)
    angles = np.squeeze(angles)  # 当时位置与目标的角度
    return angles, distances


def angle_difference(hd1, hd2):  # 两个方向求角度差，从0到180
    """
    计算两个角度数组之间的角度差，并确保结果在 -π 到 π 之间。

    参数:
    hd1 (numpy.ndarray): 形状为 [1000] 的第一个角度数组，范围在 -π 到 π 之间。
    hd2 (numpy.ndarray): 形状为 [1000] 的第二个角度数组，范围在 -π 到 π 之间。

    返回:
    numpy.ndarray: 形状为 [1000] 的角度差数组，范围在 -π 到 π 之间。
    """
    # 计算原始的角度差
    diff = hd1 - hd2

    # 将角度差归一化到 -π 到 π 之间
    normalized_diff = (diff + np.pi) % (2 * np.pi) - np.pi

    normalized_diff = np.abs(normalized_diff)

    return normalized_diff


def HDtuning2center(rate, hd, in_interest):  # 计算对中心调谐的函数输入形状都为(32, 28, 36000)
    tn = rate.shape[2]  # 时间步长
    cellx, celly = rate.shape[:2]
    bins = int(360 / 15)  # 24个bins

    hdtuning = np.zeros((cellx, celly, bins))
    hdcounts = np.zeros((cellx, celly, bins))

    # hd =hd+ np.pi  # 将hd值偏移π
    # hd_batch = (hd / (2*np.pi)) * bins  # 将hd值转换到0-23的整数范围
    hd_batch = (hd / np.pi) * bins

    valid_time_steps = [i for i in range(
        tn) if np.sum(in_interest[:, :, i]) != 0]

    for i in valid_time_steps:
        hdin_clipped = hd_batch[:, :, i].astype(int)

        # 使用np.clip确保hdin在有效范围内
        # hdin_clipped = np.clip(hdin, 0, bins - 1).astype(int)

        # 更新hdcounts和hdtuning
        hdcounts[np.arange(cellx)[:, None], np.arange(
            celly), hdin_clipped] += in_interest[:, :, i]
        hdtuning[np.arange(cellx)[:, None], np.arange(
            celly), hdin_clipped] += 50 * rate[:, :, i] * in_interest[:, :, i]

    # 避免除以零
    with np.errstate(divide='ignore', invalid='ignore'):
        hdtuning = np.where(hdcounts != 0, hdtuning / hdcounts, 0)
    # hdtuning = hdtuning / (hdcounts + 1e-5)
    # hdtuning = hdtuning / (hdcounts)
    Nx = np.shape(rate)[0]
    Ny = np.shape(rate)[1]
    hdtuning_all = np.sum(hdtuning, axis=(0, 1))/(Nx*Ny)
    hdcout_all = np.sum(hdcounts, axis=(0, 1))/(Nx*Ny)
    return hdtuning_all, hdcout_all


def find_center_old(F):  # 使用图像处理=找到最近的bump，再拟合求bump中心。注意xy是否弄反##################
    n = np.shape(F)[0]  # F为互相关图
    box = np.shape(F)[3]
    x = np.zeros((n, n))
    y = np.zeros((n, n))
    target_point = np.array([box/2, box/2])-1
    for i in range(n):
        for j in range(n):
            array_2d = F[i, j]

            biggest = np.max(array_2d)
            array_2d = array_2d/biggest  # 预处理###########

            binary_image = (array_2d > 0.5).astype(np.uint8)
            # 连通区域分析
            _, labels, stats, centroids = connectedComponentsWithStats(
                binary_image)
            # 计算每个连通区域的中心坐标
            centers = centroids[1:]  # 跳过背景连通区域
            # 找到距离 (24.5, 24.5) 最近的中心点

            distances = np.linalg.norm(centers - target_point, axis=1)
            closest_center_index = np.argmin(distances)
            closest_gaussian_center = tuple(
                map(float, centers[closest_center_index]))  # 得到最近最大的位置#########

            x[i, j] = closest_gaussian_center[0]  # 你可以根据需要修改这个值
            y[i, j] = closest_gaussian_center[1]  # 你可以根据需要修改这个值

    return x, y  # ,y


def getallHD(hd):
    n = np.shape(hd)[0]
    HDsc = np.zeros(n)
    stat = []
    for i in range(n):
        #         HDsc[i]=opexebo.analysis.tuning_curve_stats(hd[i])['hd_score']

        HDsc[i] = opexebo.analysis.tuning_curve_stats(hd[i])['hd_mvl']
        a = opexebo.analysis.tuning_curve_stats(hd[i])
        stat.append(a)
    return HDsc, stat


def getallV_slop(v, maxv=0.4):
    n = np.shape(v)[0]
    nx = np.shape(v)[1]
    x_data = np.linspace(0, maxv-maxv/nx, nx)
    v_slop = np.zeros(n)
    cov = np.zeros((n, 3))
    for i in range(n):
        y_data = v[i]
        params, cov_matrix = np.polyfit(
            x_data, y_data, deg=1, cov=True)  # 拟合直线
        v_slop[i], intercept = params  # 提取斜率和截距
        # 存储截距、斜率误差和截距误差
        cov[i] = [intercept, np.sqrt(
            cov_matrix[0, 0]), np.sqrt(cov_matrix[1, 1])]

    return v_slop, cov  # 拟合速度v
