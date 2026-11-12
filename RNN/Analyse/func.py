from joblib import Parallel, delayed
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d
from scipy import ndimage
import copy
from itertools import accumulate
from matplotlib.patches import Polygon, Path
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import curve_fit
from cv2 import connectedComponentsWithStats
from scipy.stats import t
from scipy.ndimage import shift
from scipy import stats
# 载入astropy库
import opexebo
# import opexebo.defaults as default
# import opexebo.errors as err
import opexebo.analysis.grid_score as grid_score

from scipy.stats import multivariate_normal
from scipy.spatial.distance import cdist  # 处理网格细胞的库
from scipy.stats import pearsonr
from skimage import transform
from scipy.optimize import curve_fit

# 基础函数
# v = np.stack([traj['ego_v']/0.04,
#               np.cos(traj['target_hd'])/2,
#               np.sin(traj['target_hd'])/2], axis=-1)  # 速度从0到1，sinhd从-0.5到0.5
# 读rnn得到的数据
# 输入速度范围0-2m/s,[时间步长为0.02s,输入最大速度0.04，归一化成0-1]
# 方向输入从-0.5到0.5


def read_rnn(folder_path):
    all_file = {
        'rate_map': 'rate_maps.npy',
        'rate_count': 'rate_counts.npy',
        'hd_tuning': 'hdtuning.npy',
        'hd_count': 'hdcount.npy',
        'v_tuning': 'vtuning.npy',
        'v_count': 'vcount.npy',
        'HDV_tuning': 'HDV.npy',
        'HDV_count': 'HDVcount.npy',
        'W_ih': 'ih_v3.npy',
        'W_hh': 'hh_v3.npy',
        'W_deco': 'deco_v3.npy',
        'firing_rate': 'firing_rate.npy',
        'v_inputs': 'v_inputs.npy',
    }
    # 用于存储加载的数据
    loaded_data = {}
    for key, filename in all_file.items():
        file_path = os.path.join(folder_path, filename)  # 构建完整文件路径
        if os.path.exists(file_path):  # 检查文件是否存在
            loaded_data[key] = np.load(file_path)  # 加载文件
        else:
            print(f"警告：文件 {filename} 在路径 {folder_path} 中不存在，跳过加载。")
    return loaded_data
# 将所有变量用类储存


class RNNData:
    def __init__(self, data_dict):
        self.rate_map = data_dict.get('rate_map', None)
        self.rate_count = data_dict.get('rate_count', None)
        self.hd_tuning = data_dict.get('hd_tuning', None)
        self.hd_count = data_dict.get('hd_count', None)
        self.v_tuning = data_dict.get('v_tuning', None)
        self.v_count = data_dict.get('v_count', None)
        self.HDV_tuning = data_dict.get('HDV_tuning', None)
        self.HDV_count = data_dict.get('HDV_count', None)
        self.W_ih = data_dict.get('W_ih', None)
        self.W_hh = data_dict.get('W_hh', None)
        self.W_deco = data_dict.get('W_deco', None)
        self.firing_rate = data_dict.get('firing_rate', None)
        self.v_inputs = data_dict.get('v_inputs', None)


def find_indices(A, B):
    """
    找到列表 B 中的元素在列表 A 中的索引。

    :param A: 原始列表
    :param B: 子列表
    :return: 列表 B 中元素在列表 A 中的索引
    """
    # 创建一个字典，键为 A 中的元素，值为它们的索引
    index_map = {value: idx for idx, value in enumerate(A)}

    # 查找 B 中每个元素在 A 中的索引
    indices = [index_map[element] for element in B if element in index_map]

    return indices


def normalize_rows_minmax(matrix):
    """
    对二维矩阵的每一行进行最小-最大归一化。

    :param matrix: 输入的二维矩阵
    :return: 归一化后的矩阵
    """
    # 计算每行的最小值和最大值
    min_vals = np.min(matrix, axis=1)
    max_vals = np.max(matrix, axis=1)

    # 防止除以零的情况
    ranges = max_vals - min_vals
    # ranges[ranges == 0] = 1  # 如果某行的最大值和最小值相同，则设为1避免除以零

    # 对每一行进行归一化
    normalized_matrix = (
        matrix - min_vals[:, np.newaxis]) / ranges[:, np.newaxis]

    return normalized_matrix


def abssort(lis, a):
    index = [i for i, v in enumerate(lis) if v > a]
    index.sort(key=lambda x: lis[x], reverse=True)
    return index


def find_common(list1, list2):
    set1 = set(list1)
    set2 = set(list2)
    return np.array(list(set1 & set2))


def find_different(list1, list2):
    set1 = set(list1)
    set2 = set(list2)
    return np.array(list(set1 ^ set2))


def cut_common(list1, list2):
    return find_common(find_different(list1, list2), list1)


def sort_angle(ih, hd):
    angles = np.arctan2(ih[hd, 2], ih[hd, 1])

    # 将负的角度值加上 2π
    angles = np.where(angles < 0, angles + 2 * np.pi, angles)

    # 获取排序后的索引
    sorted_indices = np.argsort(angles)

    # 根据索引对数组进行排序
    hdget_arr = np.array(hd)[sorted_indices]
    return hdget_arr


def merge_arrays(arr1, arr2):
    set1 = set(arr1)
    set2 = set(arr2)
    result_set = set1.union(set2)
    result_list = np.array(list(result_set))
    return result_list


def fnum(list1, list2):
    set1 = set(list1)
    set2 = set(list2)
    return np.shape(list1), np.shape(list(set1 & set2)), np.shape(list2)


def isEorI(arr, n=2048*0.8):
    nE = np.sum(arr <= n)
    nI = np.sum(arr > n)
    print('E:', nE, 'I:', nI)
    E = arr[arr <= n]
    I = arr[arr > n]
    return E, I

# 计算全部的网格得分###


def getallGC(F):
    # 输入自相关图
    n = np.shape(F)[0]
    GC = np.zeros(n)
    stat = []
    for i in range(n):
        if np.sum(F[i]) > 0:
            GC[i], a = grid_score(opexebo.general.normxcorr2_general(F[i]))
            stat.append(a)
        else:
            GC[i] = 0
            stat.append(0)
    return GC, stat

# 计算头朝向得分，用的是 mean vector length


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


def getallHDdir(hd):
    n = np.shape(hd)[0]
    HDsc = np.zeros(n)
    stat = []
    for i in range(n):
        #         HDsc[i]=opexebo.analysis.tuning_curve_stats(hd[i])['hd_score']
        HDsc[i] = opexebo.analysis.tuning_curve_stats(hd[i])[
            'hd_mean_direction']

        HDsc[i] = np.mod(HDsc[i], 360)-180
        # 需要保证0-24代表-180到180度
        # HDsc[i] = np.where(HDsc[i] > 180, HDsc[i]-360, HDsc[i])
        a = opexebo.analysis.tuning_curve_stats(hd[i])
        stat.append(a)
    return HDsc, stat


# def increasing_curve(x, a, b):
#     return a * x + b


def getallV_slop(v):
    n = np.shape(v)[0]
    nx = np.shape(v)[1]
    x_data = np.linspace(0, 2-2/nx, nx)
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


def Dis(x, y, i, j, n):  # 直接距离
    dx = x-i
    dy = y-j
    Ds = np.sqrt(dx**2+dy**2)
    return Ds


# 求网格间距、相位


def getspacing0(GC, stat):
    n = np.shape(GC)[0]  # 获取 GC 的长度
    spacing = np.zeros(n)  # 用于存储符合条件的网格间距
    valid_indices = []  # 用于存储符合条件的网格细胞索引

    for i in range(n):
        a = stat[GC[i]]['grid_spacing']  # 获取当前网格细胞的网格间距
        if (a > 0) & (a < 50):  # 筛选条件：间距必须大于 0 且小于 50
            spacing[i] = a  # 将符合条件的间距添加到列表中
            valid_indices.append(i)  # 记录符合条件的索引

    spacing = np.array(spacing)
    spmean = np.mean(spacing)

    # 返回平均网格间距、符合条件的网格间距以及符合条件的网格细胞索引
    return spacing, valid_indices
# 主轴方向计算orita


def getori(GC, stat):
    n = np.shape(GC)[0]
    spacing = np.zeros(n)
    valid_indices = []
    for i in range(n):
        a = stat[GC[i]]['grid_orientation']
#         if (a >-30)&(a<-0):
        if not np.isnan(a):  # 检查 a 是否为 NaN
            spacing[i] = a
            valid_indices.append(i)
    spacing = np.array(spacing)
    spmean = np.mean(spacing)
    return spacing, valid_indices

# 根据标准网格间距，朝向得到标准的网格细胞放电图。


def place7(x, y, spcing, orita):  # 一个位置扩展到6个位置.将中心扩展到6个位置，如果目标离扩展的位置更近，则fix相位
    theta = np.array([30, 90, 150, 210, 270, 330])-orita
    # theta = np.array([0, 60, 120, 180, 240, 300])-orita
    out = np.zeros((7, 2))
    out[:6, 0] = x+np.cos(theta/180*np.pi)*spcing
    out[:6, 1] = y+np.sin(theta/180*np.pi)*spcing
    out[6, 0] = x
    out[6, 1] = y
    return out


def fix_phase(xs, ys, spcing, orita):  # 判断相位点是否在内
    n = len(xs)
    xs = np.array(xs)
    ys = np.array(ys)
    for i in range(n):
        fix6 = place7(xs[i], ys[i], spcing, orita)
        dis6 = list(fix6[:, 0]**2+fix6[:, 1]**2)
        min_index = dis6.index(np.min(dis6))
        xs[i] = fix6[min_index, 0]
        ys[i] = fix6[min_index, 1]
    return xs, ys


def fix_phase00(xs, ys, spcing, orita):  # 生成goodbump,调整xy
    fix6 = place7(xs, ys, spcing, orita)
    dis6 = list(fix6[:, 0]**2+fix6[:, 1]**2)
    min_index = dis6.index(np.min(dis6))
    xs = fix6[min_index, 0]
    ys = fix6[min_index, 1]
    return xs, ys


def onebump(x, y, sigma, n):
    # 生成网格坐标
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')

    # 计算距离
    r = np.sqrt((i - x) ** 2 + (j - y) ** 2)

    # 计算高斯分布，并限制范围
    rate = np.exp(-r ** 2 / (2 * sigma ** 2)) * (r < 6 * sigma)

    return rate

# goodGCbump的xy与求出的相位反了，x增加，imshow的图向下跑.
# y增加，imshow图网右跑


def goodGCbump(x, y, spacing, oritation, n=50, sigma=4):
    x, y = fix_phase00(x, y, spacing, oritation)
    # x, y = fix_phase(x, y, spacing, oritation)
    # 将角度转换为弧度
    ori = np.pi * oritation / 180
    ori2 = np.pi * (oritation - 60) / 180
    ori3 = np.pi * (oritation + 60) / 180

    # 计算方向向量
    x1 = np.cos(ori) * spacing
    y1 = np.sin(ori) * spacing
    x60 = np.cos(ori2) * spacing
    y60 = np.sin(ori2) * spacing
    x120 = np.cos(ori3) * spacing
    y120 = np.sin(ori3) * spacing

    # 定义中心点
    oneceng = 9  # 每层的中心点数量
    center = np.zeros((oneceng * 8, 2))

    # 第一层中心点
    center[0] = [x - 2 * x1, y - 2 * y1]
    for i in range(1, oneceng):
        center[i] = [x + x1 * (i - 1), y + y1 * (i - 1)]

    # 其他层中心点
    layers = [
        (x60, y60),  # 第二层
        (x60 - x120, y60 - y120),  # 第三层
        (-x60 + x120 + x120 - x60, -y60 + y120 + y120 - y60),  # 第四层
        (-x60, -y60),  # 第五层
        (-x60 - x60, -y60 - y60),  # 第六层
        (-x60 - x60 + x120, -y60 - y60 + y120),  # 第七层
        (-x60 - x60 + x120 - x60 + x120, -y60 - y60 + y120 - y60 + y120)  # 第八层
    ]

    for idx, (dx, dy) in enumerate(layers):
        start = (idx + 1) * oneceng
        end = start + oneceng
        center[start:end, 0] = center[:oneceng, 0] + dx
        center[start:end, 1] = center[:oneceng, 1] + dy

    # 叠加所有高斯分布
    rate = np.zeros((n, n))
    for cx, cy in center:
        rate += onebump(cx, cy, sigma, n)

    return rate


def AutoCorrelation(F):  # [1000*20*20]
    autocorrelations = []
# 计算每张图像的自相关
    for image in F:
        autocorrelation = correlate2d(
            image, image, mode='full', boundary='fill')  # 2*n-1
        autocorrelations.append(autocorrelation)
    return np.array(autocorrelations)


def crossCorrelation(F, one):  # [1000*20*20]
    autocorrelations = []
# 计算每张图像的自相关
    for image in F:
        autocorrelation = correlate2d(
            image, one, mode='same', boundary='fill')  # 2*n-1
        autocorrelations.append(autocorrelation)
    return np.array(autocorrelations)

    # 求精确的相位


def detial_phase(F):
    n = F.shape[0]
    box = F.shape[1]
    horizontal_offsets = np.zeros(n, dtype=np.float32)
    vertical_offsets = np.zeros(n, dtype=np.float32)
    target_point = np.array([(box) / 2.0, (box) / 2.0]) - 1  # 修正中心点计算

    for i in range(n):
        array_2d = F[i]
        max_val = np.max(array_2d)
        if max_val <= 0:
            continue  # 跳过全零数组

        array_2d = array_2d / max_val  # 归一化
        binary_image = (array_2d > 0.5).astype(np.uint8)

        # 连通区域分析
        num_labels, labels, stats, _ = connectedComponentsWithStats(
            binary_image, connectivity=8)
        if num_labels <= 1:
            continue  # 无连通区域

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

        if len(valid_labels) == 0:
            continue

        sum_x = np.bincount(labels_flat, weights=x_indices *
                            weights, minlength=num_labels-1)[valid_labels]
        sum_y = np.bincount(labels_flat, weights=y_indices *
                            weights, minlength=num_labels-1)[valid_labels]
        centroids = np.column_stack((sum_x / sum_weights, sum_y / sum_weights))

        # 计算最近质心
        distances = np.linalg.norm(centroids - target_point, axis=1)
        closest_idx = np.argmin(distances)
        closest_centroid = centroids[closest_idx]

        # 记录偏移量
        offset = closest_centroid - target_point
        horizontal_offsets[i] = offset[0]
        vertical_offsets[i] = offset[1]
    # return horizontal_offsets, vertical_offsets
    # [xy反了],最后求出来的时候与ratemap对比xy是反的
    return vertical_offsets, horizontal_offsets

# 求所有网格的精确的相位。多次迭代


def gc_realphase(rate_map, spcing, orita, stop_dis=0.1, try_time0=5):
    ncell = len(rate_map)
    real_phase = np.zeros((2, ncell))
    self_phase = np.zeros((2, ncell))

    # 假设goodGCbump, crossCorrelation, 和detial_phase函数已定义
    # 预计算phase00
    rategood00 = goodGCbump(0, 0, spcing, -30 - orita, 50)
    cC = crossCorrelation(rate_map, rategood00)
    x_values, y_values = detial_phase(cC)
    phase00 = np.vstack((x_values, y_values))

    # 并行处理每个细胞
    def process_cell(i):
        try_time = try_time0
        real_phase_i = phase00[:, i].copy()
        self_phase_i = np.zeros(2)

        for _ in range(try_time + 1):
            # print(i)
            rategood_tmp = goodGCbump(
                real_phase_i[0], real_phase_i[1], spcing, -30 - orita, 50)
            cC_tmp = crossCorrelation(np.expand_dims(
                rate_map[i], axis=0), rategood_tmp)
            # cC_tmp = crossCorrelation(rate_map, rategood_tmp)
            x_tmp, y_tmp = detial_phase(cC_tmp)

            # self_phase_i = np.array([x_tmp[i], y_tmp[i]])
            self_phase_i = np.array([x_tmp[0], y_tmp[0]])
            real_phase_i += self_phase_i

            if np.linalg.norm(self_phase_i) <= stop_dis:
                break

        return real_phase_i, self_phase_i

    # 使用多进程并行处理
    results = Parallel(n_jobs=8)(delayed(process_cell)(i)
                                 for i in range(ncell))

    # 整理结果
    for i, (rp, sp) in enumerate(results):
        real_phase[:, i] = rp
        self_phase[:, i] = sp

    return real_phase, self_phase


def dis_phase(x0, y0, x1, y1, spcing, orita):
    dis6 = place7(x1, y1, spcing, orita)
    dis6[:, 0] -= x0
    dis6[:, 1] -= y0
    # 找到最小距离的索引
    distances = np.sqrt(dis6[:, 0]**2 + dis6[:, 1]**2)
    min_index = np.argmin(distances)

    # 获取最小距离
    min_distance = distances[min_index]

    # 获取对应点的坐标差
    dx = dis6[min_index, 0]
    dy = dis6[min_index, 1]
    # distance = np.min(np.sqrt(dis6[:, 0]**2+dis6[:, 1]**2))
    return min_distance, dx, dy


def compute_weights_and_distances(GC_good_phase, real_phase, spcing_mean, ori_mean, W_hh):
    n = GC_good_phase  # 感兴趣的单元索引
    W_dis2 = []

    for i in range(len(n)):
        dis_phasetall = []
        dx_all = []
        dy_all = []
        w_gc2gct = W_hh[n, n[i]]  # 获取当前单元的权重向量

        for j in range(len(n)):
            if j == i:  # 不计算自己到自己的距离，不append
                continue
            dis_phaset, dx, dy = dis_phase(
                real_phase[0, i], real_phase[1, i],
                real_phase[0, j], real_phase[1, j],
                spcing_mean, ori_mean)
            dis_phasetall.append(dis_phaset)
            dx_all.append(dx)
            dy_all.append(dy)

        # 排除对自己的连接W
        mask = np.ones(len(w_gc2gct), dtype=bool)
        mask[i] = False
        w_gc2gct = w_gc2gct[mask]
        w_gc2gc_one = (w_gc2gct-np.min(w_gc2gct)) / \
            (np.max(w_gc2gct)-np.min(w_gc2gct))
        # 组合相位距离和对应的权重
        w_dist = np.stack(
            (dis_phasetall, w_gc2gct, w_gc2gc_one, dx_all, dy_all), axis=1)
        # w_dist = np.stack(
        #     (dis_phasetall, w_gc2gct, w_gc2gc_one), axis=1)
        W_dis2.append(w_dist)

    W_dis2 = np.array(W_dis2)
    return W_dis2


def linear_regression_and_t_test(x_data, y_data):
    # Step 1: 使用 np.polyfit 拟合线性模型
    slope, intercept = np.polyfit(x_data, y_data, deg=1)

    # Step 2: 计算拟合值和残差
    y_fit = slope * x_data + intercept
    residuals = y_data - y_fit

    # Step 3: 计算残差的标准偏差
    residual_std_error = np.sqrt(np.sum(residuals**2) / (len(y_data) - 2))

    # Step 4: 计算斜率的标准误差
    x_mean = np.mean(x_data)
    ssx = np.sum((x_data - x_mean) ** 2)
    slope_stderr = residual_std_error / np.sqrt(ssx)

    # Step 5: 计算t统计量
    t_statistic = slope / slope_stderr

    # # Step 6: 计算p值（使用生存函数）
    # df = len(y_data) - 2  # 自由度
    # p_value = 2 * stats.t.sf(np.abs(t_statistic), df)  # 双尾检验

    # Step 6: 计算p值（使用对数形式）
    df = len(y_data) - 2  # 自由度
    log_p_value = np.log(2) + stats.t.logsf(np.abs(t_statistic), df)  # 双尾检验
    p_value = np.exp(log_p_value)

    return slope, intercept, t_statistic, p_value, log_p_value

# 其实好相位网格细胞直接的相位差，以每个网格细胞为中心


def all_dis_phase(rate_map, real_phase, spcing, orita):
    ncell = real_phase.shape[1]
    d_phase = np.zeros((ncell, ncell, 2))  # 第一个维度为起点

    def process_cell(i):
        rategood_tmp = goodGCbump(
            real_phase[0, i], real_phase[1, i], spcing, -30 - orita, 50)
        cC_tmp = crossCorrelation(rate_map, rategood_tmp)
        x_tmp, y_tmp = detial_phase(cC_tmp)
        return i, np.column_stack((x_tmp, y_tmp))
    results = Parallel(n_jobs=8)(delayed(process_cell)(i)
                                 for i in range(ncell))
    for i, cell_result in results:
        d_phase[i] = cell_result

    return d_phase


def parabola2(X, A,  x0, y0, C):
    x, y = X
    return A * ((x - x0)**2+(y - y0)**2) + C


def parabola_theta(X, A,  r0, theta0, C):
    # x, y = X
    r, theta = X
    distance_squared = r**2 + r0**2 - 2 * r * r0 * np.cos(theta - theta0)

    # 直接基于距离计算结果
    return A * distance_squared + C
    # return A * ((x - r * np.cos(theta))**2+(y - r * np.sin(theta))**2) + C


def fit_parabola(r, theta, w, initial_guess):  # 拟合xy,与权重data[:,2]
    try:
        bounds = ([-2, 0, -np.inf, 0], [0, 2, np.inf, 2])
        # bounds = ([-np.inf, 0, -np.pi, -np.inf], [0, np.inf, np.pi, np.inf])
        popt, pcov = curve_fit(
            parabola_theta, (r, theta), w, p0=initial_guess, bounds=bounds, maxfev=10000)
        return popt, pcov
    except Exception as e:
        print(f"拟合失败: {e}")  # 打印错误信息便于调试
        return np.full_like(initial_guess, np.nan), np.full((4, 4), np.nan)


def find_shift(phase, w, spcing_mean):  # 以某种细胞为中心，[293,3]
    x_coords0 = phase[:, 0]
    y_coords0 = phase[:, 1]
    distance = np.sqrt(x_coords0**2+y_coords0**2)
    indices = np.where(distance < 1*spcing_mean/2)[0]  # 排除相位太大的
    phase = phase[indices]
    w = w[indices]
    w = (w-np.min(w)) / \
        (np.max(w)-np.min(w))  # 权重从0到1
    # phase_w[:, 2] = phase_w[:, 2]*spcing_mean/2  # 归一化,后放大

    x = phase[:, 0]/(spcing_mean/2)  # 相位从0到1
    y = phase[:, 1]/(spcing_mean/2)
    r = np.sqrt(x**2 + y**2)

    theta = np.arctan2(y, x)
    # popt, popv = fit_parabola(phase_w, initial_guess=(-2, 2, 0, 0.6))
    popt, popv = fit_parabola(
        r, theta, w, initial_guess=(-0.2, 0.3, 0, 0.6))
    return popt, popv


def get_allshift(d_phase, hh, spcing_mean):

    ncell = np.shape(d_phase)[0]
    all_shift = np.zeros((ncell, 2))

    allpopt = []
    allpopv = []
    for i in range(ncell):
        # popt, popv = find_shift(
        #     phase_w[i],  spcing_mean)
        weight = hh[i]
        phase = d_phase[i]

        popt, popv = find_shift(
            phase, weight,  spcing_mean)
        allpopt.append(popt)
        allpopv.append(popv)
        all_shift[i, 0] = popt[1] * (spcing_mean/2)
        all_shift[i, 1] = popt[2]
        # print(i, popt, all_shift[i, :])

    return all_shift, allpopt, allpopv


def is_r0_greater_than_zero(allpopt, allpopv, W_dis, alpha=0.01):
    """
    判断拟合参数 r0 是否显著大于 0。

    参数:
        allpopt: 包含所有拟合参数的列表，每个元素是一个包含 (A, r0, theta0, C) 的元组。
        allpopv: 包含所有拟合参数协方差矩阵的列表。
        alpha: 显著性水平，默认为 0.05。

    返回:
        一个布尔数组，指示每个拟合的 r0 是否显著大于 0。
    """
    significant = []
    n_data_points = np.shape(W_dis)[0]-1
    # n_params = len(popt)
    for i, (popt, popv) in enumerate(zip(allpopt, allpopv)):
        r0 = popt[1]
        se_r0 = np.sqrt(popv[1, 1])  # 提取 r0 的标准误差

        # 计算 t 统计量
        t_stat = r0 / se_r0

        # 自由度为数据点数减去参数个数
        # n_data_points = len(phase_w)  # 假设 phase_w 是原始数据集
        n_params = len(popt)
        df = n_data_points - n_params

        # 计算 p 值
        p_value = 1 - t.cdf(t_stat, df)

        # 判断是否显著大于 0
        significant.append(p_value < alpha)

        # print(
        #     f"Index {i}: r0={r0}, SE(r0)={se_r0}, t-stat={t_stat}, p-value={p_value}")

    return significant


def generate_parabola_points(popt, num_points=100, radius_range=(0, 10)):
    """
    生成拟合抛物线上的点。

    参数:
        popt: 拟合参数 (A, r0, theta0, C)
        num_points: 要生成的点的数量。
        radius_range: 半径范围 (min_radius, max_radius)

    返回:
        x 和 y 坐标数组。
    """
    A, r0, theta0, C = popt
    min_r, max_r = radius_range
    r_values = np.linspace(min_r, max_r, num_points)
    theta_values = np.linspace(-np.pi, np.pi, num_points)

    # 创建网格
    R, Theta = np.meshgrid(r_values, theta_values)

    # 计算抛物线值
    Z = parabola_theta((R, Theta), A, r0, theta0, C)

    # 将极坐标转换为直角坐标
    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)

    return X, Y, Z


def RNN_inputcells(nbins=24):
    v1HDtuning = np.zeros(nbins)
    for i in range(nbins):
        #     v1HDtuning[i]=np.cos((i-12)/12*np.pi)/2
        v1HDtuning[i] = np.cos((i-nbins)/(nbins/2) *
                               np.pi-np.pi)/2  # 0-24分别代表-3.14到3.14
    v2HDtuning = np.zeros(nbins)
    for i in range(nbins):
        v2HDtuning[i] = np.sin((i-nbins)/(nbins/2)*np.pi-np.pi)/2
    v0tuning = np.zeros(nbins)
    for i in range(nbins):
        v0tuning[i] = (i)/nbins  # (i+1)/nbins  # 0-0.04t
        # v0tuning[i] = (i)/nbins/2+0.5  # 0-0.04t
    # v3 = np.concatenate([v0tuning, v1HDtuning, v2HDtuning]).reshape(3, nbins)
    # 来自3个输入的HDV
    v1_24 = np.tile(v1HDtuning, nbins).reshape(nbins, nbins).T
    v2_24 = np.tile(v2HDtuning, nbins).reshape(nbins, nbins).T
    v0_24 = np.repeat(v0tuning.reshape(-1, 1), nbins, axis=1).T
    return np.array([v0_24, v1_24, v2_24])


def cellget_input(cells, ih, inputcells):
    # 初始化输出数组
    ih = ih[cells]
    bins = np.shape(inputcells)[1]
    HDV_get = np.zeros((len(cells), bins, bins))
    for i in range(len(cells)):
        weights = ih[i]
        # 计算加权和
        weighted_sum = np.sum(
            inputcells * weights[:, np.newaxis, np.newaxis], axis=0)
        HDV_get[i] = weighted_sum

    return HDV_get


def get_rnnHDV(cells, hh, outcells, cellHDV):
    # 初始化输出数组
    hh = hh[cells, :][:, outcells]
    cellHDV = cellHDV[outcells]
    bins = np.shape(cellHDV)[1]
    HDV_get = np.zeros((len(cells), bins, bins))
    for i in range(len(cells)):
        weights = hh[i]
        # 计算加权和
        weighted_sum = np.sum(
            cellHDV * weights[:, np.newaxis, np.newaxis], axis=0)
        HDV_get[i] = weighted_sum

    return HDV_get


def HDV_shift(HDV, angles):
    bins = HDV.shape[1]
    HDV_shifted = np.zeros_like(HDV)
    for i in range(HDV.shape[0]):
        # 对每个图案进行旋转
        HDV_shifted[i] = shift(
            HDV[i], [-angles[i]/np.pi*bins/2, 0], mode='wrap', order=3)
    return HDV_shifted


def normalize_image(image):
    """
    对单个图像进行归一化处理，将其像素值缩放到 [0, 1] 范围。

    参数:
        image: 形状为 (24, 24) 的 NumPy 数组，表示单个图像。

    返回:
        normalized_image: 归一化后的图像。
    """
    min_val = np.min(image)
    max_val = np.max(image)
    if max_val > min_val:
        normalized_image = (image - min_val) / (max_val - min_val)
    else:
        normalized_image = np.zeros_like(image)
    return normalized_image


def stack_and_normalize(HDV, nor=True):
    """
    对每个图像进行归一化处理，然后将所有图像叠加起来。

    参数:
        HDV: 形状为 (200, 24, 24) 的 NumPy 数组，表示 200 个 24x24 的图。

    返回:
        stacked_image: 形状为 (24, 24) 的 NumPy 数组，表示叠加后的图像。
    """
    # 创建一个与单个图像形状相同的数组来存储叠加结果
    bins = HDV.shape[1]
    stacked_image = np.zeros((bins, bins))
    ncell = HDV.shape[0]
    for i in range(ncell):
        # 获取当前图像
        current_image = HDV[i]

        # 对当前图像进行归一化处理
        if nor == True:
            normalized_image = normalize_image(current_image)
        else:
            normalized_image = current_image

        # 将归一化后的图像叠加到结果中
        stacked_image += normalized_image
    stacked_image = stacked_image/ncell
    # stacked_image = normalize_image(stacked_image)
    return stacked_image


def lines_0_180(image):
    bins = image.shape[0]
    return np.array([np.mean(image[int(bins/2-2):int(bins/2+2), :], axis=0),
                     np.mean(image[0:2, :], axis=0)/2+np.mean(image[-2:, :], axis=0)/2])


def dis_slop(get0, get180):
    x = np.arange(len(get0))
    coefficients = np.polyfit(x, get0, deg=1)
    coefficients2 = np.polyfit(x, get180, deg=1)
    return coefficients[0]-coefficients2[0]


def stat_get_hddir(stat, cells):
    ncell = len(cells)
    dir = np.zeros(ncell)
    for i in range(ncell):
        dir[i] = stat[cells[i]]
    return dir


# def gauss2(x, A, sigma, C):
#     return A * np.exp(-(x)**2 / (2 * sigma**2))+C


def gauss(x, A, x0, sigma, C):
    return A * np.exp(-(x-x0)**2 / (2 * sigma**2))+C
# 分析bandcell,傅里叶频谱分析


def spatial_shuffle0(map_2d):
    """对二维空间数据进行随机循环位移"""
    shift_y = np.random.randint(0, map_2d.shape[0])
    shift_x = np.random.randint(0, map_2d.shape[1])
    return np.roll(map_2d, shift=(shift_y, shift_x), axis=(0, 1))


def spatial_shuffle(map_2d):
    """随机重排图像中的所有像素"""
    flat_map = map_2d.flatten()
    np.random.shuffle(flat_map)
    shuffled_map = flat_map.reshape(map_2d.shape)
    return shuffled_map


def preprocess_map(map_2d, mean_fr):
    """预处理：减去均值"""
    mean_subtracted = map_2d - mean_fr
    return mean_subtracted


def calculate_max_power(preprocessed_map, Mx, Ny, mean_fr):
    """计算预处理后的地图的最大傅里叶功率（排除直流分量）"""
    fft = np.fft.fft2(preprocessed_map)
    F = fft / (np.sqrt(Mx * Ny) * mean_fr)  # 根据论文公式归一化
    # power = np.abs(F)**2
    power = np.abs(F)
    power[0, 0] = 0  # 排除直流分量
    return np.max(power)

# 计算2维傅里叶最大功率


def get_allmaxfft_power(original_maps):
    """
    参数:
        original_maps (np.ndarray): 形状为(N, H, W)的矩阵,N=200, H=W=50
        n_shuffles (int): 每个地图的空间混洗次数

    返回:
        significant_indices (list): 具有显著周期性的细胞索引列表
    """
    # significant_indices = []
    original_powers = []
    for cell_idx in range(original_maps.shape[0]):
        # 获取当前细胞的地图
        original_map = original_maps[cell_idx]
        Mx = original_map.shape[1]  # 原始宽度
        Ny = original_map.shape[0]  # 原始高度
        mean_fr = np.mean(original_map)  # 注意：这里假设mean_fr为地图均值，实际情况可能需要调整
        # 预处理原始地图
        preprocessed = preprocess_map(original_map, mean_fr)
        # 计算原始地图的最大功率
        original_power = calculate_max_power(preprocessed, Mx, Ny, mean_fr)
        original_powers.append(original_power)

    return original_powers  # ,significant_indices


def fft_p_threshold(original_maps, n_shuffles=100):
    threshold95 = []
    for cell_idx in range(original_maps.shape[0]):
        # 获取当前细胞的地图
        original_map = original_maps[cell_idx]
        Mx = original_map.shape[1]  # 原始宽度
        Ny = original_map.shape[0]  # 原始高度
        mean_fr = np.mean(original_map)  # 注意：这里假设mean_fr为地图均值，实际情况可能需要调整

        # 生成混洗数据并计算最大功率
        shuffled_powers = []
        for _ in range(n_shuffles):
            # 生成空间混洗地图
            shuffled_map = spatial_shuffle(original_map)
            # 预处理并计算功率
            preprocessed_shuffled = preprocess_map(shuffled_map, mean_fr)
            shuffled_power = calculate_max_power(
                preprocessed_shuffled, Mx, Ny, mean_fr)
            shuffled_powers.append(shuffled_power)
        # 计算95%分位数阈值
        threshold = np.percentile(shuffled_powers, 95)
        threshold95.append(threshold)
    return threshold95


def calculate_spatial_information(firing_rate_matrix, p_matrix):
    """
    计算每个细胞的空间信息量（Spatial Information）

    参数:
    - firing_rate_matrix: np.ndarray, 形状为 (num_cells, grid_size, grid_size)，表示每个细胞在不同空间单元的放电率
    - p_matrix: np.ndarray, 形状为 (grid_size, grid_size)，表示动物在各个空间单元中的停留时间占比

    返回:
    - spatial_information: np.ndarray, 形状为 (num_cells,)，表示每个细胞的空间信息量
    """
    # 确保p_matrix是归一化的
    p_matrix /= p_matrix.sum()

    # 计算每个细胞的平均放电率 λ_avg
    lambda_avg = np.mean(firing_rate_matrix, axis=(1, 2))  # 形状为 (num_cells,)

    # 初始化空间信息量
    num_cells = firing_rate_matrix.shape[0]
    spatial_information = np.zeros(num_cells)

    # 逐细胞计算空间信息量
    for cell_index in range(num_cells):
        lambda_i = firing_rate_matrix[cell_index]  # 当前细胞的放电率矩阵
        non_zero_mask = lambda_i > 0  # 避免log(0)

        if np.any(non_zero_mask):
            # 计算 log2(lambda_i / lambda_avg) 仅对非零值
            log_ratio = np.zeros_like(lambda_i)
            log_ratio[non_zero_mask] = np.log2(
                lambda_i[non_zero_mask] / lambda_avg[cell_index])

            # 计算当前细胞的空间信息量
            spatial_information[cell_index] = np.sum(
                lambda_i * log_ratio * p_matrix)

    return spatial_information


def calculate_sparsity(A, rate_count, epsilon=1e-12):
    """
    计算神经元的空间稀疏系数

    参数:
    A (np.ndarray): 形状为[200,50,50]的矩阵，表示200个神经元在50x50区域内的放电频率
    rate_count (np.ndarray): 形状为[50,50]的矩阵，表示每个区域的访问次数
    epsilon (float): 防止除零错误的极小值，默认为1e-12

    返回:
    np.ndarray: 形状为[200]的数组，包含每个神经元的稀疏系数
    """
    # 计算总占据时间
    total_occupancy = rate_count.sum()

    # 计算占据概率矩阵
    p = rate_count / total_occupancy

    # 向量化计算稀疏系数
    sum_p_lambda = np.sum(p * A, axis=(1, 2))          # 分子中的求和项
    sum_p_lambda_sq = np.sum(p * (A**2), axis=(1, 2))  # 分母中的求和项

    # 计算稀疏系数
    sparsity = 1 - (sum_p_lambda ** 2) / (sum_p_lambda_sq + epsilon)

    return sparsity

# def gc_phase(rate_map,  spcing, orita):
#     ncell = len(rate_map)
#     real_phase = np.zeros((2, ncell))  # 标准相位，以自己为中心，相位为0
#     self_phase = np.zeros((2, ncell))  # 以自己为中心的相位
#     stop_dis = 0.2

#     rategood00 = goodGCbump(0, 0, spcing, -30-orita,  50)
#     cC = crossCorrelation(rate_map, rategood00)  # 标准细胞与其他细胞的相关图
#     x_values, y_values = detial_phase(cC)  # xy为相位
#     phase00 = np.array((x_values, y_values))

#     for i in range(ncell):
#         try_time = 3

#         rategood_tmp = goodGCbump(
#             phase00[0, i], phase00[1, i], spcing, -30-orita,  50)
#         cC_tmp = crossCorrelation(rate_map, rategood_tmp)
#         x_tmp, y_tmp = detial_phase(cC_tmp)  # 以自己的相位
#         real_phase[0, i] = phase00[0, i]+x_tmp[i]  # 真相位
#         real_phase[1, i] = phase00[1, i]+y_tmp[i]
#         self_phase[0, i] = x_tmp[i]  # 以自己为中心的相位
#         self_phase[1, i] = y_tmp[i]

#         while np.sqrt(self_phase[0, i]**2+self_phase[1, i]**2) > stop_dis and try_time >= 1:
#             try_time -= 1
#             print(i, try_time)
#             rategood_tmp = goodGCbump(
#                 real_phase[0, i], real_phase[1, i], spcing, -30-orita,  50)
#             cC_tmp = crossCorrelation(rate_map, rategood_tmp)
#             x_tmp, y_tmp = detial_phase(cC_tmp)  # 以自己的相位
#             real_phase[0, i] = real_phase[0, i]+x_tmp[i]  # 真相位
#             real_phase[1, i] = real_phase[1, i]+y_tmp[i]
#             self_phase[0, i] = x_tmp[i]  # 以自己为中心的相位
#             self_phase[1, i] = y_tmp[i]

#     return real_phase, self_phase
# def detial_phase(F):  # 使用图像处理=找到最近的bump，再拟合求bump中心。注意xy是否弄反##################
#     n = np.shape(F)[0]  # F为互相关图
#     box = np.shape(F)[1]
#     x = np.zeros(n)
#     y = np.zeros(n)
#     target_point = np.array([box/2, box/2])-1
#     for i in range(n):
#         array_2d = F[i]

#         array_2d = array_2d/np.max(array_2d)  # 预处理###########
#         binary_image = (array_2d > 0.6).astype(np.uint8)

#         # 连通区域分析
#         _, _, _, centroids = connectedComponentsWithStats(binary_image)
#         # 计算每个连通区域的中心坐标
#         centers = centroids[1:]  # 跳过背景连通区域
#         # 找到距离 (24.5, 24.5) 最近的中心点

#         distances = np.linalg.norm(centers - target_point, axis=1)
#         closest_center = centers[np.argmin(distances)]
#         # 计算相对于图像中心的偏移量
#         offset = closest_center - target_point

#         x[i] = offset[0]  # 你可以根据需要修改这个值
#         y[i] = offset[1]  # 你可以根据需要修改这个值

#     return y, x


# def detial_phase(F):
#     n = F.shape[0]
#     box = F.shape[1]
#     horizontal_offsets = np.zeros(n, dtype=np.float32)  # 水平偏移量 (x 方向)
#     vertical_offsets = np.zeros(n, dtype=np.float32)    # 垂直偏移量 (y 方向)
#     target_point = np.array([box / 2.0, box / 2.0])-1  # 中心点 (x, y)，确保是浮点数

#     for i in range(n):
#         array_2d = F[i]

#         array_2d = array_2d/np.max(array_2d)  # 预处理###########
#         binary_image = (array_2d > 0.5).astype(np.uint8)

#         # 连通区域分析（基于二值图像）
#         _, labels, _, _ = connectedComponentsWithStats(
#             binary_image.astype(np.uint8))
#         # print(labels, 'label', np.sum(labels))
#         candidate_labels = np.unique(labels)[1:]  # 跳过背景标签 0

#         if len(candidate_labels) == 0:
#             continue  # 无有效连通区域时跳过

#         # 粗定位：找到离目标点最近的连通区域（基于二值化的质心）
#         valid_centroids = []
#         for label in candidate_labels:
#             mask = (labels == label).astype(np.uint8)

#             y_indices, x_indices = np.where(mask > 0)
#             weights = array_2d[y_indices, x_indices].astype(
#                 np.float32)  # 使用原始图像强度作为权重
#             total_weight = np.sum(weights)
#             # print(total_weight, np.sum(mask))
#             if total_weight == 0:
#                 continue  # 跳过无效区域
#             weighted_x = np.sum(x_indices * weights) / total_weight
#             weighted_y = np.sum(y_indices * weights) / total_weight
#             valid_centroids.append([weighted_x, weighted_y])

#         if not valid_centroids:
#             continue  # 无有效加权质心时跳过

#         # 找到距离目标点最近的加权质心
#         valid_centroids = np.array(valid_centroids)
#         distances = np.linalg.norm(valid_centroids - target_point, axis=1)
#         closest_centroid = valid_centroids[np.argmin(distances)]

#         # 计算偏移量
#         offset = closest_centroid - target_point
#         horizontal_offsets[i] = offset[0]  # y 方向偏移
#         vertical_offsets[i] = offset[1]    # x 方向偏移,维度1

#     return vertical_offsets, horizontal_offsets
# def calculate_centroid(points,  spcing_mean):  # bad求质心-偏移。排除dx,dy大的
    # 提取 x, y 坐标和权重
    # x_coords0 = points[:, 0]
    # y_coords0 = points[:, 1]
    # distance = np.sqrt(x_coords0**2+y_coords0**2)
    # indices = np.where(distance < 0.9*spcing_mean/2)[0]
    # # print(len(indices))
    # weights0 = points[:, 2]

    # x_coords = x_coords0[indices]
    # y_coords = y_coords0[indices]
    # weights = weights0[indices]
    # weights = (weights-np.min(weights))/(np.max(weights)-np.min(weights))

    # # print(np.mean(np.abs(x_coords)), np.mean(
    # #     np.abs(y_coords)), np.mean(np.abs(weights)))
    # # 计算总重量
    # total_weight = np.sum(weights)

    # # 计算加权平均 x 和 y 坐标
    # x_centroid = np.sum(x_coords * weights) / total_weight
    # y_centroid = np.sum(y_coords * weights) / total_weight
    # return (x_centroid, y_centroid)
# def get_allshift(d_phase, hh, spcing_mean):

#     ncell = np.shape(d_phase)[0]
#     # hh = np.random.rand(ncell, ncell)
#     all_shift = np.zeros((ncell, 2))
#     indices = np.arange(ncell)
#     self_phase = d_phase[indices, indices]
#     # print(np.mean(np.abs(self_phase)), np.mean(np.abs(d_phase)))

#     d_phase = d_phase - self_phase[:, np.newaxis, :]  # 让自己的相位为00
#     # print(d_phase.shape)
#     # phase_w = np.dstack((d_phase, hh.T))  # 维度1为出发的中心的细胞

#     # mask = ~np.eye(ncell, dtype=bool)
#     # phase_w = phase_w[mask].reshape(ncell, ncell-1, 3)
#     # print(phase_w.shape)
#     allpopt = []
#     allpopv = []
#     for i in range(ncell):
#         # popt, popv = find_shift(
#         #     phase_w[i],  spcing_mean)
#         weight = hh[:, i]
#         phase = d_phase[i]
#         # print(phase.shape)
#         weight = np.delete(weight, i)
#         phase = np.delete(phase, i, axis=0)
#         # print(np.shape(phase), np.shape(weight))
#         popt, popv = find_shift(
#             phase, weight,  spcing_mean)
#         allpopt.append(popt)
#         allpopv.append(popv)
#         all_shift[i, 0] = popt[1] * (spcing_mean/2)

#         all_shift[i, 1] = popt[2]
#         # print(i, popt, all_shift[i, :])

#     return all_shift, allpopt, allpopv
# def find_shift0(phase_w, spcing_mean):  # 以某种细胞为中心，[293,3]
#     x_coords0 = phase_w[:, 0]
#     y_coords0 = phase_w[:, 1]
#     distance = np.sqrt(x_coords0**2+y_coords0**2)
#     indices = np.where(distance < 1*spcing_mean/2)[0]
#     phase_w = phase_w[indices]

#     phase_w[:, 2] = (phase_w[:, 2]-np.min(phase_w[:, 2])) / \
#         (np.max(phase_w[:, 2])-np.min(phase_w[:, 2]))  # 权重从0到1
#     # phase_w[:, 2] = phase_w[:, 2]*spcing_mean/2  # 归一化,后放大

#     x = phase_w[:, 0]/(spcing_mean/2)  # 相位从0到1
#     y = phase_w[:, 1]/(spcing_mean/2)
#     r = np.sqrt(x**2 + y**2)

#     # 计算角度，arctan2自动处理了象限的问题，并返回-pi到pi之间的值
#     theta = np.arctan2(y, x)
#     # popt, popv = fit_parabola(phase_w, initial_guess=(-2, 2, 0, 0.6))
#     popt, popv = fit_parabola(
#         r, theta, phase_w[:, 2], initial_guess=(-0.2, 0.3, 0, 0.6))
#     return popt, popv
