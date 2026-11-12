# -*- coding: utf-8 -*-
import numpy as np
import torch
from matplotlib import pyplot as plt

import scipy
import scipy.stats
from imageio import imsave
# import cv2
import os


def concat_images(images, image_width, spacer_size):
    """ Concat image horizontally with spacer """
    spacer = np.ones([image_width, spacer_size, 4], dtype=np.uint8) * 255
    images_with_spacers = []

    image_size = len(images)

    for i in range(image_size):
        images_with_spacers.append(images[i])
        if i != image_size - 1:
            # Add spacer
            images_with_spacers.append(spacer)
    ret = np.hstack(images_with_spacers)
    return ret


def concat_images_in_rows(images, row_size, image_width, spacer_size=4):
    """ Concat images in rows """
    column_size = len(images) // row_size
    spacer_h = np.ones([spacer_size, image_width*column_size + (column_size-1)*spacer_size, 4],
                       dtype=np.uint8) * 255

    row_images_with_spacers = []

    for row in range(row_size):
        row_images = images[column_size*row:column_size*row+column_size]
        row_concated_images = concat_images(
            row_images, image_width, spacer_size)
        row_images_with_spacers.append(row_concated_images)

        if row != row_size-1:
            row_images_with_spacers.append(spacer_h)

    ret = np.vstack(row_images_with_spacers)
    return ret


def convert_to_colormap(im, cmap):
    im = cmap(im)
    im = np.uint8(im * 255)
    return im


def rgb(im, cmap='jet', smooth=True):
    cmap = plt.cm.get_cmap(cmap)
    np.seterr(invalid='ignore')  # ignore divide by zero err
    im = (im - np.min(im)) / (np.max(im) - np.min(im))
    # if smooth:
    #     im = cv2.GaussianBlur(im, (3,3), sigmaX=1, sigmaY=0)
    im = cmap(im)
    im = np.uint8(im * 255)
    return im


def plot_ratemaps(activations, n_plots, cmap='jet', smooth=True, width=64):
    images = [rgb(im, cmap, smooth) for im in activations[:n_plots]]
    rm_fig = concat_images_in_rows(
        images, n_plots//width, activations.shape[-1])
    return rm_fig


def plot_tuning_curves(tuning_matrix, folder_path_fig, filename='hdall.png'):
    # 确保矩阵是正确的形状
    # assert tuning_matrix.shape == (2048, 24), "Tuning matrix must have the shape (2048, 24)."
    n = np.shape(tuning_matrix)[0]
    row0 = int(n/32)

    # 找到整个矩阵中的最大值和最小值
    y_min = np.min(tuning_matrix)
    y_max = np.max(tuning_matrix)

    # 创建一个新的图像
    fig, axs = plt.subplots(row0, 32, figsize=(32, row0))  # 32x64 的子图网格

    # 遍历所有神经元
    for i in range(n):
        # 获取当前神经元的数据
        neuron_data = tuning_matrix[i, :]

        # 计算当前神经元应该位于哪个子图
        row = i // 32
        col = i % 32

        # 绘制数据到对应的子图
        axs[row, col].plot(neuron_data)

        # 设置y轴的范围为相同
        axs[row, col].set_ylim([y_min, y_max])

        # 清除刻度以保持整洁
        axs[row, col].set_xticks([])
        axs[row, col].set_yticks([])

    # 自动调整子图参数，使子图之间的间距合适
    plt.tight_layout()
    # 保存图像
    file_path = os.path.join(folder_path_fig, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
    # plt.savefig(filename, dpi=300)  # 你可以根据需要调整dpi（每英寸点数）


def plot_HDV(image_matrix, folder_path_fig, filename='HDVall.png'):
    # 确保矩阵是正确的形状
    n = np.shape(image_matrix)[0]
    row0 = int(n/32)
    # 创建一个新的图像
    fig, axs = plt.subplots(row0, 32, figsize=(32, row0))  # 32x64 的子图网格

    # 遍历所有图像
    for i in range(n):
        # 获取当前图像的数据
        image_data = image_matrix[i, :, :].T

        # 计算当前图像应该位于哪个子图
        row = i // 32
        col = i % 32

        # 绘制数据到对应的子图
        # axs[row, col].imshow(image_data)  # 使用灰度颜色映射
        axs[row, col].pcolormesh(image_data)  # 使用灰度颜色映射
        # 清除刻度以保持整洁
        axs[row, col].set_xticks([])
        axs[row, col].set_yticks([])

    # 自动调整子图参数，使子图之间的间距合适
    plt.tight_layout()
    file_path = os.path.join(folder_path_fig, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
    # # 保存图像
    # plt.savefig(filename, dpi=300)  # 你可以根据需要调整dpi（每英寸点数）


def get_rate(model, trajectory_generator, options, t=10):
    # rate=np.zeros((options.Ng,options.batch_size*options.sequence_length*t))
    rate = []
    # inputsall = []
    v_all = []
    init_actv_all = []
    for index in range(t):
        inputs, pos_batch, v, hd = trajectory_generator.get_test_batch()
        g_batch = model.g(inputs).detach().cpu().numpy()
        rate.append(g_batch)
        v, init_actv = inputs
        v_all.append(v)
        init_actv_all.append(init_actv)
        # inputsall.append(list(inputs))  # 将输入张量也转换为 NumPy 数组
        print(np.shape(g_batch))  # 打印形状以确认
    return rate, v_all, init_actv_all


# def get_rate(model, trajectory_generator, options, t=10):
#     # rate=np.zeros((options.Ng,options.batch_size*options.sequence_length*t))
#     rate = []
#     # inputsall = []
#     v_all = []
#     init_actv_all = []
#     for index in range(t):
#         inputs, pos_batch, v, hd = trajectory_generator.get_test_batch()
#         g_batch = model.g(inputs).detach().cpu().numpy()
#         rate.append(g_batch)
#         v, init_actv = inputs
#         v_all.append(v)
#         init_actv_all.append(init_actv)
#         # inputsall.append(list(inputs))  # 将输入张量也转换为 NumPy 数组
#         print(np.shape(g_batch))  # 打印形状以确认
#     return rate, v_all, init_actv_all

# def to_numpy_cpu(tensor_or_array):
#     if isinstance(tensor_or_array, torch.Tensor):
#         return tensor_or_array.numpy()
#     elif isinstance(tensor_or_array, np.ndarray):
#         return tensor_or_array
#     else:
#         raise ValueError("Unsupported type: {}".format(type(tensor_or_array)))


def get_tra(model, trajectory_generator, options, t=1):
    # rate=np.zeros((options.Ng,options.batch_size*options.sequence_length*t))
    # rate = []
    # inputsall = []
    v_all = []
    hd_all = []
    pos_all = []
    for index in range(t):
        _, pos, ego_v, target_hd = trajectory_generator.get_test_batch()
        # print(type(pos), type(ego_v), type(target_hd))
        v_all.append(ego_v)
        hd_all.append(target_hd)
        pos_all.append(pos)

    return pos_all, v_all, hd_all


def HDVall(model, trajectory_generator, options, bins=int(360/15), n_avg=None, Ng=2048, idxs=None):
    if not n_avg:
        n_avg = 1000 // options.sequence_length

    if not np.any(idxs):
        idxs = np.arange(Ng)
    idxs = idxs[:Ng]
    HDV = np.zeros((Ng, bins, bins))
    HDVcount = np.zeros((bins, bins))
    for index in range(n_avg):
        inputs, pos_batch, v, hd = trajectory_generator.get_test_batch()
        g_batch = model.g(inputs).detach().cpu().numpy()

        hd = np.transpose(hd)
        hd = hd+np.pi  # [128,20]
        # print(hd.shape,g_batch.shape)
        hd = np.reshape(hd, [-1, 1])  # [128*20]
        hd_batch = hd/(2*np.pi)*bins

        g_batch = g_batch[:, :, idxs].reshape(-1, Ng)  # [128*20,2048]

        v = np.transpose(v)*50  # v变成0-2m/s
        v = np.reshape(v, [-1, 1])  # [128*20]
        v_batch = v/2*bins

        for i in range(options.batch_size*options.sequence_length):
            hdin = hd_batch[i]
            vin = v_batch[i]
            if hdin >= 0 and hdin < bins and vin >= 0 and vin < bins:
                HDVcount[int(hdin), int(vin)] += 1
                HDV[:, int(hdin), int(vin)] += g_batch[i, :]

    for i in range(bins):
        for j in range(bins):
            if HDVcount[i, j] > 0:
                HDV[:, i, j] /= HDVcount[i, j]
    return HDV, HDVcount


def HDtuningandv(model, trajectory_generator, options, bins=int(360/15), n_avg=None, Ng=2048, idxs=None):
    if not n_avg:
        n_avg = 1000 // options.sequence_length

    if not np.any(idxs):
        idxs = np.arange(Ng)
    idxs = idxs[:Ng]

    # g = np.zeros([n_avg, options.batch_size * options.sequence_length, Ng])
    # theta=np.zeros([n_avg, options.batch_size * options.sequence_length, 1])

    hdtuning = np.zeros([Ng, bins])
    hdcounts = np.zeros(bins)
    vtuning = np.zeros([Ng, bins])
    vcounts = np.zeros(bins)

    for index in range(n_avg):
        inputs, pos_batch, v, hd = trajectory_generator.get_test_batch()
        g_batch = model.g(inputs).detach().cpu().numpy()

        hd = np.transpose(hd)
        hd = hd+np.pi  # [128,20]
        # print(hd.shape,g_batch.shape)
        hd = np.reshape(hd, [-1, 1])  # [128*20]

        g_batch = g_batch[:, :, idxs].reshape(-1, Ng)  # [128*20,1024]

        v = np.transpose(v)*50  # v变成0-2m/s#0.02秒
        # v=np.transpose(v)*50#v变成0-2m/s
        v = np.reshape(v, [-1, 1])  # [128*20]
        v_batch = v/2*bins

        hd_batch = hd/(2*np.pi)*bins
        # print(hd_batch[:50])
        for i in range(options.batch_size*options.sequence_length):
            hdin = hd_batch[i]
            vin = v_batch[i]
            if hdin >= 0 and hdin < bins:
                hdcounts[int(hdin)] += 1
                hdtuning[:, int(hdin)] += g_batch[i, :]
            if vin >= 0 and vin < bins:
                vcounts[int(vin)] += 1
                vtuning[:, int(vin)] += g_batch[i, :]
    for i in range(bins):
        if hdcounts[i] > 0:
            hdtuning[:, i] /= hdcounts[i]

    for i in range(bins):
        if vcounts[i] > 0:
            vtuning[:, i] /= vcounts[i]
    return hdtuning, hdcounts, vtuning, vcounts


def compute_ratemaps(model, trajectory_generator, options, res=20, n_avg=None, Ng=2048, idxs=None):
    '''Compute spatial firing fields'''

    if not n_avg:
        n_avg = 1000 // options.sequence_length
    # n_avg=20##########################################################################################
    if not np.any(idxs):
        idxs = np.arange(Ng)
    idxs = idxs[:Ng]

    activations = np.zeros([Ng, res, res])
    counts = np.zeros([res, res])

    for index in range(n_avg):
        inputs, pos_batch, _, _ = trajectory_generator.get_test_batch()
        g_batch = model.g(inputs).detach().cpu().numpy()

        pos_batch = np.reshape(pos_batch.cpu(), [-1, 2])
        g_batch = g_batch[:, :, idxs].reshape(-1, Ng)

        x_batch = (pos_batch[:, 0] + options.box_width /
                   2) / (options.box_width) * res
        y_batch = (pos_batch[:, 1] + options.box_height /
                   2) / (options.box_height) * res

        for i in range(options.batch_size*options.sequence_length):
            x = x_batch[i]
            y = y_batch[i]
            if x >= 0 and x < res and y >= 0 and y < res:
                counts[int(x), int(y)] += 1
                activations[:, int(x), int(y)] += g_batch[i, :]

    for x in range(res):
        for y in range(res):
            if counts[x, y] > 0:
                activations[:, x, y] /= counts[x, y]

    # # scipy binned_statistic_2d is slightly slower
    # activations = scipy.stats.binned_statistic_2d(pos[:,0], pos[:,1], g.T, bins=res)[0]
    rate_map = activations.reshape(Ng, -1)

    return activations, rate_map, counts


def save_ratemaps(model, trajectory_generator, options, step, res=20, n_avg=None):
    if not n_avg:
        n_avg = 1000 // options.sequence_length

    activations, rate_map, counts = compute_ratemaps(model, trajectory_generator,
                                                     options, Ng=options.Ng, res=res, n_avg=n_avg)
    rm_fig = plot_ratemaps(activations, n_plots=len(activations))
    ckpt_dir = os.path.join(options.save_dir, options.run_ID)
    if not os.path.isdir(ckpt_dir):
        os.makedirs(ckpt_dir, exist_ok=True)
    imdir = options.save_dir + "/" + options.run_ID
    imsave(imdir + "/" + str(step) + ".png", rm_fig)
    return activations, counts, rate_map


def save_autocorr(sess, model, save_name, trajectory_generator, step, flags):
    starts = [0.2] * 10
    ends = np.linspace(0.4, 1.0, num=10)
    coord_range = ((-1.1, 1.1), (-1.1, 1.1))
    masks_parameters = zip(starts, ends.tolist())
    latest_epoch_scorer = scores.GridScorer(20, coord_range, masks_parameters)

    res = dict()
    index_size = 100
    for _ in range(index_size):
        feed_dict = trajectory_generator.feed_dict(
            flags.box_width, flags.box_height)
        mb_res = sess.run({
            'pos_xy': model.target_pos,
            'bottleneck': model.g,
        }, feed_dict=feed_dict)
        res = utils.concat_dict(res, mb_res)

    filename = save_name + '/autocorrs_' + str(step) + '.pdf'
    imdir = flags.save_dir + '/'
    out = utils.get_scores_and_plot(
        latest_epoch_scorer, res['pos_xy'], res['bottleneck'],
        imdir, filename)
