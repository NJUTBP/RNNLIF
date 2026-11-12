import numpy as np
import matplotlib.pyplot as plt
import os
# 画图函数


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
                selected_images[i * grid_size + j].T, origin='lower')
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


def drawmany(images):
    selected_images = images
    # 将这100个图像排列成一个10x10的网格
    grid_size = int(np.sqrt(len(selected_images)))

    # 创建一个大图
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))

    # 遍历并在子图中显示每个图像
    for i in range(grid_size):
        for j in range(grid_size):
            #             ax[i, j].imshow(selected_images[i * grid_size + j])
            ax[i, j].imshow(
                selected_images[i * grid_size + j].T, origin='lower')
            # ax[i, j].pcolormesh(selected_images[i * grid_size + j])
            ax[i, j].axis('off')

    plt.show()


def drawmanyT(images):
    selected_images = images
    # 将这100个图像排列成一个10x10的网格
    grid_size = int(np.sqrt(len(selected_images)))

    # 创建一个大图
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))

    # 遍历并在子图中显示每个图像
    for i in range(grid_size):
        for j in range(grid_size):
            ax[i, j].imshow(
                selected_images[i * grid_size + j].T, origin='lower')
            ax[i, j].axis('off')

    plt.show()


def drawmanybig(images):
    selected_images = images
    # 将这100个图像排列成一个10x10的网格
    grid_size = int(np.sqrt(len(selected_images)))+1

    # 创建一个大图
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))

    # 遍历并在子图中显示每个图像
    for i in range(grid_size):
        for j in range(grid_size):
            ax[i, j].imshow(selected_images[i * grid_size + j])
            ax[i, j].axis('off')

    plt.show()


def drawHD(tuning, ma=0.4, mi=0):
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
            ax[i, j].axhline(y=0, color='red', linestyle='--')
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])

    plt.show()


def drawSP(tuning, mi=0):
    n = np.shape(tuning)[1]
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
#     angles = np.concatenate((angles, [angles[0]]))

    grid_size = int(np.sqrt(np.shape(tuning)[0]))
#     fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10),subplot_kw={'projection': 'polar'})
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for i in range(grid_size):
        for j in range(grid_size):
            data = tuning[i * grid_size + j]

            ax[i, j].plot(angles, data)
#             ax[i, j].set_ylim(0,0.4)
            ax[i, j].set_ylim(mi,)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
    plt.show()


def drawHDp(tuning, ma=0.2):
    n = np.shape(tuning)[1]
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))

    grid_size = int(np.sqrt(np.shape(tuning)[0]))
    fig, ax = plt.subplots(grid_size, grid_size, figsize=(
        10, 10), subplot_kw={'projection': 'polar'})
#     fig, ax = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for i in range(grid_size):
        for j in range(grid_size):
            data = tuning[i * grid_size + j]

    # 将最后一个数复制到列表的最前面，以闭合图形
            data = np.concatenate((data, [data[0]]))

            # 画图
            ax[i, j].plot(angles, data)
            ax[i, j].set_ylim(0, ma)

            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            # 设置极坐标的角度标签
#             ax[i,j].set_xticks(angles[:-1])
#             ax[i,j].set_xticklabels(np.arange(1, len(angles)))

            # 显示图形
    plt.show()
