# %%
# import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
# import numpy as np
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
import importlib
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
analyse = importlib.import_module('analyse')  # 同上
analyse = importlib.reload(analyse)
model = importlib.import_module('model')  # 同上
model = importlib.reload(model)
current_dir = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
np.set_printoptions(precision=4, suppress=True)
# 模型结构-细节图【位置分布-hd输入-speed输入-权重-
params = {
    # 'position_isZ': True,
    # 'is_GC2GC': [True],
    # 'eta_noise_E': 60,
    # 'W_noise_ratio': 0.2,
    # 'speed_noise': 0.2,
    # 'HDisrand': True,
    'N_run': 4,
}
pars = model.G_pars(**params)
Nx = pars['Nx']
Ny = pars['Ny']
NIx = pars['NIx']
NIy = pars['NIy']
all_HD, all_W = model.GET4W(pars)
# 保存的文件夹
n = params['N_run']
folder_name2 = "_".join(
    [f"{key}_{value}" for key, value in params.items()])
folder_name1 = 'N_run_'+f'{n}'
folder_path_fig = os.path.join(
    current_dir, '..', 'figures', 'model', folder_name1)
if not os.path.exists(folder_path_fig):
    os.makedirs(folder_path_fig, exist_ok=True)
data_path = os.path.join(
    current_dir, '..', 'rawdata', 'model', folder_name1)
if not os.path.exists(data_path):
    os.makedirs(data_path, exist_ok=True)
para_path = os.path.join(
    current_dir, '..', 'figures', 'model', folder_name1, folder_name2)
if not os.path.exists(para_path):
    os.makedirs(para_path, exist_ok=True)

# %%
# 位置分布
GC_posi = model.get_points_ij(pars, Nx, Ny)
plt.figure(figsize=(10, 6))
plt.scatter(GC_posi[:, :, 0], GC_posi[:, :, 1], s=10)
plt.title('网格细胞在神经片上的位置')
plt.axis('equal')
file_path = os.path.join(folder_path_fig, 'positon.png')
plt.savefig(file_path, dpi=300)
plt.close()

# %%
# conj的头朝向偏好方向
shift_conj, shift_conj_neg, HD_conj, HD_conj_neg = model.getHDandshift(pars)
plt.figure(figsize=(10, 5))
scatter2 = plt.scatter(
    GC_posi[:, :, 0], GC_posi[:, :, 1], s=10, c=HD_conj, cmap='hsv')
cbar = plt.colorbar(scatter2)
cbar.set_label('HD(度)')  # 设置 colorbar 的标签
plt.axis('equal')
plt.title('联合神经元的偏好头朝向方向')
file_path = os.path.join(folder_path_fig, 'hd_pre.png')
plt.savefig(file_path, dpi=300)
plt.close()

# %%
# 头朝向电流
dhd = np.linspace(-180, 180, 100)/180*np.pi
I_hd = model.hd2I(dhd, pars['IHDmax'], pars['sigm_HD2CONJ'])
plt.figure(figsize=(8, 8))
plt.plot(dhd/np.pi*180, I_hd)
plt.xlabel('角度差(度)')
plt.ylabel('头朝向输入电流(mA)')
plt.title('联合细胞接收到的头朝向电流')
file_path = os.path.join(folder_path_fig, 'I_hd.png')
plt.savefig(file_path, dpi=300)
plt.close()
# %%
# 速度电流
speed = np.linspace(0, 40, 2)
if pars['speed_noise'] == 0:
    I_speed_p = speed*pars['paraV']
    I_speed_n = -speed*pars['paraV']/2
    plt.figure(figsize=(10, 10))
    plt.plot(speed, I_speed_p, color='red', label='速度兴奋联合细胞')
    plt.plot(speed, I_speed_n, color='blue', label='速度抑制联合细胞')
    plt.hlines(0, 0, 45, 'k')
    plt.xlabel('速率(cm/s)')
    plt.ylabel('速率输入电流/mA')
    plt.title('联合细胞接收到的速率电流')
    plt.legend()
    file_path = os.path.join(folder_path_fig, 'I_speed.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
else:
    plt.figure(figsize=(10, 10))
    np.random.seed(0)
    Speed_slop = np.random.normal(
        loc=1, scale=pars['speed_noise'], size=(Nx, Ny))
    np.random.seed(1)
    Speed_slop_neg = np.random.normal(
        loc=1, scale=pars['speed_noise'], size=(Nx, Ny))
    I_speed_p = speed[:, np.newaxis] * pars['paraV']*Speed_slop.flatten()
    I_speed_n = -speed[:, np.newaxis] * \
        pars['paraV']/2*Speed_slop_neg.flatten()
    np.random.seed(None)

    for i in range(int(I_speed_p.shape[1]/20)):  # 遍历每一列
        if i == 0:
            # 只在第一次绘制时添加标签
            plt.plot(speed, I_speed_p[:, i],
                     color='red', alpha=0.5, label='速度兴奋联合细胞')
            plt.plot(speed, I_speed_n[:, i],
                     color='blue', alpha=0.5, label='速度抑制联合细胞')
        else:
            # 其他线条不添加标签
            plt.plot(speed, I_speed_p[:, i], color='red', alpha=0.5)
            plt.plot(speed, I_speed_n[:, i], color='blue', alpha=0.5)
        # 添加图例
    plt.hlines(0, 0, 45, 'k')
    plt.xlabel('速率(cm/s)')
    plt.ylabel('速率输入电流/mA')
    plt.title('联合细胞接收到的速率电流')
    plt.legend()
    file_path = os.path.join(folder_path_fig, 'I_speed.png')
    plt.savefig(file_path, dpi=300)
    plt.close()


# %%
# 看权重连接
yplt = model.get_points_ij(pars, Nx, Ny)[:, :, 1].T
xplt = model.get_points_ij(pars, Nx, Ny)[:, :, 0].T
yplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 1].T
xplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 0].T

ncellx = 16
ncelly = 16
GC_posi = model.get_points_ij(pars, Nx, Ny)
shift_conj, shift_conj_neg, HD_conj, HD_conj_neg = model.getHDandshift(pars)
pos_CONJp = model.position_GC2I(pars, shift_conj)
pos_CONJn = model.position_GC2I(pars, shift_conj_neg)
cellx = GC_posi[ncellx, ncelly, 0]
celly = GC_posi[ncellx, ncelly, 1]

# cell_hd=theta_GCpre[ncellx,ncelly]#
plt.figure(figsize=(16, 10))

# 第一个子图
plt.subplot(2, 2, 1)
plt.title('网格细胞对网格细胞权重')
mesh1 = plt.pcolormesh(xplt, yplt, all_W[0][ncellx, ncelly].T)
max_val1 = np.max(all_W[0][ncellx, ncelly].T)  # 计算最大值
ticks1 = np.linspace(0, max_val1, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh1, label='连接强度', ticks=ticks1)  #
plt.scatter(cellx, celly, c='r', s=40)  # 细胞位置，起点
# plt.arrow(cellx, celly,pos_CONJp[ncellx,ncelly,0]-cellx, pos_CONJp[ncellx,ncelly,1]-celly, length_includes_head=True, head_width=1, head_length=2, fc='red', ec='red')
plt.axis('equal')

# 第二个子图
plt.subplot(2, 2, 2)
plt.title('网格细胞对联合细胞权重')
mesh2 = plt.pcolormesh(xplt, yplt, all_W[1][ncellx, ncelly].T)
max_val2 = np.max(all_W[1][ncellx, ncelly].T)  # 计算最大值
ticks2 = np.linspace(0, max_val2, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh2, label='连接强度', ticks=ticks2)  #
plt.scatter(cellx, celly, c='r', s=40)
plt.axis('equal')

# 第三个子图
plt.subplot(2, 2, 3)
plt.title('速度兴奋联合细胞对网格细胞权重')
mesh3 = plt.pcolormesh(xplt, yplt, all_W[2][ncellx, ncelly].T)
max_val3 = np.max(all_W[2][ncellx, ncelly].T)  # 计算最大值
ticks3 = np.linspace(0, max_val3, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh3, label='连接强度', ticks=ticks3)  #
plt.scatter(cellx, celly, c='r', s=40)
plt.arrow(cellx, celly, pos_CONJp[ncellx, ncelly, 0]-cellx, pos_CONJp[ncellx, ncelly, 1] -
          celly, length_includes_head=True, head_width=1, head_length=2, fc='red', ec='red')
plt.axis('equal')

# 第四个子图
plt.subplot(2, 2, 4)
plt.title('速度抑制联合细胞对网格细胞权重')
mesh4 = plt.pcolormesh(xplt, yplt, all_W[3][ncellx, ncelly].T)
max_val4 = np.max(all_W[3][ncellx, ncelly].T)  # 计算最大值
ticks4 = np.linspace(0, max_val4, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh4, label='连接强度', ticks=ticks4)  #
plt.scatter(cellx, celly, c='r', s=40)
plt.arrow(cellx, celly, pos_CONJn[ncellx, ncelly, 0]-cellx, pos_CONJn[ncellx, ncelly, 1] -
          celly, length_includes_head=True, head_width=1, head_length=2, fc='red', ec='red')
plt.axis('equal')

file_path = os.path.join(folder_path_fig, 'weight.png')
plt.savefig(file_path, dpi=300)
plt.close()

# %%简单运行一下lif
dt = pars['dt']
T = 3  # stimulat里不设随机数，随机数一样-结果一模一样
hd = np.ones(int(1000*T/dt))*(np.pi*(90)/180)  # 0
speed = np.ones(int(1000*T/dt))*40  # 40
sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre, I_p, I_n = model.stimulate(
    pars, T, hd, speed,  all_HD, all_W, firstx=8, firsty=14, outI=True)  # 噪声大小正常时
# sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre, I_p, I_n = model.stimulate(
# pars, T, hd, speed,  all_HD, all_W,outI=True)#24-14#90度=8-12
dt_bin = pars['dt_bin']  # 20ms,放电率的窗口为20ms
spike_data = {
    "E9": sptime_GC,
    "CONJp9": sptime_CONJp,
    "CONJn9": sptime_CONJn,
    "I9": sptime_I,
    "pre9": sptime_pre,
}
train_para = {
    "E9": (Nx, Ny),
    "CONJp9": (Nx, Ny),
    "CONJn9": (Nx, Ny),
    "I9": (3 * NIx, NIy),
    "pre9": (Nx, Ny),
}
trains = {}
# 处理每个 spike 数据
for key, sptime in spike_data.items():
    Nx, Ny = train_para[key]
    train = analyse.time2trainxy(sptime, T, Nx, Ny, t_l=dt_bin)
    trains[key] = train
rates = {}
core = analyse.get_gauss_core(dt_bin, t_smooth=100)
# 处理每个 train 数据
for key, train in trains.items():
    rate = analyse.train2rate(train, core)
    rates[key] = rate

n_in1 = 20  # 1秒n张
ndata = int(1000/n_in1)  # dI
ndata2 = int(ndata/dt_bin)  # rateE
tstat = 50
GC_mean = np.sum(trains['E9'][:, :, tstat:])/Nx/Ny / \
    ((trains['E9'].shape[2]-tstat)/50)
CONJp_mean = np.sum(trains['CONJp9'][:, :, tstat:]) / \
    Nx / Ny/((trains['CONJp9'].shape[2]-tstat)/50)
CONJn_mean = np.sum(trains['CONJn9'][:, :, tstat:]) / \
    Nx / Ny/((trains['CONJn9'].shape[2]-tstat)/50)
I_mean = np.sum(trains['I9'][:, :, tstat:])/(3*NIx) / \
    NIy/((trains['I9'].shape[2]-tstat)/50)
pre_mean = np.sum(trains['pre9'][:, :, tstat:])/Nx / \
    Ny/((trains['pre9'].shape[2]-tstat)/50)
print(pre_mean, 'GC_mean', GC_mean, 'I_mean', I_mean, 'p,n',
      CONJp_mean, CONJn_mean)  # 3-15[I=13g=0.4抑制电流-550]


np.save(os.path.join(data_path, 'trains.npy'), trains)
np.save(os.path.join(data_path, 'rates.npy'), rates)
np.save(os.path.join(data_path, 'I_p.npy'), I_p)
np.save(os.path.join(data_path, 'I_n.npy'), I_n)
# %%
# x_value, y_value = analyse.rate2xy(pars, rates['E9'], t_start=1, nslice=5)
# np.save(os.path.join(data_path, 'x_value.npy'), x_value)
# np.save(os.path.join(data_path, 'y_value.npy'), y_value)
# %%
# 画3张图
yplt = model.get_points_ij(pars, Nx, Ny)[:, :, 1].T
xplt = model.get_points_ij(pars, Nx, Ny)[:, :, 0].T
yplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 1].T
xplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 0].T

Tstart = 1
nt = 3  # 共 3 列
ntt = 25  # int((T - Tstart) * 50 / nt)
fig, ax = plt.subplots(3, nt, figsize=(10, 6))

# 存储每个 pcolormesh 对象
ims = []

# 列标题
col_titles = ['t=1秒', 't=1.5秒', 't=2秒']
for j in range(nt):
    ax[0, j].set_title(col_titles[j], fontsize=20, pad=10)  # 为每一列的最上方子图添加标题

# 行标题
row_titles = ['GC', 'Conj_p', 'Conj_n']
for i in range(3):
    fig.text(0.01, 0.8 - i * 0.3,
             row_titles[i], fontsize=20, rotation=0, va='center')  # 在每行的左侧添加标题
for j in range(nt):
    print(Tstart * 50 + ntt * j)
    im0 = ax[0, j].pcolormesh(xplt, yplt, rates['E9']
                              [:, :, Tstart * 50 + ntt * j].T)
    im1 = ax[1, j].pcolormesh(
        xplt, yplt, rates['CONJp9'][:, :, Tstart * 50 + ntt * j].T)
    im2 = ax[2, j].pcolormesh(
        xplt, yplt, rates['CONJn9'][:, :, Tstart * 50 + ntt * j].T)

    ims.append([im0, im1, im2])
    for i in range(3):
        # 隐藏坐标轴的边框
        for spine in ax[i, j].spines.values():
            spine.set_visible(False)
        # 隐藏刻度和标签
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        ax[i, j].axis('equal')
    # for i in range(3):
    #     ax[i, j].set_xticks([])
    #     ax[i, j].set_yticks([])
    #     ax[i, j].axis('equal')

# 添加 colorbar 到每一行的最后一个子图
for i in range(3):
    divider = make_axes_locatable(ax[i, -1])  # 获取最后一列子图的分割器
    cax = divider.append_axes(
        "right", size="10%", pad=0.1)  # 在右侧添加 colorbar 的空间
    cbar = fig.colorbar(ims[j][i], cax=cax)  # 添加 colorbar
    cbar.ax.tick_params(labelsize=12)  # 调整 colorbar 字体大小
    cbar.set_label('放电频率(Hz)', fontsize=12)  # 为 colorbar 添加标签

# 设置总标题
# fig.suptitle(
#     f'pre={pre_mean:.2f} gc={GC_mean:.2f} I={I_mean:.2f} pn={CONJp_mean:.2f}-{CONJn_mean:.2f}',
#     fontsize=16
# )

# 调整子图间距
plt.subplots_adjust(hspace=0.01, wspace=0.01)

# 使用 tight_layout 进一步调整布局
plt.tight_layout()
# plt.show()
file_path = os.path.join(folder_path_fig, 'sample_run.png')
plt.savefig(file_path, dpi=300)
plt.close()
# %%
