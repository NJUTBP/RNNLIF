import numpy as np
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import os
import importlib
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
current_dir = os.path.dirname(os.path.abspath(__file__))
# 添加上一级文件夹到 sys.path

plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
np.set_printoptions(precision=4, suppress=True)

# 动态导入并重新加载模块
model = importlib.import_module('model')  # 如果未导入，则导入；如果已导入，则直接使用
analyse = importlib.import_module('analyse')  # 同上
# 重新加载模块
model = importlib.reload(model)
analyse = importlib.reload(analyse)


def run_simulation(params):
    # import analyse
    # import model
    # importlib.reload(model)
    # importlib.reload(analyse)
    default_params = {
        'dt': 0.2, 'NM2AM0': 0.4, 'J_EE': 0.6, 'sigm_E': 9, 'J_conj': 0.5,
        'sigm_conjout': 9, 'l_shift': 8, 'c_GC2CONJ': 2, 'GC2CONJout': 3.5, 'gGC2E_NM': 0.2,
        'gE2I_NM': 0.2, 'c_I2GC': 2.2, 'gIE_GA': 0.3, 'paraV': 0.4, 'sigm_HD2CONJ': 60/180*np.pi,
        'IHDmax': 180, 'IGC0': 700, 'Iconj0': 340, 'Ii0': 300,
        'dt_bin': 20, 'pre_belen': 1.1, 'pre_shift': 0.5, 'pre_add': 0.07,
        'position_isZ': False, 'randxy0': False, 'HDisrand': False, 'is_GC2GC': True,
        'W_noise_ratio': 0, 'speed_noise': 0, 'eta_noise_E': 120, 'eta_noise_I': 70,
    }
# 'IHDmax': 160, 'IGC0': 650, 'Iconj0': 340, 'Ii0': 300,
    # 移除 default_params 中与 params 重复的键
    default_params = {k: v for k, v in default_params.items()
                      if k not in params}
    pars = model.G_pars(**default_params, **params)
    # print('1\\', 'dt:', pars['dt'], pars['HDisrand'], pars['randxy0'], pars['W_noise_ratio'],
    #       pars['speed_noise'], pars['eta_noise_E'])
    dt = pars['dt']
    Nx = pars['Nx']
    Ny = pars['Ny']
    NIx = pars['NIx']
    NIy = pars['NIy']
    all_HD, all_W = model.GET4W(pars)

    T = 6  # stimulat里不设随机数，随机数一样-结果一模一样
    hd = np.ones(int(1000*T/dt))*(np.pi*(180)/180)
    speed = np.ones(int(1000*T/dt))*40
    sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre = model.stimulate(
        pars, T, hd, speed,  all_HD, all_W)

    #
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
    for key, sptime in spike_data.items():
        Nx, Ny = train_para[key]
        train = analyse.time2trainxy(sptime, T, Nx, Ny, t_l=dt_bin)
        trains[key] = train
    rates = {}
    core = analyse.get_gauss_core(dt_bin, t_smooth=100)
    for key, train in trains.items():
        rate = analyse.train2rate(train, core)
        rates[key] = rate

    tcut = 2
    tstat = int(tcut*dt_bin)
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

    x_value, y_value = analyse.rate2xy(
        pars, rates['E9'], t_start=tcut, nslice=10)
    run9 = np.sqrt(x_value[-1]**2+y_value[-1]**2)/(T-tcut)

    ##
    # 看不同方向的放电
    staT = tstat
    N_HD = 16
    M16 = model.get_M16(Nx, Ny)
    theta_rate = np.zeros(N_HD)
    for i in range(N_HD):
        theta_rate[i] = np.mean(rates['CONJp9'][M16 == i][:, staT:])
    hd3 = theta_rate[3]/theta_rate[8]
    hd4 = theta_rate[4]/theta_rate[8]
    hd5 = theta_rate[5]/theta_rate[8]
    #######
    yplt = model.get_points_ij(pars, Nx, Ny)[:, :, 1].T
    xplt = model.get_points_ij(pars, Nx, Ny)[:, :, 0].T
    yplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 1].T
    xplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 0].T
    nt = 12  # 共5*5张
    ntt = int(T*50/nt)
    # tt = 0
    fig, ax = plt.subplots(6, nt, figsize=(18, 8))

    for j in range(nt):
        im0 = ax[0, j].pcolormesh(xplt, yplt, rates['E9'][:, :, ntt * j].T)
        im2 = ax[2, j].pcolormesh(xplt, yplt, rates['CONJp9'][:, :, ntt * j].T)
        im3 = ax[3, j].pcolormesh(xplt, yplt, rates['CONJn9'][:, :, ntt * j].T)
        im4 = ax[4, j].pcolormesh(
            xplt0, yplt0, rates['I9'][10:10 + NIx, :, ntt * j].T)
        im5 = ax[5, j].pcolormesh(xplt, yplt, rates['pre9'][:, :, ntt * j].T)
        im1 = ax[1, j].pcolormesh(analyse.rate2square(
            pars, rates['E9'][:, :, ntt * j]))

        for i in range(6):
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
            ax[i, j].axis('equal')
# 在每行的最后一个子图中添加 colorbar
    for i in range(6):
        # 获取每行的最后一个子图
        last_ax = ax[i, -1]

        # 根据每行的最后一个子图的内容设置 colorbar
        if i == 0:
            fig.colorbar(im0, ax=last_ax, orientation='vertical')
        elif i == 1:
            fig.colorbar(im1, ax=last_ax, orientation='vertical')
        elif i == 2:
            fig.colorbar(im2, ax=last_ax, orientation='vertical')
        elif i == 3:
            fig.colorbar(im3, ax=last_ax, orientation='vertical')
        elif i == 4:
            fig.colorbar(im4, ax=last_ax, orientation='vertical')
        elif i == 5:
            fig.colorbar(im5, ax=last_ax, orientation='vertical')
    run_perpn = run9/((CONJp_mean-CONJn_mean)/(CONJp_mean+CONJn_mean))
    fig.suptitle(
        f'pre={pre_mean:.2f}gc={GC_mean:.2f}I={I_mean:.2f}pn{CONJp_mean:.2f}-{CONJn_mean:.2f}run={run9:.2f}-{run_perpn:.2f}hd={hd3:.2f}-{hd4:.2f}-{hd5:.2f}', fontsize=16)
    plt.subplots_adjust(hspace=0.1, wspace=0.05)

    folder_name = "_".join(params.keys())  # 例如 "J_conj_IGC0"
    folder_path = os.path.join(
        current_dir, '..', 'rawdata', "para_plot", folder_name)
    # folder_path = f"para_plot/{str(param_name)}"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)

    filename = "_".join(
        [f"{key}_{value}" for key, value in params.items()]) + ".png"  # 例如 "J
    file_path = os.path.join(folder_path, filename)
    plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质量
    plt.close()


# [0.6, 0.6, 0.6, 0.6, 0.6, 0.6]
    # 'IHDmax': [130, 160, 200, 230, 260, 300],
    # 'Iconj0': [370, 340, 300, 270, 240, 200],
if __name__ == "__main__":
    # 定义目标参数及其取值范围
    param_ranges = {
        # 'N_run': np.ones(7),
        # 'sigm_E': [8, 9, 10, 11, 12, 13, 14],
        # 'position_isZ': [False, False, False, False, False, False, False],
        # 'J_EE': [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        # 'J_conj': [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        # 'sigm_conjout': [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        # 'IHDmax': [150, 160, 170, 180,  190, 200, 210],
        # 'Iconj0': 520-np.array([150, 160, 170, 180,  190, 200, 210]),
        # 'Iconj0': [260, 280,  300,  320,  340, 360, 380, 400, 420, 440, 460]
        # 'IGC0': [560, 580, 600, 620, 640, 650, 660, 680, 700, 720, 740, 760]
        # 'c_I2GC': [1.4, 1.6, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6],
        # 'c_GC2CONJ': [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        # 'GC2CONJout': [2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.2, 4.4]
        # 'Iconj0': [220, 240, 260, 280, 300, 320, 340],
        # 'is_GC2GC': [True, True, True, True, True, True, True],
        # 'is_GC2GC': [False, False, False, False, False, False, False],
        'l_shift': [7.2, 7.4, 7.6, 7.8, 8.0, 8.2, 8.4, 8.5, 8.6, 8.8, 9, 9.2],
        # 'eta_noise_E': [15, 30, 60, 90, 120, 150, 180],
        #
        # 可以添加更多参数及其取值范围
    }

    param_names = list(param_ranges.keys())
    param_values = list(param_ranges.values())
    assert all(len(values) == len(param_values[0])
               for values in param_values), "所有参数的长度必须一致"

    Parallel(n_jobs=6)(  # n_jobs 是并行任务数，可以根据 CPU 核心数调整
        delayed(run_simulation)(dict(zip(param_names, values)))
        for values in zip(*param_values)
    )
