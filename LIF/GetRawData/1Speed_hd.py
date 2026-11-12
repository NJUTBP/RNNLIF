# %%
import numpy as np
from joblib import Parallel, delayed
import os
import importlib
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
current_dir = os.path.dirname(os.path.abspath(__file__))
# 添加上一级文件夹到 sys.path


model = importlib.import_module('model')  # 如果未导入，则导入；如果已导入，则直接使用
analyse = importlib.import_module('analyse')  # 同上
model = importlib.reload(model)
analyse = importlib.reload(analyse)


def run_simulation(T, params, HD, Speed):
    pars = model.G_pars(randxy0=True, **params)
    dt = pars['dt']
    Nx = pars['Nx']
    Ny = pars['Ny']
    NIx = pars['NIx']
    NIy = pars['NIy']
    all_HD, all_W = model.GET4W(pars)

    # T = 7  # stimulat里不设随机数，随机数一样-结果一模一样
    hd = np.ones(int(1000*T/dt))*(np.pi*(HD)/180)
    speed = np.ones(int(1000*T/dt))*Speed
    sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre = model.stimulate(
        pars, T, hd, speed,  all_HD, all_W)

    #
    dt_bin = pars['dt_bin']  # 20ms,放电率的窗口为20ms
    spike_data = {
        "E9": sptime_GC,
        "CONJp9": sptime_CONJp,
        "CONJn9": sptime_CONJn,
        "I9": sptime_I,
        # "pre9": sptime_pre,
    }
    train_para = {
        "E9": (Nx, Ny),
        "CONJp9": (Nx, Ny),
        "CONJn9": (Nx, Ny),
        "I9": (3 * NIx, NIy),
        # "pre9": (Nx, Ny),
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

    tstat = 50
    GC_mean = np.sum(trains['E9'][:, :, tstat:])/Nx/Ny / \
        ((trains['E9'].shape[2]-tstat)/50)
    CONJp_mean = np.sum(trains['CONJp9'][:, :, tstat:]) / \
        Nx / Ny/((trains['CONJp9'].shape[2]-tstat)/50)
    CONJn_mean = np.sum(trains['CONJn9'][:, :, tstat:]) / \
        Nx / Ny/((trains['CONJn9'].shape[2]-tstat)/50)
    I_mean = np.sum(trains['I9'][:, :, tstat:])/(3*NIx) / \
        NIy/((trains['I9'].shape[2]-tstat)/50)
    # pre_mean = np.sum(trains['pre9'][:, :, tstat:])/Nx / \
    #     Ny/((trains['pre9'].shape[2]-tstat)/50)
    print(GC_mean, CONJp_mean, CONJn_mean, I_mean)
    x_value, y_value = analyse.rate2xy(pars, rates['E9'], t_start=1, nslice=10)
    return np.array([x_value, y_value])


# 噪声不同曲线不同
# %%
if __name__ == "__main__":
    T = 6  # 6#标准运行6秒，减去开始的1秒
    param = {
        # 'HDisrand': True,
        # 'W_noise_ratio': 0.2,
        # 'speed_noise': 0.2,
        'paraV': 0.8,
        # 'position_isZ': False,
        'eta_noise_E': 120,
        'N_run': 12,
    }

    # np.linspace(0, 360-30, 12)  # [0, 90, 180, 270]#[0, 7.5, 15, 22.5, 90, 180, 270]

    # 标准参数T=6,np.linspace(0, 360-15, 24)#np.linspace(0, 360-30, 12)，speeds = np.linspace(0, 80, 17)
    # 求paraV，[0, 90, 180, 270],speeds =np.linspace(0, 80, 9)
    # np.linspace(0, 80, 17)  # np.linspace(0, 80, 17)
    # np.linspace(0, 360-30, 12)  # [10, 15]
    hds = np.linspace(0, 360-15, 24)
    speeds = np.linspace(0, 80, 17)#np.linspace(0, 80, 9)
    indices = [(i, j) for i in range(len(hds)) for j in range(len(speeds))]
    results = Parallel(n_jobs=8)(  # n_jobs 是并行任务数，可以根据 CPU 核心数调整
        delayed(run_simulation)(T, param, hds[i], speeds[j])
        for i, j in indices
    )
# 保存到对应文件夹
    n = param['N_run']
    folder_name1 = 'N_run_'+f'{n}'
    result_dir = os.path.join(
        current_dir, '..', 'rawdata', 'speedhd', folder_name1)
    os.makedirs(result_dir, exist_ok=True)

    folder_name2 = "_".join([f"{key}_{value}" for key, value in param.items()])
    result_dir2 = os.path.join(
        current_dir, '..', 'rawdata', 'speedhd', folder_name1, folder_name2)  # 保存参数
    os.makedirs(result_dir2, exist_ok=True)
    result_file = os.path.join(result_dir, 'hd_speeds.npy')
    np.save(result_file, results)

# %%
