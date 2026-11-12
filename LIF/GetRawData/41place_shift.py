import numpy as np
from joblib import Parallel, delayed
import os
import importlib
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
current_dir = os.path.dirname(os.path.abspath(__file__))
task = importlib.import_module('task')
model = importlib.import_module('model')  # 如果未导入，则导入；如果已导入，则直接使用
analyse = importlib.import_module('analyse')  # 同上
task = importlib.reload(task)
model = importlib.reload(model)
analyse = importlib.reload(analyse)

# 模拟随机行走，看shift随时间，看单次的放电


# def run_simulation(params, T, num, box_width=0.6, box_height=0.6):  # 输入参数，时间
def run_simulation(params, T, num, box_width=1.2, box_height=1.2):  # 输入参数，时间
    np.random.seed(num)
    pars = model.G_pars(randxy0=True, **params)
    try:
        dt = pars['dt']
        all_HD, all_W = model.GET4W(pars)
        t_start = 1
        trajectory = task.generate_trajectory(
            T, t_start=t_start, bins=20, x0=0, y0=0, box_width=box_width, box_height=box_height)
        speed, hd = task.trajectory2sphd(
            T, dt, trajectory)  # speed0-50,hd-pi*pi
        traxy = np.stack([trajectory['target_x'], trajectory['target_y']])
        sptime_GC, _, _, _, _ = model.stimulate(
            pars, T, hd, speed,  all_HD, all_W, traxy, 0.675)
        sptime_GC = analyse.spike2float32(sptime_GC, pars['Nx'], pars['Ny'])
        # for i in range(pars['Nx']):
        #     for j in range(pars['Ny']):
        #         sptime_GC[i, j] = np.array(sptime_GC[i, j], dtype=np.float32)

        core = analyse.get_gauss_core(pars['dt_bin'], t_smooth=100)
        trE = analyse.time2trainxy(
            sptime_GC, T, pars['Nx'], pars['Ny'], t_l=pars['dt_bin'])  # [64,64,50*t]
        rateE = analyse.train2rate(trE, core)
        x_value, y_value = analyse.rate2xy(
            pars, rateE, t_start=t_start, nslice=10)

        n = params['N_run']
        folder_name1 = 'N_run_'+f'{n}'

        folder_name2 = "_".join(
            [f"{key}_{value}" for key, value in params.items()])+'T='+str(T)
        result_dir = os.path.join(
            current_dir, '..', 'rawdata', 'randshift', folder_name1)
        result_dir2 = os.path.join(
            current_dir, '..', 'rawdata', 'randshift', folder_name1, folder_name2)

        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(result_dir2, exist_ok=True)
        # 保存路径-轨迹-放电
        np.save(os.path.join(result_dir, f'xy_value0{num}.npy'), np.array(
            [x_value, y_value]))
        np.save(os.path.join(result_dir, f'trajectory0{num}.npy'), trajectory)
        np.save(os.path.join(result_dir, f'sptime_GC0{num}.npy'), sptime_GC)
        # np.save(os.path.join(folder_path, f'rateE0{num}.npy'), rateE)

    except Exception as e:
        print(f"Exception in task with seed {num}: {e}")


if __name__ == '__main__':
    param_ranges = {
        # 'position_isZ': [False, False, False, False, False, False, False],
        # 'is_GC2GC': [True, True, True, True, True, True, True],
        # 'eta_noise_E': [120],
        # 'paraV': [0.8],
        # 'W_noise_ratio':[0],
        # 'speed_noise':[0],
        # 'HDisrand':[True]
        'place_in': [True],
        'distime': [int(10*1000)],
        'time_Ip': [100],
        'I_place': [100],
        'N_run': [107]
        # 可以添加更多参数及其取值范围
    }

    param_names = list(param_ranges.keys())
    param_values = list(param_ranges.values())
    assert all(len(values) == len(param_values[0])
               for values in param_values), "所有参数的长度必须一致"

    T = 61  # 61  # 70*1  # 标准情况跑1分钟，T=61秒,重复32次
    repeat0 = 6  # 32  # 4  # 32
    nums = range(0, repeat0)
    Parallel(n_jobs=6)(
        delayed(run_simulation)(dict(zip(param_names, values)), T, num)
        for values in zip(*param_values)
        for num in nums
    )
