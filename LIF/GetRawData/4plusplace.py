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
# 多次短时间的随机行走，最后叠加起来，看放电图，以及性质


def run_simulation(params, T, num, box_width=1.2, box_height=1.2):  # 输入参数，时间
    np.random.seed(num)
    pars = model.G_pars(randxy0=False, **params)  # 初始位置相同
    n = params['N_run']
    folder_name1 = 'N_run_'+f'{n}'
    folder_name2 = "_".join(
        [f"{key}_{value}" for key, value in params.items()])+'T='+str(T)
    result_dir = os.path.join(
        current_dir, '..', 'rawdata', 'place', folder_name1)
    result_dir2 = os.path.join(
        current_dir, '..', 'rawdata', 'place', folder_name1, folder_name2)
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(result_dir2, exist_ok=True)  # 用文件夹保存参数
    try:
        t_start = 1
        trajectory = task.generate_trajectory(
            T, t_start=t_start, bins=20, x0=0, y0=0, box_width=box_width, box_height=box_height)
        speed, hd = task.trajectory2sphd(T, pars['dt'], trajectory)
        traxy = np.stack([trajectory['target_x'], trajectory['target_y']])
        np.save(os.path.join(
            result_dir, f'trajectory_{num}.npy'), arr=trajectory)

        all_HD, all_W = model.GET4W(pars)
        sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre = model.stimulate(
            pars, T, hd, speed,  all_HD, all_W, traxy, spacing=0.7)#00=0.675,02=0.7

        sptime_GC = analyse.spike2float32(sptime_GC, pars['Nx'], pars['Ny'])
        sptime_CONJp = analyse.spike2float32(
            sptime_CONJp, pars['Nx'], pars['Ny'])
        sptime_CONJn = analyse.spike2float32(
            sptime_CONJn, pars['Nx'], pars['Ny'])
        sptime_I = analyse.spike2float32(
            sptime_I, int(3*pars['NIx']), pars['NIy'])
        sptime_pre = analyse.spike2float32(sptime_pre, pars['Nx'], pars['Ny'])

        np.save(os.path.join(
            result_dir, f'sptime_GC_{num}.npy'), arr=sptime_GC)
        np.save(os.path.join(
            result_dir, f'sptime_CONJp_{num}.npy'), arr=sptime_CONJp)
        np.save(os.path.join(
            result_dir, f'sptime_CONJn_{num}.npy'), arr=sptime_CONJn)
        np.save(os.path.join(result_dir, f'sptime_I_{num}.npy'), arr=sptime_I)
        np.save(os.path.join(
            result_dir, f'sptime_pre_{num}.npy'), arr=sptime_pre)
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
        'place_in':[True],
        'N_run': [105]
        # 可以添加更多参数及其取值范围
    }
    #记得修改网格间距，spcing
    param_names = list(param_ranges.keys())
    param_values = list(param_ranges.values())
    assert all(len(values) == len(param_values[0])
               for values in param_values), "所有参数的长度必须一致"

    T = 60*10+1  # 7  # 15+5  # 70*1  #标准时间20秒，20-5，排除前5秒数据
    repeat0 = 2  # 60  # 4  # 60#重复60次，总时长15分钟
    nums = range(0, repeat0)
    Parallel(n_jobs=2)(
        delayed(run_simulation)(dict(zip(param_names, values)), T, num)
        for values in zip(*param_values)
        for num in nums
    )
