# %%
import os
import numpy as np
import matplotlib.pyplot as plt
import sys
import pickle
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
# 参数
param_ranges = {
    'N_run': [107]
    # 可以添加更多参数及其取值范围
}  # 104正常，106噪声

param_names = list(param_ranges.keys())
param_values = list(param_ranges.values())
assert all(len(values) == len(param_values[0])
           for values in param_values), "所有参数的长度必须一致"

# T = 15+5  # 70*1  # 例如，60 * 2
T = 601  # 601,600
read_file = 1  # 107的0bad
# nums = range(0, repeat0)
# 加载数据
params = {key: values[0] for key, values in param_ranges.items()}
# seeds = list(nums)
cutT = 1
Tall = T-cutT
pars = model.G_pars(**params)
# %%
folder_name = "_".join(
    [f"{key}_{value}" for key, value in params.items()])  # +'T='+str(T)
result_dir = os.path.join(
    current_dir, '..', 'rawdata', 'place', folder_name)
# trajectories, sptime_GC0, sptime_CONJp0, sptime_CONJn0, sptime_pre0, sptime_I0 = analyse.read_saved_files(
#     pars, result_dir, seeds, T, cutT)
trajectory0, sptime_GC0, sptime_CONJp0, sptime_CONJn0, sptime_pre0, sptime_I0 = analyse.read_place_fire(
    pars, result_dir, read_file, cutT)


target_x = trajectory0['target_x']
target_y = trajectory0['target_y']
target_hd = trajectory0['target_hd']
target_v = trajectory0['ego_v']
target_x = target_x[cutT*int(1000/pars['dt_bin']):]
target_y = target_y[cutT*int(1000/pars['dt_bin']):]
target_hd = target_hd[cutT*int(1000/pars['dt_bin']):]
target_v = target_v[cutT*int(1000/pars['dt_bin']):]
# target_x = []  # 处理轨迹数据
# target_y = []
# target_hd = []
# target_v = []
# for i in range(len(seeds)):
#     target_x.extend(trajectories[i]['target_x'])
#     target_y.extend(trajectories[i]['target_y'])
#     target_hd.extend(trajectories[i]['target_hd'])
#     target_v.extend(trajectories[i]['ego_v'])
# target_x = analyse.cut_target(target_x, T, cutT, len(seeds))
# target_y = analyse.cut_target(target_y, T, cutT, len(seeds))
# target_hd = analyse.cut_target(target_hd, T, cutT, len(seeds))
# target_v = analyse.cut_target(target_v, T, cutT, len(seeds))
# print(trajectory.shape)
# %%
trajectory = np.stack([target_x, target_y, target_hd, target_v])

# core = analyse.get_gauss_core(pars['dt_bin'], t_smooth=100)
trE = analyse.time2trainxy(
    sptime_GC0, Tall, pars['Nx'], pars['Ny'], t_l=pars['dt_bin'])  # [64,64,50*t]
trConjp = analyse.time2trainxy(
    sptime_CONJp0, Tall, pars['Nx'], pars['Ny'], t_l=pars['dt_bin'])  # [64,64,50*t]
trConjn = analyse.time2trainxy(
    sptime_CONJn0, Tall, pars['Nx'], pars['Ny'], t_l=pars['dt_bin'])  # [64,64,50*t]
trpre = analyse.time2trainxy(
    sptime_pre0, Tall, pars['Nx'], pars['Ny'], t_l=pars['dt_bin'])  # [64,64,50*t]
trI = analyse.time2trainxy(
    sptime_I0, Tall, 3*pars['NIx'], pars['NIy'], t_l=pars['dt_bin'])  # [64,64,50*t]

# %%
# 保存放电序列trian,运动位置，方向、速度
# 保存到对应文件夹
result_dir2 = os.path.join(
    current_dir, '..', 'rawdata', '3cell_fire', folder_name)
os.makedirs(result_dir2, exist_ok=True)
np.save(os.path.join(result_dir2, 'trajectory.npy'), trajectory)
# 2.0056030e+06,比3.3400000e+02
analyse.save_sparse_matrix(trE, result_dir2, 'trE')
analyse.save_sparse_matrix(trConjp, result_dir2, 'trConjp')
analyse.save_sparse_matrix(trConjn, result_dir2, 'trConjn')
analyse.save_sparse_matrix(trpre, result_dir2, 'trpre')
analyse.save_sparse_matrix(trI, result_dir2, 'trI')
# np.save(os.path.join(result_dir2, 'trE.npy'), trE)
# %%
# 根据放电-轨迹序列得到放电图、HD、V\HDV-调谐曲线
# plt.figure(figsize=(10,10))
# plt.hist(trE.ravel())

# %%
# trE2 = analyse.load_sparse_matrix_int(result_dir, 'trE')#读放电序列数据
sp_bins = 24
hd_bins = 24
v_bins = 24
xbox = 0.6
vmax = 0.4
ratemap, hd_tuning, v_tuning, hdv_tuing, rate_Count, hd_Count, v_Count, hdv_Count = analyse.compute_ratemaps_and_tuning(
    trE, trajectory, sp_bins, hd_bins, v_bins, xbox=xbox, vmax=vmax)
ratemap_Conjp, hd_Conjp, v_Conjp, hdv_Conjp, _, _, _, _ = analyse.compute_ratemaps_and_tuning(
    trConjp, trajectory, sp_bins, hd_bins, v_bins, xbox, vmax)
ratemap_Conjn, hd_Conjn, v_Conjn, hdv_Conjn, _, _, _, _ = analyse.compute_ratemaps_and_tuning(
    trConjn, trajectory, sp_bins, hd_bins, v_bins,  xbox, vmax)
ratemap_pre, hd_pre, v_pre, hdv_pre, _, _, _, _ = analyse.compute_ratemaps_and_tuning(
    trpre, trajectory, sp_bins, hd_bins, v_bins,  xbox, vmax)
ratemap_I, hd_I, v_I, hdv_I, _, _, _, _ = analyse.compute_ratemaps_and_tuning(
    trI, trajectory, sp_bins, hd_bins, v_bins,  xbox, vmax)
# %%
# 使用字典存储数据
Count = {
    "rate": rate_Count,
    "hd": hd_Count,
    "v": v_Count,
    "hdv": hdv_Count,
}
Tuning = {
    "E": {
        "rate": ratemap,
        "hd": hd_tuning,
        "v": v_tuning,
        "hdv": hdv_tuing,
    },
    "Conjp": {
        "rate": ratemap_Conjp,
        "hd": hd_Conjp,
        "v": v_Conjp,
        "hdv": hdv_Conjp
    },
    "Conjn": {
        "rate": ratemap_Conjn,
        "hd": hd_Conjn,
        "v": v_Conjn,
        "hdv": hdv_Conjn
    },
    "pre": {
        "rate": ratemap_pre,
        "hd": hd_pre,
        "v": v_pre,
        "hdv": hdv_pre
    },
    "I": {
        "rate": ratemap_I,
        "hd": hd_I,
        "v": v_I,
        "hdv": hdv_I
    }
}
np.save(os.path.join(result_dir2, 'Count.npy'), Count)
np.save(os.path.join(result_dir2, 'Tuning.npy'), Tuning)
# Count_loaded = np.load(os.path.join(result_dir2, 'Count.npy'), allow_pickle=True).item()
# %%
hd_sc0, hd_stat0 = analyse.getallHD(Tuning['E']['hd'].reshape(-1, hd_bins))
hd_sc1, hd_stat1 = analyse.getallHD(Tuning['Conjp']['hd'].reshape(-1, hd_bins))
hd_sc2, hd_stat2 = analyse.getallHD(Tuning['Conjn']['hd'].reshape(-1, hd_bins))
# hd_sc3, hd_stat3 = analyse.getallHD(Tuning['I']['hd'].reshape(-1, hd_bins))
hd_sc = np.array([hd_sc0, hd_sc1, hd_sc2])
hd_stat = np.array([hd_stat0, hd_stat1, hd_stat2])


v_slop0, v_cov0 = analyse.getallV_slop(Tuning['E']['v'].reshape(-1, v_bins))
v_slop1, v_cov1 = analyse.getallV_slop(
    Tuning['Conjp']['v'].reshape(-1, v_bins))
v_slop2, v_cov2 = analyse.getallV_slop(
    Tuning['Conjn']['v'].reshape(-1, v_bins))
v_slopI, v_cov3 = analyse.getallV_slop(
    Tuning['I']['v'].reshape(-1, v_bins))
v_slop = np.array([v_slop0, v_slop1, v_slop2])

v_cov = np.array([v_cov0, v_cov1, v_cov2])

np.save(os.path.join(result_dir2, 'hd_sc.npy'), hd_sc)
np.save(os.path.join(result_dir2, 'hd_stat.npy'), hd_stat)
np.save(os.path.join(result_dir2, 'v_slop.npy'), v_slop)
np.save(os.path.join(result_dir2, 'v_slopI.npy'), v_slopI)
np.save(os.path.join(result_dir2, 'v_cov.npy'), v_cov)
# %%
plt.figure(figsize=(10, 10))
# plt.imshow(hdv_Conjp[10, 10], origin='lower')
plt.imshow(Tuning['Conjp']['rate'][0, 10], origin='lower')
# plt.plot(Tuning['I']['v'][0, 10])
plt.show()
# %%
