# 细胞放电-空间方向速度调谐
import os
import numpy as np
import sys
import importlib
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)

data_name = str(np.load('data_name.npy',  allow_pickle=True))
print(data_name)
folder_path_fig = os.path.join(
    current_dir, '..', "figures", data_name, '2fig_tuing_curve')  # 图片保存位置
if not os.path.exists(folder_path_fig):
    os.makedirs(folder_path_fig, exist_ok=True)

# 载入数据
folder_path = os.path.join(
    current_dir, '..', '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)  # rnn全部数据
# rate_map,rate_count,hd_tuning,hd_count,v_tuning,v_count,HDV_tuning,HDV_count,
# W_ih,W_hh,W_deco
scores_dir = os.path.join(current_dir, '..', 'data',
                          data_name, 'scores')  # 注意路径
cellid_dir = os.path.join(current_dir, '..', 'data', data_name, 'cellid')
# 细胞分类
use_cell = np.load(os.path.join(
    cellid_dir, 'use_cell.npy'), allow_pickle=True)
GC_high = np.load(os.path.join(
    cellid_dir, 'GC_high.npy'), allow_pickle=True)  # 网格得分高
HD_high = np.load(os.path.join(
    cellid_dir, 'HD_high.npy'), allow_pickle=True)
Conj_cell = np.load(os.path.join(
    cellid_dir, 'Conj_cell.npy'), allow_pickle=True)
GC_real = np.load(os.path.join(
    cellid_dir, 'GC_real.npy'), allow_pickle=True)  # 纯网格
HD_real = np.load(os.path.join(
    cellid_dir, 'HD_real.npy'), allow_pickle=True)
None_real = np.load(os.path.join(
    cellid_dir, 'None_real.npy'), allow_pickle=True)

GC_real_sorted = np.load(os.path.join(
    cellid_dir, 'GC_real_sorted.npy'), allow_pickle=True)
HD_real_sorted = np.load(os.path.join(
    cellid_dir, 'HD_real_sorted.npy'), allow_pickle=True)
# 空间调谐
filename = data_name+'-' + 'ratemap_gc' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.rate_map[GC_real[:64]],  filename, folder_path_fig)
# f_plot.drawmany_save(
#     rnn0.rate_map[GC_real_sorted[:64]],  filename, folder_path_fig)
filename = data_name+'-' + 'ratemap_hd' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.rate_map[HD_real[:64]],  filename, folder_path_fig)

filename = data_name+'-' + 'ratemap_conj' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.rate_map[Conj_cell[:25]],  filename, folder_path_fig)

filename = data_name+'-' + 'ratemap_none' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.rate_map[None_real[:64]],  filename, folder_path_fig)

# 头朝向调谐
hdmax = np.max(rnn0.hd_tuning)
filename = data_name+'-' + 'HDtun_gc' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.hd_tuning[GC_real[:64]],  filename,
                   folder_path_fig, hdmax)

filename = data_name+'-' + 'HDtun_hd' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.hd_tuning[HD_real[:64]],  filename,
                   folder_path_fig, hdmax)
# f_plot.drawHD_save(rnn0.hd_tuning[HD_real_sorted[:64]],  filename,
#                    folder_path_fig, hdmax)
filename = data_name+'-' + 'HDtun_conj' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.hd_tuning[Conj_cell[:25]],  filename,
                   folder_path_fig, hdmax)

filename = data_name+'-' + 'HDtun_none' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.hd_tuning[None_real[:64]],  filename,
                   folder_path_fig, hdmax)

# 速度调谐
hdmax = np.max(rnn0.v_tuning)
filename = data_name+'-' + 'Vtun_gc' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.v_tuning[GC_real[:64]],  filename,
                   folder_path_fig, hdmax)

filename = data_name+'-' + 'Vtun_hd' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.v_tuning[HD_real[:64]],  filename,
                   folder_path_fig, hdmax)

filename = data_name+'-' + 'Vtun_conj' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.v_tuning[Conj_cell[:25]],  filename,
                   folder_path_fig, hdmax)

filename = data_name+'-' + 'Vtun_none' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.v_tuning[None_real[:64]],  filename,
                   folder_path_fig, hdmax)

# HDV调谐

filename = data_name+'-' + 'HDV_tun_gc' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.HDV_tuning[GC_real[:64]],  filename,
                     folder_path_fig)

filename = data_name+'-' + 'HDV_tun_hd' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.HDV_tuning[HD_real[:64]],  filename,
                     folder_path_fig)

filename = data_name+'-' + 'HDV_tun_conj' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.HDV_tuning[Conj_cell[:25]],  filename,
                     folder_path_fig)

filename = data_name+'-' + 'HDV_tun_none' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.HDV_tuning[None_real[:64]],  filename,
                     folder_path_fig)
