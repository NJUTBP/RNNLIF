# %%
import os
import numpy as np
import sys
import importlib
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

data_name = '1epoch_166'
# os.path.join(phases_dir, 'spc_valid.npy')
# np.save(os.path.join('Plot', 'data_name.npy'), data_name)
np.save('data_name.npy', data_name)
print(data_name)
folder_path_fig = os.path.join(
    current_dir, '..', "figures", data_name, '0RNN')  # 保存位置
if not os.path.exists(folder_path_fig):
    os.makedirs(folder_path_fig, exist_ok=True)

# 载入数据
folder_path = os.path.join(
    current_dir, '..', '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)  # rnn全部数据
# %%
# 随机选取几个RNN单元，看空间、HD、头朝向
filename = data_name+'-' + 'ratemap' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.rate_map[::4][:64],  filename, folder_path_fig)

# %%
hdmax = np.max(rnn0.hd_tuning[::4][:64])
filename = data_name+'-' + 'HDtuning' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.hd_tuning[::4][:64],  filename,
                   folder_path_fig, hdmax)
vmax = np.max(rnn0.v_tuning[::4][:64])
filename = data_name+'-' + 'Vtuning' + ".png"  # 如 "J
f_plot.drawHD_save(rnn0.v_tuning[::4][:64],  filename,
                   folder_path_fig, hdmax)
# %%
filename = data_name+'-' + 'HDV' + ".png"  # 如 "J
f_plot.drawmany_save(rnn0.HDV_tuning[::4][:64],  filename, folder_path_fig)

# %%
