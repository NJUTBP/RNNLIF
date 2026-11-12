# 用rnn_data中的放电图，调谐曲线。计算网格得分，hd得分，速度曲线的斜率。保存在data/scores
# %%
import numpy as np
import os
import importlib
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)
current_dir = os.path.dirname(os.path.abspath(__file__))
# 载入数据
data_name = '1epoch_166'
np.save('data_name.npy', data_name)
print(data_name)
folder_path = os.path.join(
    current_dir, '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)  # 数据为rnn0.rate_map，rnn0.hd_tuning
# rate_map,rate_count,hd_tuning,hd_count,v_tuning,v_count,HDV_tuning,HDV_count
# ,W_ih,W_hh,W_deco

scores_dir = os.path.join(current_dir, 'data', data_name, 'scores')
os.makedirs(scores_dir, exist_ok=True)
# %%
# 计算网格得分
grid_scores, grid_stats = func.getallGC(rnn0.rate_map)
np.save(os.path.join(scores_dir, 'grid_scores.npy'), grid_scores)
np.save(os.path.join(scores_dir, 'grid_stats.npy'), grid_stats)

hd_scores, hd_stats = func.getallHD(rnn0.hd_tuning)
np.save(os.path.join(scores_dir, 'hd_scores.npy'), hd_scores)
np.save(os.path.join(scores_dir, 'hd_stats.npy'), hd_stats)

v_slops, v_stats = func.getallV_slop(rnn0.v_tuning)
np.save(os.path.join(scores_dir, 'v_slops.npy'), v_slops)
np.save(os.path.join(scores_dir, 'v_stats.npy'), v_stats)
# %%#空间放电稀疏系数
