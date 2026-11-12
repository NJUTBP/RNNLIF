# -*- coding: utf-8 -*-

# 用训练好的模型，跑随机行走，看单元的空间-hd-sud调谐
import numpy as np
import torch
import os
from matplotlib import pyplot as plt
from utils import generate_run_ID
from place_cells import PlaceCells
from trajectory_generator import TrajectoryGenerator
from model import RNN  # 请确保导入正确的模型类
from visualize2 import save_ratemaps
from visualize2 import compute_ratemaps
import visualize2
# 创建配置选项


class Options:
    def __init__(self):  # 512*32
        self.save_dir = 'models/'
        self.n_epochs = 500
        self.n_steps = 200
        self.batch_size = 100
        self.sequence_length = 20
        self.learning_rate = 2*1e-4
        self.Np = 512
        self.Ng = 1024
        self.place_cell_rf = 0.12
        self.surround_scale = 2
        self.RNN_type = 'RNN'
        self.activation = 'relu'
        self.weight_decay = 2e-5
        self.DoG = True
        self.periodic = False
        self.box_width = 2.2
        self.box_height = 2.2
        self.n = 1
        self.device = 'cpu'
        # self.device = 'cuda' if torch.cuda.is_available() else 'cpu'


options = Options()
options.run_ID = generate_run_ID(options)

print(f'Using device: {options.device}')

# 创建PlaceCells对象
place_cells = PlaceCells(options)

# 创建模型对象

current_dir = os.path.dirname(os.path.abspath(__file__))
model = RNN(options, place_cells)
modelname = '12epoch299'  # 修改文件########################################
model.load_state_dict(torch.load(current_dir+'\\'+modelname+'.pth'))

# 创建轨迹生成器对象

trajectory_generator = TrajectoryGenerator(options, place_cells)

n_avg = 100  # 100
activations, counts, _ = save_ratemaps(
    model, trajectory_generator, options, step=20, res=50, n_avg=n_avg)
current_dir = os.path.dirname(os.path.abspath(__file__))
save_dir = os.path.join(current_dir, 'rnn_data', modelname)
# save_dir = 'your_save_directory'  # 根据实际目录修改
# os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, 'rate_maps.npy'), activations)
np.save(os.path.join(save_dir, 'rate_counts.npy'), counts)
print(counts[0])

hdtuning, hdcount, vtuning, vcount = visualize2.HDtuningandv(
    model, trajectory_generator, options, bins=int(360/15), n_avg=n_avg, Ng=options.Ng, idxs=None)
np.save(os.path.join(save_dir, 'hdtuning.npy'), hdtuning)
np.save(os.path.join(save_dir, 'hdcount.npy'), hdcount)
np.save(os.path.join(save_dir, 'vtuning.npy'), vtuning)
np.save(os.path.join(save_dir, 'vcount.npy'), vcount)
print(hdcount, vcount)
# visualize2.plot_tuning_curves(hdtuning, save_dir)#画图
# visualize2.plot_tuning_curves(vtuning, save_dir, filename='vall')


HDV, HDVcount = visualize2.HDVall(model, trajectory_generator, options, bins=int(
    360/15), n_avg=n_avg, Ng=options.Ng, idxs=None)
np.save(os.path.join(save_dir, 'HDV.npy'), HDV)
np.save(os.path.join(save_dir, 'HDVcount.npy'), HDVcount)
# visualize2.plot_HDV(HDV, save_dir)
print(HDVcount)
