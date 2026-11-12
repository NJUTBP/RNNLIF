# -*- coding: utf-8 -*-
import numpy as np
import torch
import os
from matplotlib import pyplot as plt
from utils import generate_run_ID
from place_cells import PlaceCells
from trajectory_generator4 import TrajectoryGenerator
from model import RNN  # 请确保导入正确的模型类
# from visualize2 import save_ratemaps
# from visualize2 import compute_ratemaps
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
        self.Ng = 2048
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
modelname = '11epoch_179'
model.load_state_dict(torch.load(current_dir+'\\'+modelname+'.pth'))

# 创建轨迹生成器对象

trajectory_generator = TrajectoryGenerator(options, place_cells)


save_dir = os.path.join(current_dir, 'rnn_data', modelname)
os.makedirs(save_dir, exist_ok=True)

firing_rate, v_inputs, init_inputs = visualize2.get_rate(
    model, trajectory_generator, options, t=1)
np.save(os.path.join(save_dir, 'firing_rate.npy'), firing_rate)
np.save(os.path.join(save_dir, 'v_inputs.npy'), v_inputs)
np.save(os.path.join(save_dir, 'init_inputs.npy'), init_inputs)
