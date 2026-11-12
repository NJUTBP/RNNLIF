# %%
import numpy as np
import torch.cuda
import os
from utils import generate_run_ID
from place_cells import PlaceCells
from trajectory_generator import TrajectoryGenerator
from model import RNN
import visualize2
from trainer import Trainer

import argparse
current_dir = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument('--save_dir',
                    # default='/mnt/fs2/bsorsch/grid_cells/models/',
                    # default='models/',
                    default=os.path.join(current_dir, 'models'),
                    help='directory to save trained models')
parser.add_argument('--n_epochs',
                    default=1,
                    help='number of training epochs')
parser.add_argument('--n_steps',
                    default=1,
                    help='batches per epoch')  # 100
parser.add_argument('--batch_size',  # 100
                    default=100,
                    help='number of trajectories per batch')  # 200
parser.add_argument('--sequence_length',  # 20
                    default=20,
                    help='number of steps in trajectory')
parser.add_argument('--learning_rate',
                    default=2e-4,  # 2e-4
                    help='gradient descent learning rate')
parser.add_argument('--Np',
                    default=512,
                    help='number of place cells')
parser.add_argument('--Ng',
                    default=2048,
                    help='number of grid cells')  # 2048
parser.add_argument('--place_cell_rf',
                    default=0.12,
                    help='width of place cell center tuning curve (m)')
parser.add_argument('--surround_scale',
                    default=2,
                    help='if DoG, ratio of sigma2^2 to sigma1^2')
parser.add_argument('--RNN_type',
                    default='RNN',
                    help='RNN or LSTM')
parser.add_argument('--activation',
                    default='relu',
                    help='recurrent nonlinearity')
parser.add_argument('--weight_decay',
                    default=2e-5,  # 2e-5
                    help='strength of weight decay on recurrent weights')
parser.add_argument('--DoG',
                    default=True,
                    help='use difference of gaussians tuning curves')
parser.add_argument('--periodic',
                    default=False,
                    help='trajectories with periodic boundary conditions')
parser.add_argument('--box_width',
                    default=2.2,
                    help='width of training environment')
parser.add_argument('--box_height',
                    default=2.2,
                    help='height of training environment')
parser.add_argument('--device',
                    default='cuda' if torch.cuda.is_available() else 'cpu',
                    help='device to use for training')
parser.add_argument('--n',
                    default=99,
                    )
options = parser.parse_args()
# options.run_ID = generate_run_ID(options)


# for i in [4]:  # [0,1,2,3,4]
#     # for i in [128,256,384,512]:
#     # for i in [1e-4,2e-4]:
#     for j in [0]:
#         # for j in [1e-5,2e-5,4e-5]:
#         options.n = i
# options.batch_size=i
# options.sequence_length=i
# options.learning_rate=i
# options.weight_decay=j

options.run_ID = generate_run_ID(options)
print(f'Using device: {options.device}')
place_cells = PlaceCells(options)
model = RNN(options, place_cells)
# Put model on GPU if using GPU
model = model.to(options.device)
trajectory_generator = TrajectoryGenerator(options, place_cells)
pos_all, v_all, hd_all = visualize2.get_tra(
    model, trajectory_generator, options, t=1)
# 将所有张量移动到CPU，并转换为NumPy数组


pos_all_cpu = [pos.cpu().numpy() for pos in pos_all]
# v_all_cpu = [to_numpy_cpu(v) for v in v_all]
# hd_all_cpu = [to_numpy_cpu(hd) for hd in hd_all]
print('99999', type(pos_all), type(v_all), type(hd_all))
print('8888', type(pos_all[0]), type(v_all[0]),
      type(hd_all[0]), type(pos_all_cpu[0]))
# print(np.shape(v_all), np.shape(pos_all))
current_dir = os.path.dirname(os.path.abspath(__file__))
save_dir = os.path.join(current_dir, 'rnn_data')
np.save(os.path.join(save_dir, 'pos_all_cpu.npy'), pos_all_cpu)
np.save(os.path.join(save_dir, 'v_all.npy'), v_all)
np.save(os.path.join(save_dir, 'hd_all.npy'), hd_all)

# %%
# trainer = Trainer(options, model, trajectory_generator)
# # Train
# trainer.train(n_epochs=options.n_epochs, n_steps=options.n_steps)

# %%
