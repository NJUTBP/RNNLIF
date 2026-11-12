# 从训练好的模型中得到权重【pth-weight]
import os
import numpy as np
import torch.cuda

from utils import generate_run_ID
from place_cells import PlaceCells
from trajectory_generator import TrajectoryGenerator
from model import RNN
from trainer import Trainer

import argparse
import matplotlib.pyplot as plt

from visualize import save_ratemaps

parser = argparse.ArgumentParser()

parser = argparse.ArgumentParser()
parser.add_argument('--save_dir',
                    # default='/mnt/fs2/bsorsch/grid_cells/models/',
                    default='models/',
                    help='directory to save trained models')
parser.add_argument('--n_epochs',
                    default=100,
                    help='number of training epochs')
parser.add_argument('--n_steps',
                    default=200,
                    help='batches per epoch')
parser.add_argument('--batch_size',
                    default=100,
                    help='number of trajectories per batch')
parser.add_argument('--sequence_length',
                    default=20,
                    help='number of steps in trajectory')
parser.add_argument('--learning_rate',
                    default=2*1e-4,
                    help='gradient descent learning rate')
parser.add_argument('--Np',
                    default=512,
                    help='number of place cells')
parser.add_argument('--Ng',
                    default=1024,
                    help='number of grid cells')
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
                    default=2e-5,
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
                    default='cpu' if torch.cuda.is_available() else 'cpu',
                    help='device to use for training')
parser.add_argument('--n',
                    default=1,
                    )
options = parser.parse_args()
options.run_ID = generate_run_ID(options)

print(f'Using device: {options.device}')

place_cells = PlaceCells(options)
current_dir = os.path.dirname(os.path.abspath(__file__))
model = RNN(options, place_cells)
modelname = '12epoch299'
model.load_state_dict(torch.load(current_dir+'\\'+modelname+'.pth'))


for name in model.state_dict():
    print(name)
a2 = model.state_dict()['RNN.weight_ih_l0']
a3 = model.state_dict()['RNN.weight_hh_l0']
a4 = model.state_dict()['decoder.weight']
# a2 = model.state_dict()['RNN.rnn_cells.weight_ih']
# a3 = model.state_dict()['RNN.rnn_cells.weight_hh']
# a4 = model.state_dict()['decoder.weight']

save_dir = os.path.join(current_dir, 'rnn_data', modelname)
os.makedirs(save_dir, exist_ok=True)
np.save(os.path.join(save_dir, 'ih_v3.npy'), a2)
np.save(os.path.join(save_dir, 'hh_v3.npy'), a3)
np.save(os.path.join(save_dir, 'deco_v3.npy'), a4)
