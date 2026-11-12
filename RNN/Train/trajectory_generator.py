# -*- coding: utf-8 -*-
import torch
import os
import numpy as np


class TrajectoryGenerator(object):

    def __init__(self, options, place_cells):
        self.options = options
        self.place_cells = place_cells

    def avoid_wall(self, position, hd, box_width, box_height):
        '''
        Compute distance and angle to nearest wall
        '''
        x = position[:, 0]
        y = position[:, 1]
        dists = [box_width / 2 - x, box_height / 2 -
                 y, box_width / 2 + x, box_height / 2 + y]
        d_wall = np.min(dists, axis=0)
        angles = np.arange(4) * np.pi / 2
        theta = angles[np.argmin(dists, axis=0)]
        hd = np.mod(hd, 2 * np.pi)
        a_wall = hd - theta
        a_wall = np.mod(a_wall + np.pi, 2 * np.pi) - np.pi

        is_near_wall = (d_wall < self.border_region) * \
            (np.abs(a_wall) < np.pi / 2)
        turn_angle = np.zeros_like(hd)
        turn_angle[is_near_wall] = np.sign(
            a_wall[is_near_wall]) * (np.pi / 2 - np.abs(a_wall[is_near_wall]))

        return is_near_wall, turn_angle

    def generate_trajectory(self, box_width, box_height, batch_size):
        '''Generate a random walk in a rectangular box'''
        samples = self.options.sequence_length
        dt = 0.02  # time step increment (seconds)
        # sigma = 5.76 * 2  # stdev rotation velocity (rads/sec)##00
        sigma = 4*np.pi
        # sigma = 1.05*50  # stdev rotation velocity (rads/sec)pi/3
        # b = 0.13 * 2 * np.pi  # forward velocity rayleigh dist scale (m/sec)
        # b=0.8
        # mu = 0  # turn angle bias
        self.border_region = 0.03  # meters

        # Initialize variables
        position = np.zeros([batch_size, samples + 2, 2])
        head_dir = np.zeros([batch_size, samples + 2])
        position[:, 0,
                 0] = np.random.uniform(-box_width / 2, box_width / 2, batch_size)
        position[:, 0,
                 1] = np.random.uniform(-box_height / 2, box_height / 2, batch_size)
        head_dir[:, 0] = np.random.uniform(0, 2 * np.pi, batch_size)
        velocity = np.zeros([batch_size, samples + 2])

        # Generate sequence of random boosts and turns
        random_turn = np.random.normal(0, sigma, [batch_size, samples + 1])

        # random_vel = np.random.rayleigh(b, [batch_size, samples + 1])
        random_vel = np.random.uniform(0, 2, [batch_size, samples + 1])

        # acce=np.random.normal(0,0.4,(batch_size,samples + 1))#00
        # acce=np.random.normal(0,0.67,(batch_size,samples + 1))#00#2/3
        # v0=np.random.uniform(0,2,batch_size)
        # v = v0[:, None] + np.cumsum(acce, axis=1)
        # quotients = v // 2
        # remainders = v % 2
        # random_vel = np.where(quotients % 2 == 0, remainders, 2 - remainders)

        for t in range(samples + 1):
            # Update velocity
            v = random_vel[:, t]
            turn_angle = np.zeros(batch_size)

            if not self.options.periodic:
                # If in border region, turn and slow down
                is_near_wall, turn_angle = self.avoid_wall(
                    position[:, t], head_dir[:, t], box_width, box_height)
                v[is_near_wall] *= 1

            # Update turn angle
            turn_angle += dt * random_turn[:, t]

            # Take a step
            velocity[:, t] = v * dt
            update = velocity[:, t, None] * \
                np.stack([np.cos(head_dir[:, t]),
                         np.sin(head_dir[:, t])], axis=-1)
            position[:, t + 1] = position[:, t] + update

            # Rotate head direction
            head_dir[:, t + 1] = head_dir[:, t] + turn_angle

        # Periodic boundaries
        if self.options.periodic:
            position[:, :, 0] = np.mod(
                position[:, :, 0] + box_width / 2, box_width) - box_width / 2
            position[:, :, 1] = np.mod(
                position[:, :, 1] + box_height / 2, box_height) - box_height / 2

        head_dir = np.mod(head_dir + np.pi, 2 * np.pi) - \
            np.pi  # Periodic variable

        traj = {}
        # Input variables
        traj['init_hd'] = head_dir[:, 0, None]  # -3.1---3.14
        traj['init_x'] = position[:, 1, 0, None]  # 0-2.2
        traj['init_y'] = position[:, 1, 1, None]  # 0-0.04(0-2m/s)

        traj['ego_v'] = velocity[:, 1:-1]  # 0-
        ang_v = np.diff(head_dir, axis=-1)
        traj['phi_x'], traj['phi_y'] = np.cos(
            ang_v)[:, :-1], np.sin(ang_v)[:, :-1]

        # Target variables
        traj['target_hd'] = head_dir[:, 1:-1]  # {2,32}
        traj['target_x'] = position[:, 2:, 0]
        traj['target_y'] = position[:, 2:, 1]

        return traj

    def get_generator(self, batch_size=None, box_width=None, box_height=None):
        '''
        Returns a generator that yields batches of trajectories
        '''
        if not batch_size:
            batch_size = self.options.batch_size
        if not box_width:
            box_width = self.options.box_width
        if not box_height:
            box_height = self.options.box_height

        while True:
            traj = self.generate_trajectory(box_width, box_height, batch_size)

            # v = np.stack([traj['ego_v'] * np.cos(traj['target_hd']),
            #               traj['ego_v'] * np.sin(traj['target_hd'])], axis=-1)
            # v = np.stack([traj['ego_v']/0.04,  # 标准设置
            #               np.cos(traj['target_hd'])/2,
            #               np.sin(traj['target_hd'])/2], axis=-1)  # 速度从0到1，sinhd从-0.5到0.5

            # [100,20]batchsize_seqence lenth
            # 16个细胞的头朝向偏好

            # preferred_directions = np.linspace(-180, 180, 16, endpoint=False)
            # preferred_directions_rad = np.radians(preferred_directions)
            # diff = np.abs(traj['target_hd']
            #               [..., np.newaxis] - preferred_directions_rad)
            # diff = np.minimum(diff, 2 * np.pi - diff)
            # firing_rates = np.exp(-diff**2 / (2 * (60/180*np.pi) ** 2))
            # inputv = traj['ego_v'] / 0.08+0.5
            # inputv_expanded = np.expand_dims(inputv, axis=-1)  # 形状变为【100,20,1】
            # background = np.ones_like(inputv_expanded)
            # v = np.concatenate(
            #     [background, inputv_expanded, firing_rates], axis=-1)

            # print('preferred_directions_rad', np.min(preferred_directions_rad), np.max(
            #     preferred_directions_rad), np.mean(preferred_directions_rad))
            # print('traj[]', np.min(traj['target_hd']), np.max(
            #     traj['target_hd']), np.mean(traj['target_hd']))
            # print('diff_sq', np.min(diff_sq), np.max(
            #     diff_sq), np.mean(diff_sq))
            # print(np.min(firing_rates), np.max(
            #     firing_rates), np.mean(firing_rates))
            v = np.stack([traj['ego_v'] / 0.04,
                          np.cos(traj['target_hd'])/2,
                          np.sin(traj['target_hd'])/2], axis=-1)  # v=0-1.5

            # print(np.shape(np.cos(traj['target_hd'])))
            # print(np.shape(v))  # [100,20,3]
            v = torch.tensor(v, dtype=torch.float32).transpose(0, 1)
            # v_cell = vxy2cell(v) ##[20,200,2]

            pos = np.stack([traj['target_x'], traj['target_y']], axis=-1)
            pos = torch.tensor(pos, dtype=torch.float32).transpose(0, 1)
            # Put on GPU if GPU is available
            pos = pos.to(self.options.device)
            place_outputs = self.place_cells.get_activation(pos)

            init_pos = np.stack([traj['init_x'], traj['init_y']], axis=-1)
            init_pos = torch.tensor(init_pos, dtype=torch.float32)
            init_pos = init_pos.to(self.options.device)
            init_actv = self.place_cells.get_activation(init_pos).squeeze()
            v = v.to(self.options.device)
            # v_cell = torch.FloatTensor(v_cell)
            # v = v_cell.to(self.options.device)

            inputs = (v, init_actv)

            yield (inputs, place_outputs, pos)

    def get_test_batch(self, batch_size=None, box_width=None, box_height=None):
        ''' For testing performance, returns a batch of smample trajectories'''
        if not batch_size:
            batch_size = self.options.batch_size
        if not box_width:
            box_width = self.options.box_width
        if not box_height:
            box_height = self.options.box_height

        traj = self.generate_trajectory(box_width, box_height, batch_size)

        # v = np.stack([traj['ego_v'] * np.cos(traj['target_hd']),#OLD
        #               traj['ego_v'] * np.sin(traj['target_hd'])], axis=-1)
        # v = np.stack([traj['ego_v'] / 0.04,#标准设置
        #               np.cos(traj['target_hd'])/2,
        #               np.sin(traj['target_hd'])/2], axis=-1)  # v=0-1.5
        # preferred_directions = np.linspace(-180, 180, 16, endpoint=False)
        # preferred_directions_rad = np.radians(preferred_directions)
        # diff = np.abs(traj['target_hd']
        #               [..., np.newaxis] - preferred_directions_rad)
        # diff = np.minimum(diff, 2 * np.pi - diff)
        # firing_rates = np.exp(-diff**2 / (2 * (60/180*np.pi) ** 2))
        # inputv = traj['ego_v'] / 0.08+0.5
        # inputv_expanded = np.expand_dims(inputv, axis=-1)  # 形状变为【100,20,1】
        # background = np.ones_like(inputv_expanded)
        # v = np.concatenate(
        #     [background, inputv_expanded, firing_rates], axis=-1)

        v = np.stack([traj['ego_v'] / 0.04,
                      np.cos(traj['target_hd'])/2,
                      np.sin(traj['target_hd'])/2], axis=-1)  # v=0-1.5
        v = torch.tensor(v, dtype=torch.float32).transpose(0, 1)
        # v_cell = vxy2cell(v)

        pos = np.stack([traj['target_x'], traj['target_y']], axis=-1)
        pos = torch.tensor(pos, dtype=torch.float32).transpose(0, 1)
        pos = pos.to(self.options.device)
        # place_outputs = self.place_cells.get_activation(pos)

        init_pos = np.stack([traj['init_x'], traj['init_y']], axis=-1)
        init_pos = torch.tensor(init_pos, dtype=torch.float32)
        init_pos = init_pos.to(self.options.device)
        init_actv = self.place_cells.get_activation(init_pos).squeeze()

        v = v.to(self.options.device)
        # v_cell = torch.FloatTensor(v_cell)
        # v = v_cell.to(self.options.device)
        inputs = (v, init_actv)

        return (inputs, pos, traj['ego_v'], traj['target_hd'])
