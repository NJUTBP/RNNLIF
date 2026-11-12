import numpy as np

# 生成轨迹，防止碰到墙。遇到边界时，转向也慢慢的


def avoid_wall(position, hd, box_width, box_height, border_region=0.03):
    '''
    Compute distance and angle to nearest wall
    '''
    # 0.03  # meters
    x = position[0]
    y = position[1]
    dists = [box_width / 2 - x, box_height / 2 -
             y, box_width / 2 + x, box_height / 2 + y]
    d_wall = np.min(dists)
    angles = np.arange(4) * np.pi / 2
    theta = angles[np.argmin(dists)]
    hd = np.mod(hd, 2 * np.pi)
    a_wall = hd - theta
    a_wall = np.mod(a_wall + np.pi, 2 * np.pi) - np.pi

    is_near_wall = (d_wall < border_region) * (np.abs(a_wall) < np.pi / 2)
    turn_angle = 0
    if is_near_wall:
        turn_angle = np.sign(a_wall) * (np.pi / 2 - np.abs(a_wall))
    return is_near_wall, turn_angle


def generate_trajectory(T, t_start=2, bins=20, x0=None, y0=None, box_width=1.5, box_height=1.5):  # 初始2秒速度为0
    '''Generate a random walk in a rectangular box'''
    samples = int(T*1000/bins)  # 60*50
    dt = bins/1000  # 更新单位0.02s
    # stdev rotation velocity (rads/sec)每秒转1（6.28）圈5.76*2##########(why)###############
    sigma = 6.28
    mu = 0  # turn angle bias
    border_region = 0.05  # 5厘米在边界附件
    # Initialize variables
    position = np.zeros([samples + 2, 2], dtype=np.float32)
    head_dir = np.zeros([samples + 2], dtype=np.float32)
    if x0 == None:
        position[0, 0] = np.random.uniform(-box_width / 2, box_width / 2)
    if y0 == None:
        position[0, 1] = np.random.uniform(-box_height / 2, box_height / 2)
    head_dir[0] = np.random.uniform(0, 2 * np.pi)
    velocity = np.zeros([samples + 2])
    # Generate sequence of random boosts and turns
    # 限制加速度大小，遇边界时也要保证加速度不能太大
    random_turn = np.random.normal(mu, sigma, samples + 1)  # 角速度

    acce = np.random.normal(0, 0.8/(1000/bins), samples + 1)  # 加速度范围实验50cm/s-2
    max_v = 0.4  # 最大速度为0.4m/s
    v0 = 0
#     v0=np.random.uniform(0,0.4)#速度范围
    v = v0 + np.cumsum(acce)
    quotients = v // max_v
    remainders = v % max_v
    random_vel = np.where(quotients % 2 == 0, remainders,
                          max_v - remainders)  # 速度裁剪为0到0.4(samples+1)
    turnT = 0
    angle_dic = 0
    for t in range(samples + 1):
        # Update velocity
        v = random_vel[t]
        turn_angle = 0
        # If in border region, turn and slow down如果转向得到新的turn_angle
        if turnT > 0:
            # 朝边界走降低速度
            if turnT > turnall/2:  # 遇墙开始减速
                #                 disv=np.min((np.random.uniform(1*0.8/(1000/bins),2*0.8/(1000/bins)),v/10))
                disv = np.min(
                    (np.random.uniform(2*0.8/(1000/bins), 3*0.8/(1000/bins)), v/10))
                v = v-disv
#                 print(turnT,disv,v)
                v = abs(v)
            turnT = turnT-1

#         if v<0.2 and t>50:#排除速度小于0的部分
#             v=v*0.5+0.1

        if turnT == 0:
            turn_angle0 = 0
            angle_dic = 0
            is_near_wall = 0
            is_near_wall, turn_angle0 = avoid_wall(
                position[t], head_dir[t], box_width, box_height, border_region)

#         if is_near_wall:
#             v*=0.25
        # Update turn angle
    # 把turn angle分成几步加上去，随机得到转向角速度，好几步额外有一个angle[不要突然转向]
        if is_near_wall == 1 and turnT == 0:
            turnac = np.random.uniform(2*sigma, 3*sigma)
            turnT = int(abs(turn_angle0/turnac*1000/bins))+1  # 计算转向要多久
            turnall = turnT
            angle_dic = turn_angle0/turnT
#             print('runWAL',turn_angle0)

        turn_angle = angle_dic
#         print('anglr',turn_angle,'0',turn_angle0,turnT)
        turn_angle += dt * random_turn[t]

        # Take a step
        velocity[t] = v
        update = velocity[t, None] * \
            np.stack([np.cos(head_dir[t]), np.sin(head_dir[t])]) * dt
        position[t + 1] = position[t] + update
#         print(head_dir[ t])
        # Rotate head direction
        head_dir[t + 1] = head_dir[t] + turn_angle
    # Periodic boundaries
#     if False:
#         position[:, 0] = np.mod(position[:, 0] + box_width / 2, box_width) - box_width / 2
#         position[ :, 1] = np.mod(position[:, 1] + box_height / 2, box_height) - box_height / 2
    head_dir = np.mod(head_dir + np.pi, 2 * np.pi) - np.pi  # Periodic variable

    traj = {}
    # Input variables
    traj['init_hd'] = head_dir[0, None]  # -3.1---3.14
    traj['init_x'] = position[1, 0, None]  # -1-1
    traj['init_y'] = position[1, 1, None]  # 0-0.04(0-2m/s)

    traj['ego_v'] = velocity[1:-1]  # 改成最大速度是40#0-
    ang_v = np.diff(head_dir, axis=-1)
#     traj['phi_x'], traj['phi_y'] = np.cos(ang_v)[ :-1], np.sin(ang_v)[:-1]
    # Target variables
    traj['target_hd'] = head_dir[1:-1]  # {2,3,}

    traj['target_x'] = position[2:, 0]
    traj['target_y'] = position[2:, 1]

    traj['ego_v'] = np.pad(traj['ego_v'], (int(
        t_start*1000/bins), 0), 'constant', constant_values=0)  # 补上开始运动前静止不动的情况
    traj['target_hd'] = np.pad(traj['target_hd'], (int(
        t_start*1000/bins), 0), 'constant', constant_values=head_dir[1])
    traj['target_x'] = np.pad(traj['target_x'], (int(
        t_start*1000/bins), 0), 'constant', constant_values=x0)
    traj['target_y'] = np.pad(traj['target_y'], (int(
        t_start*1000/bins), 0), 'constant', constant_values=y0)

    traj['ego_v'] = np.delete(
        traj['ego_v'], slice(-int(t_start*1000/bins), None))
    traj['target_hd'] = np.delete(
        traj['target_hd'], slice(-int(t_start*1000/bins), None))
    traj['target_x'] = np.delete(
        traj['target_x'], slice(-int(t_start*1000/bins), None))
    traj['target_y'] = np.delete(
        traj['target_y'], slice(-int(t_start*1000/bins), None))

#     print('ttttttttttt',np.shape(traj['init_x']),np.shape(traj['target_x']),np.shape(traj['ego_v']),np.shape(traj['target_hd']))
#     print(traj['target_x'],traj['target_y'],traj['ego_v'],traj['target_hd'])
    return traj

# 将轨迹变成stimulate的输入


def trajectory2sphd(T, dt, tra):  # 轨迹变成输入
    def wrap_to_pi(angles):
        """Wrap angles to the range [-pi, pi]."""
        return (angles + np.pi) % (2 * np.pi) - np.pi

    def adjust_angles_for_continuity(angles):
        """Adjust angles for continuity across the boundary."""
        wrapped_angles = wrap_to_pi(angles)
        # Find jumps larger than pi
        jumps = np.abs(np.diff(wrapped_angles)) > np.pi
        # Adjust the angles to ensure continuity
        for i, jump in enumerate(jumps):
            if jump:
                # Adjust the angle by adding or subtracting 2*pi
                correction = 2 * \
                    np.pi if wrapped_angles[i +
                                            1] < wrapped_angles[i] else -2 * np.pi
                wrapped_angles[i+1:] += correction
        return wrapped_angles

    def interpolate_angles(new_time, old_time, angles):
        """Interpolate angles to new time points, handling discontinuities."""
        # Adjust angles for continuity
        adjusted_angles = adjust_angles_for_continuity(angles)
        # Interpolate the adjusted angles
        interpolated_angles = np.interp(new_time, old_time, adjusted_angles)
        # Wrap the interpolated angles back to [-pi, pi]
        return wrap_to_pi(interpolated_angles)
#         return interpolated_angles
    n0 = np.shape(tra['ego_v'])[0]
    n = int(T*1000/dt)
    hd = np.zeros(n)
    # radx=np.cos(tra['target_hd'])
    # rady=np.sin(tra['target_hd'])
    old_time = np.linspace(0, T, n0)
    new_time = np.linspace(0, T, n)

#     radx_new = np.interp(new_time, old_time, radx)
#     rady_new = np.interp(new_time, old_time, rady)

#     hd=np.arctan2(rady_new, radx_new)
    sp = np.interp(new_time, old_time, tra['ego_v'])*100  # speed单位cm/s
    hd = interpolate_angles(new_time, old_time, tra['target_hd'])
    return sp, hd
