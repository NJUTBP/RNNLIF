# %%
# 安装=numpy,matplotlib,scipy,joblib,scikit-image,opencv,#cupy#numba【conda install -c conda-forge opencv】
# 不用安装concurrent,futures,copy,os
from numba import njit
import importlib
import numpy as np
import analyse
importlib.reload(analyse)
# from scipy.linalg.blas import dgemm  # 双精度矩阵乘法
# {目标：3个函数，包含模型的全部。【para,weight,lif_stimulate]}
# 【噪声大小】：使神经元膜电位有2mV的标准差【来自Feedback Inhibition Enables】
# 门控时间积分ampa：nmda=1:2
# AMPA突触通常为 0.5-2 nS（单突触输入）。
# NMDA突通常为 0.1-0.5 nS（单突触输入）。
# {一、设置参数}
# 一部分参数变成全局参数，一部分在sti函数开头定义


def G_pars(**kwargs):  # E神经元3072个，I神经元
    pars = {'J_EE': 0.6, 'sigm_E': 9, 'J_conj': 0.5, 'sigm_conjout': 9, 'l_shift': 8, 'dt': 0.2,
            'Nx': 32, 'Ny': 32, 'NIx': 16, 'NIy': 16, 'paraV': 0.8, 'c_GC2CONJ': 2, 'NM2AM0': 0.4,
            'GC2CONJout': 3.5, 'gGC2E_NM': 0.2, 'gE2I_NM': 0.2, 'c_I2GC': 2.2, 'gIE_GA': 0.3, 'gII_GA': 0.1,
            'Cm_E': 500, 'gl_E': 25, 'tau_E': 2, 'Cm_I': 200, 'gl_I': 20, 'tau_I': 1,
            'N_HD': 16, 'VL': -70, 'Vth': -50, 'Vreset': -60, 'VE': 0, 'VI': -70,
            'sigm_HD2CONJ': 60/180*np.pi, 'IHDmax': 180, 'pre_belen': 1.1, 'pre_shift': 0.2, 'pre_add': 0.1,
            'tau_noise': 2, 'tau_NM': 100, 'alpha_NM': 0.5, 'tau_NMx': 2, 'tau_GA': 10, 'tau_AM': 2,
            'dt_bin': 20, 't_recbin0': 5, 'gGC2GC_NM': 0, 'IGC0': 700, 'Iconj0': 340, 'Ii0': 300,
            'N_run': 0, 'is_GC2GC': True, 'position_isZ': False, 'randxy0': False, 'HDisrand': False,
            'eta_noise_I': 70, 'eta_noise_E': 120, 'W_noise_ratio': 0, 'speed_noise': 0,
            'place_in': False, 'I_place': 100, 'sigm_Ip': 9, 'time_Ip': 100, 'distime': int(10*1000)}
# 10秒加100ms的place输入，电流100mA,
# 【权重连接参数】：c_GC2CONJ：GC对conj的兴奋更强。#NM2AM0：AMPA突触强度相对于NMDA-gGC2E_NM
# GC2CONJout：conj对外的兴奋强度，相对于标准gGC2E_NM#c_IGC：I对GC的抑制性连接更大。
# 【结构鲁棒性参数：】
# is_GC2GC：GC对GC有连接。
# position_isZ：细胞按照正方形排布在菱形神经片上
# W_noise_ratio，speed_noise：权重、速度输入连接的噪声
# randxy0:初始bump位置随机。HDisrand：conj的HD分布随机
# 【模拟记录参数：】
# dt_bin = 20  # 10ms记录放电时间间隔的时间20ms（1秒50个数据）
# t_recbin0 = 5  # ms[函数内记录电流的间隔]
# 开始的参数：NM2AM0=0.3，'eta_noise_I': 12*2, 'eta_noise_E': 22*1.5,'pre_belen': 1.08
    # 根据外界的输入，更新参数
    for k in kwargs:
        pars[k] = kwargs[k]
    # 如果神经元位置按正方形排布
    if pars['position_isZ'] == True:
        print('cell position is square')
        pars['Ny'] = 28
        pars['NIy'] = 14
    pars['gGC2E_NM'] = pars['gGC2E_NM']/(pars['Nx']*pars['Ny']/32/28)
    pars['gE2I_NM'] = pars['gE2I_NM']/(pars['Nx']*pars['Ny']/32/28)
    pars['gIE_GA'] = pars['gIE_GA']/(pars['NIx']*pars['NIy']/16/14)
    # GC对GC有连接
    if pars['is_GC2GC'] == True:
        pars['gGC2GC_NM'] = pars['gGC2E_NM']
    else:
        print('GC not connect GC')
    print('dt:', pars['dt'], pars['Ny'], 'place_in', pars['HDisrand'], 'HD:', pars['HDisrand'], 'xyrnad:', pars['randxy0'], '\n', 'W:', pars['W_noise_ratio'],
          'speed:', pars['speed_noise'], 'E_noi', pars['eta_noise_E'])
    return pars


# {二、生成权重-HD[输入-参数，输出-权重和hd方向]}
# %%
# 1.检查神经元位置get_points_ij。2.hd\shift方向
def get_points_ij(pars, Nx, Ny):
    # 生成细胞的位置【32,32，2】
    if pars['position_isZ'] == True:
        points_ij = np.array([[[i, j] for j in range(Ny)]
                              for i in range(Nx)])
        first_i = np.ceil(
            (np.linspace(0, Ny-1, Ny)/np.sqrt(3))).astype(int)
        i_increment_matrix = np.tile(first_i, (Nx, 1))
        points_ij[:, :, 0] += i_increment_matrix

    else:
        points_ij = np.array([[[i+j/2, j/2*np.sqrt(3)]
                               for j in range(Ny)] for i in range(Nx)])
    return points_ij
    # conj目标的位置.仅仅生成位置，与get_points_ij类似。
    # 之后由dis2obj_parallelogram考虑循环边界


def position_GC2I(pars, theta_GCpre):  # 加上偏移的位置
    Nx = pars['Nx']
    Ny = pars['Ny']
    pos_GC2 = np.zeros((Nx, Ny, 2))
    points_parallelogram = get_points_ij(pars, Nx, Ny)
    shift_allGC = np.zeros((Nx, Ny, 2))
    theta_pre_rad = np.radians(theta_GCpre)
    shift_allGC[:, :, 0] = np.cos(theta_pre_rad)*pars['l_shift']
    shift_allGC[:, :, 1] = np.sin(theta_pre_rad)*pars['l_shift']
    pos_GC2 = points_parallelogram+shift_allGC
    return pos_GC2


def dis2obj_parallelogram(pars, x0, y0):
    Nx = pars['Nx']
    Ny = pars['Ny']
    # 给定网格细胞目标位置，得到其他所有点到它的最小距离#输出【n,n】
    min_distances = np.zeros((Nx, Ny))
    if pars['position_isZ'] == True:
        R_ny = Ny
    else:
        R_ny = Nx*np.sqrt(3)/2
    points = np.array([[x0, y0], [x0+Nx/2, y0+R_ny], [x0-Nx/2, y0-R_ny], [x0+Nx, y0], [x0+Nx+Nx/2, y0+R_ny], [x0+Nx-Nx/2, y0-R_ny],
                       [x0-Nx, y0], [x0-Nx+Nx/2, y0+R_ny], [x0-Nx-Nx/2, y0-R_ny]], dtype=float)  # 扩展目标点到9个点
    points_ij = get_points_ij(pars, Nx, Ny)
    distances = np.sqrt(
        np.sum((points_ij[..., np.newaxis, :] - points) ** 2, axis=-1))
    min_distances = np.min(distances, axis=-1)
    return min_distances


def get_M16(Nx, Ny):  # 安排hd的矩阵，分配16个方向
    arr16 = np.array([[14, 10, 13, 9], [2, 6, 1, 5], [
        0, 12, 15, 11], [4, 8, 3, 7]])  # 分配16个方向
    # arr16=np.array([[11,6,13,0],[14,3,8,5],[1,12,7,10],[4,9,2,15]])#正交拉丁
    M16 = np.zeros((Nx, Ny))  # 为4*4方块分配偏好方向
    for i in range(Nx):
        for j in range(Ny):
            M16[i, j] = arr16[int(i % 4), int(j % 4)]
    M16 = M16.astype(int)
    return M16


def getHDandshift(pars):
    Nx = pars['Nx']
    Ny = pars['Ny']
    # 生成方向
    if pars['HDisrand'] == True:  # 1/4随机方向
        np.random.seed(0)
        HD_conj = np.zeros((Nx, Ny))
        HD_conj[::2, ::2] = np.random.uniform(0, 360, (Nx//2, Ny//2))  # s
        HD_conj[1::2, 1::2] = HD_conj[::2, ::2]+180  # s
        HD_conj[::2, 1::2] = HD_conj[::2, ::2]+90
        HD_conj[1::2, ::2] = HD_conj[::2, ::2]+270
        HD_conj = HD_conj % 360
        shift_conj = HD_conj  # hd方向与shift方向相同
        np.random.seed(1)
        HD_conj_neg = np.zeros((Nx, Ny))
        HD_conj_neg[::2, ::2] = np.random.uniform(
            0, 360, (Nx//2, Ny//2))  # neg接受到的hd方向
        HD_conj_neg[1::2, 1::2] = HD_conj_neg[::2, ::2]+180  # s
        HD_conj_neg[::2, 1::2] = HD_conj_neg[::2, ::2]+90
        HD_conj_neg[1::2, ::2] = HD_conj_neg[::2, ::2]+270
        HD_conj_neg = HD_conj_neg % 360
        shift_conj_neg = (HD_conj_neg+180) % 360  # neg的shift方向不同
        np.random.seed(None)
        print('HD is 1/4 random')
    else:
        M16 = get_M16(Nx, Ny)
        N_HD = pars['N_HD']  # 16个方向
        M16 = np.copy(M16)  # 创建 M16 的独立副本
        pretheta_all0 = np.linspace(0, 360-360/N_HD, N_HD)  # 弄出0-360的各个方向
        HD_conj = np.copy(pretheta_all0[M16])  # 头朝向方向
        HD_conj_neg = np.copy(HD_conj)

        shift_conj = np.copy(HD_conj)
        shift_conj_neg = (HD_conj+180) % 360
    return shift_conj, shift_conj_neg, HD_conj, HD_conj_neg

# 得到conj的偏好方向以及4个权重


def GET4W(pars):
    Nx = pars['Nx']
    Ny = pars['Ny']
    shift_conj, shift_conj_neg, HD_conj, HD_conj_neg = getHDandshift(pars)
    WCONJpout = np.zeros((Nx, Ny, Nx, Ny))  # 4个权重
    WCONJnout = np.zeros((Nx, Ny, Nx, Ny))
    WGCout = np.zeros((Nx, Ny, Nx, Ny))  # GC对GC
    WGC2conj = np.zeros((Nx, Ny, Nx, Ny))  # conj对conj
    # threshold = Nx*2
    pos_CONJp = position_GC2I(pars, shift_conj)  # 在大图中的位置【30,26】
    for i in range(Nx):
        for j in range(Ny):
            disnow = dis2obj_parallelogram(pars,
                                           pos_CONJp[i, j, 0], pos_CONJp[i, j, 1])
            exp_term = np.exp(-(disnow**2) /
                              (2 * (pars['sigm_conjout'] / 2)**2))
            WCONJpout[i, j, :, :] = pars['J_conj'] + exp_term  # +plusW
    WCONJpout = Nx*Ny*WCONJpout/np.sum(WCONJpout[0, 0])  # 归一化
    pos_CONJn = position_GC2I(pars, shift_conj_neg)  # 在大图中的位置【30,26】
    for i in range(Nx):
        for j in range(Ny):
            disnow = dis2obj_parallelogram(pars,
                                           pos_CONJn[i, j, 0], pos_CONJn[i, j, 1])
            exp_term = np.exp(-(disnow**2) /
                              (2 * (pars['sigm_conjout'] / 2)**2))
            WCONJnout[i, j, :, :] = pars['J_conj']+exp_term  # +plusW
    WCONJnout = Nx*Ny*WCONJnout/np.sum(WCONJnout[0, 0])

    pos_GC = get_points_ij(pars, Nx, Ny)
    for i in range(Nx):
        for j in range(Ny):
            disnow = dis2obj_parallelogram(pars,
                                           pos_GC[i, j, 0], pos_GC[i, j, 1])
            exp_term = np.exp(-(disnow**2) / (2 * (pars['sigm_E'] / 2)**2))
            # threshold距离内部按照exp计算权重，其他地方加上plusW
            # exp_term = np.where(
            #     disnow > threshold, 0, np.exp(-(disnow**2) / (2 * (pars['sigm_E'] / 2)**2)))
            # positive_elements = [
            #     num for row in exp_term for num in row if num > 0]
            # plusW = np.where(disnow <= threshold, 0, np.min(positive_elements))
            WGCout[i, j, :, :] = pars['J_EE']+exp_term  # + plusW

            exp_term2 = np.exp(-(disnow**2) /
                               (2 * (pars['sigm_conjout'] / 2)**2))
            WGC2conj[i, j, :, :] = pars['J_conj']+exp_term2  # +plusW2
    WGCout = Nx*Ny*WGCout/np.sum(WGCout[0, 0])
    WGC2conj = Nx*Ny*WGC2conj/np.sum(WGC2conj[0, 0])
    # 添加噪声
    np.random.seed(0)
    WCONJpout += np.random.normal(loc=0,
                                  scale=np.abs(WCONJpout) * pars['W_noise_ratio'])
    WCONJnout += np.random.normal(loc=0,
                                  scale=np.abs(WCONJnout) * pars['W_noise_ratio'])
    WGCout += np.random.normal(loc=0, scale=np.abs(WGCout)
                               * pars['W_noise_ratio'])
    WGC2conj += np.random.normal(loc=0,
                                 scale=np.abs(WGC2conj) * pars['W_noise_ratio'])
    np.random.seed(None)

    # return np.stack((HD_conj, HD_conj_neg), axis=0), WGCout, WGC2conj, WCONJpout, WCONJnout
    return np.stack((HD_conj, HD_conj_neg), axis=0), np.stack((WGCout, WGC2conj, WCONJpout, WCONJnout), axis=0)

# {三、LIF模拟函数}

# def getI_HD16(IHDmax, sigm_HD2CONJ, N_HD, hd, M16):  # 给定方向（弧度制）得3*Nx*Ny的数列
#     # 得到16个方向上的电流
#     # N_HD = pars['N_HD']
#     # 与目标角度的差距(0-2pi)-hd-0-2pi)
#     dHD16 = abs(2*np.pi*(np.linspace(0, N_HD-1, N_HD)/N_HD)-hd)
#     dHD16 = dHD16*(dHD16 <= np.pi)+(2*np.pi-dHD16)*(dHD16 > np.pi)
#     I16 = IHDmax*np.exp(-dHD16**2/(2*sigm_HD2CONJ**2))
#     I_HD32_32 = I16[M16]
#     return I_HD32_32, I16


def hd2I(dHD, IHDmax, sigm_HD2CONJ):
    return IHDmax*np.exp(-dHD**2/(2*sigm_HD2CONJ**2))


def getI_HD360(IHDmax, sigm_HD2CONJ, hd, HD_pre):  # 随机角度给定方向（弧度制）得3*Nx*Ny的数列
    dHD = abs(np.radians(HD_pre % 360)-hd)  # 与目标角度的差距(0-2pi)-hd-0-2pi)
    dHD = dHD*(dHD <= np.pi)+(2*np.pi-dHD)*(dHD > np.pi)  # 变到0-180
    # 求出此时32*32个单元接收的hd电流
    I_HD32_32 = hd2I(dHD, IHDmax, sigm_HD2CONJ)
    return I_HD32_32


# @jit(nopython=True)
# def compute_WS_sum(W, s):
#     return np.tensordot(W, s, axes=([0, 1], [0, 1]))
    # return np.einsum('ijkl,ij->kl', W, s)
@njit
def compute_WS_sum(W, s, W_s2, W_s3):
    # 假设 W 的形状是 (i, j, k, l)，s 的形状是 (i, j)
    # 将 W 重塑为 (i*j, k*l)，s 重塑为 (i*j,)
    # W_reshaped = W.reshape(-1, W.shape[2] * W.shape[3])
    W_reshaped = W.reshape(-1, W_s2 * W_s3)
    s_reshaped = s.reshape(-1)
    result = np.dot(s_reshaped, W_reshaped)
    return result.reshape(W_s2, W_s3)
# T:总时长/秒。HD,speed：头朝向，速度输入


# 根据每个时刻真实的位置得到bump在sheet上的位置
def xy_big2sheet(cellx, celly, x, y):  # 将大神经片的位置投到平行四边形小范围内
    # cellx = float(cellx)
    # celly = float(celly)
    Ip_y = y % celly
    ny = y//celly
    x = x - ny * cellx / 2  # 移动到第一行
    nx = x//cellx  # 看x在第几格，需要考虑斜线

    # Ip_x = x - nx*cellx-ny*cellx/2
    Ip_x = x - nx * cellx
    if Ip_x < Ip_y/celly*(cellx/2):
        Ip_x += cellx
    # print(x, y, nx, ny, Ip_y, Ip_x)
    return Ip_x, Ip_y


def tra2xyinsheet(pars, spacing, xnow, ynow, xbump0, ybump0):
    # xbump0初始bump的位置，xnow为轨迹现在位置减去x0
    # xcell为神经片大小

    Nx = pars['Nx']
    Ny = pars['Ny']
    if pars['position_isZ'] == True:
        R_ny = Ny
    else:
        R_ny = Nx*np.sqrt(3)/2

    dx = Nx*xnow/spacing  # xy在神经片上的移动大小
    dy = R_ny*ynow/spacing
    x_bigsheet = xbump0+dx
    y_bigsheet = ybump0+dy
    Ip_x, Ip_y = xy_big2sheet(Nx, R_ny, x_bigsheet, y_bigsheet)
    return Ip_x, Ip_y


def bump_sheet(pars, x, y):  # 根据sheet上的位置得到Nx,Ny电流.
    dis = dis2obj_parallelogram(pars, x, y)  # Iplace中心到其他细胞的距离
    I_place = np.exp(-dis**2/(2*pars['sigm_Ip']**2))
    # IHDmax*np.exp(-dHD**2/(2*sigm_HD2CONJ**2))
    return I_place


def stimulate(pars, T, HD, speed,  all_HD, all_W, tra=None, spacing=0.69, firstx=24, firsty=14, outI=False):
    #     np.random.seed(None)
    # 设置速度连接噪声
    dt = pars['dt']
    Nx = pars['Nx']
    Ny = pars['Ny']
    NIx = pars['NIx']
    NIy = pars['NIy']
    np.random.seed(0)
    Speed_slop = np.random.normal(
        loc=1, scale=pars['speed_noise'], size=(Nx, Ny))
    np.random.seed(1)
    Speed_slop_neg = np.random.normal(
        loc=1, scale=pars['speed_noise'], size=(Nx, Ny))
    np.random.seed(None)
    # 不应期,衰减常数,初始化权重
    t_recbin = pars['t_recbin0']
    Nmax_refE = int(pars['tau_E']/dt)  # 不应期
    Nmax_refI = int(pars['tau_I']/dt)
    decre_GA = np.exp(-dt/pars['tau_GA'])  # 突触动力学衰减常数
    decre_x = np.exp(-dt/pars['tau_NMx'])
    decre_AM = np.exp(-dt/pars['tau_AM'])
    decre_noise = np.exp(-dt/pars['tau_noise'])

    I_extGC = pars['IGC0']
    I_extCONJ = pars['Iconj0']
    I_extI = pars['Ii0']
    # s_n0 = np.zeros((Nx, Ny))
    # ws0 = np.zeros((Nx, Ny))

    I_place = np.zeros((3, Nx, Ny))
    I_HD = np.zeros((3, Nx, Ny))  # 给CONJ的hd、速度电流
    I_SP = np.zeros((3, Nx, Ny))
    IHDmax = pars['IHDmax']
    sigm_HD2CONJ = pars['sigm_HD2CONJ']

    # HD为运动方向0-2pi，tv前,speed-cm/s
    n_t = int(1000*T/dt)  # 总步长
    # dtype=object, dtype=np.float32  # 初始化，准备记录3个神经元的放电
    sptime_pre = np.empty((Nx, Ny), dtype=object)
    for i in range(Nx):
        for j in range(Ny):
            sptime_pre[i, j] = []
    sptime_GC = np.empty((Nx, Ny), dtype=object)  # 初始化，准备记录3个神经元的放电
    for i in range(Nx):
        for j in range(Ny):
            sptime_GC[i, j] = []
    sptime_CONJp = np.empty((Nx, Ny), dtype=object)
    for i in range(Nx):
        for j in range(Ny):
            sptime_CONJp[i, j] = []
    sptime_CONJn = np.empty((Nx, Ny), dtype=object)
    for i in range(Nx):
        for j in range(Ny):
            sptime_CONJn[i, j] = []
    sptime_I = np.empty((3*NIx, NIy), dtype=object)  # 初始I神经（3个E连接同一群I）
    for i in range(3*NIx):
        for j in range(NIy):
            sptime_I[i, j] = []
    v_pre = np.random.uniform(-60.0, -50.0, (Nx, Ny))  # GC,conjp,conjn#初始化膜电位
    N_refpre = np.zeros((Nx, Ny)).astype(np.int32)  # 不应期状态
    v_E = np.random.uniform(-60.0, -50.0, (3, Nx, Ny))  # GC,conjp,conjn#初始化膜电位
    N_refE = np.zeros((3, Nx, Ny)).astype(np.int32)  # 不应期状态
    v_I = np.random.uniform(-60.0, -50.0, (3*NIx, NIy))
    N_refI = np.zeros((3*NIx, NIy)).astype(np.int32)
    s_min = 1e-8  # 如果突触门控特别小，小于阈值设置为0
    s_NM = np.random.uniform(0, 1, (3, Nx, Ny)).astype(
        np.float32)  # 初始化突触状态[s为0-1]
    x_NM = np.random.uniform(0, 1, (3, Nx, Ny))
    s_AM = np.random.uniform(0, 1, (3, Nx, Ny)).astype(np.float32)
    s_GA = np.random.uniform(0, 1, (3*NIx, NIy))

    # 计算时电流的初始化
    I_GC2E_AM = np.zeros((3, Nx, Ny))
    I_GC2E_NM = np.zeros((3, Nx, Ny))
    I_CONJ2E_AM = np.zeros((3, Nx, Ny))
    I_CONJ2E_NM = np.zeros((3, Nx, Ny))
    dI_CONJpout_rec = np.zeros(
        (int(T*1000/t_recbin), Nx, Ny))  # 记录电流（###可删去###）
    dI_CONJnout_rec = np.zeros((int(T*1000/t_recbin), Nx, Ny))
#     dI_Iout_rec=np.zeros((int(T*1000/t_recbin),3,Nx,Ny))#I发出的电流
    c_I2GC3 = np.ones((3, Nx, Ny))  # 1,2矩阵 E给I的兴奋电流，GC对I的抑制电流更大
    c_I2GC3[0] = pars['c_I2GC']
    # 噪声电流初始化
    I_noipre = np.zeros((Nx, Ny))
    I_noiE = np.zeros((3, Nx, Ny))
    I_noiI = np.zeros((3*NIx, NIy))

#     dI_GCout_rec=np.zeros((int(T*1000/t_recbin),3,Nx,Ny))#记录电流（###可删去###）
#     dI_Iout_rec=np.zeros((int(T*1000/t_recbin),3,Nx,Ny))#I发出的电流
    I_extEt0 = np.ones((3, Nx, Ny))
    I_extEt0[0] = I_extGC  # 来自外界的电流，3群E受到的背景电流
    I_extEt0[1:] = I_extCONJ
    I_trigger = np.zeros((Nx, Ny))  # 加上trigger电流【更容易出现bump】
    if pars['position_isZ'] == True:
        R_ny = Ny
    else:
        R_ny = Nx*np.sqrt(3)/2
    randnx = firstx  # 24
    randny = firsty  # 14
    if pars['randxy0'] == True:
        print('fisrt bump xy is rand')
        # 初始bump位置随机#     randnx=0#     randny=0
        # randnx = int(np.random.uniform(0, Nx-13))
        # randny = int(np.random.uniform(0, Ny-13))
        randnx = np.random.uniform(0, Nx)
        randny = np.random.uniform(0, R_ny)
        randnx, randny = xy_big2sheet(Nx, R_ny, randnx, randny)
    I_trigger = 100*bump_sheet(pars, randnx, randny)
    # I_trigger[randnx:randnx+12, randny:randny+12] = 100  # 60
    I_trigger_full = np.tile(I_trigger, (3, 1, 1))  # 添加到E神经片上的trigger电流

    # 定义局部变量

    paraV_par = pars['paraV']
    eta_noise_E_par = pars['eta_noise_E']
    eta_noise_I_par = pars['eta_noise_I']
    tau_noise_par = pars['tau_noise']
    NM2AM0_par = pars['NM2AM0']

    VI_par = pars['VI']
    VE_par = pars['VE']
    VL_par = pars['VL']
    Vth_par = pars['Vth']
    Vreset_par = pars['Vreset']
    Cm_E_par = pars['Cm_E']
    Cm_I_par = pars['Cm_I']
    gl_I_par = pars['gl_I']

    alpha_NM_par = pars['alpha_NM']
    tau_NM_par = pars['tau_NM']
    c_GC2CONJ_par = pars['c_GC2CONJ']
    c_I2GC_par = pars['c_I2GC']
    GC2CONJout_par = pars['GC2CONJout']
    gGC2E_NM_par = pars['gGC2E_NM']
    gGC2GC_NM_par = pars['gGC2GC_NM']
    gE2I_NM_par = pars['gE2I_NM']
    gIE_GA_par = pars['gIE_GA']
    gII_GA_par = pars['gII_GA']
    pre_shift_par = pars['pre_shift']
    pre_belen_par = pars['pre_belen']
    pre_add_par = pars['pre_add']

    WGCout = np.ascontiguousarray(all_W[0].astype(np.float32))
    WGC2conj = np.ascontiguousarray(all_W[1].astype(np.float32))
    WCONJpout = np.ascontiguousarray(all_W[2].astype(np.float32))
    WCONJnout = np.ascontiguousarray(all_W[3].astype(np.float32))

    for i in range(n_t):
        t_real = i*dt
        # 生成噪声电流
        # 得到位置细胞电流distime，time_Ip，sigm_Ip，I_place
        I_place = 0
        if pars['place_in'] and t_real % pars['distime'] < pars['time_Ip']:
            xnow = tra[0][int(t_real/20)]  # 轨迹永远按20ms生成
            ynow = tra[1][int(t_real/20)]  # 轨迹永远按20ms生成
            bump_x, bump_y = tra2xyinsheet(
                pars, spacing, xnow, ynow, randnx, randny)
            I_place1 = pars['I_place']*bump_sheet(pars, bump_x, bump_y)
            I_place = np.tile(I_place1, (3, 1, 1))
            I_place[1:] = I_place[1:]/2
            # print(np.mean(I_place))

        # 由HD、sp输入得到给CONj的电流
        I_HD[1:] = getI_HD360(IHDmax, sigm_HD2CONJ,
                              HD[i] % (2 * np.pi), all_HD)

        # I_HD[2] = getI_HD360(IHDmax, sigm_HD2CONJ,
        #                      HD[i] % (2 * np.pi), HD_pres[1])

        I_SP[1] = Speed_slop*speed[i]*paraV_par  # speed(0-50cm/s)0.7-0.15
        I_SP[2] = -Speed_slop_neg*speed[i]*paraV_par/2

        I_extEt = I_extEt0+I_trigger_full * \
            (100 < t_real < 400)  # 不加trigger电流，1秒钟才形成bump # 1000
        I_HD = I_HD*(t_real > 100)  # 0.1秒前无hd电流
        I_SP = I_SP*(t_real > 100)  # 0.1秒后才加速度电流
        NM2AM = NM2AM0_par*(t_real > 100)  # 一开始有AM电流出问题

        #### 3群E神经元加I的模拟####
        out_refpre = (N_refpre == Nmax_refE)
        out_refE = (N_refE == Nmax_refE)  # 判断是否在不应期
        out_refI = (N_refI == Nmax_refI)
#         out_refpi=(N_refpi==Nmax_refI)
        # 噪声电流
        I_noipre = I_noipre*decre_noise + eta_noise_E_par * np.random.normal(
            size=(Nx, Ny))*np.sqrt(dt) / np.sqrt(tau_noise_par)
        I_noiE = I_noiE*decre_noise+eta_noise_E_par*np.random.normal(
            size=(3, Nx, Ny))*np.sqrt(dt)/np.sqrt(tau_noise_par)  # 随机
        I_noiI = I_noiI*decre_noise+eta_noise_I_par*np.random.normal(
            size=(3*NIx, NIy))*np.sqrt(dt)/np.sqrt(tau_noise_par)
#         I_noipi=I_noiI*decre_noise+pars['eta_noise_I']*np.random.normal(size=(NIx,NIy))*np.sqrt(dt)/np.sqrt(pars['tau_noise'])

        ### 龙格库塔第一步###
        WS_sumGA = np.sum(s_GA)  # 【一个数】I对外的抑制电流.输出【3，n,n】WI2I_indices
        I_I2pre = c_I2GC_par*gIE_GA_par*WS_sumGA*(v_pre-VI_par)
        I_I2E = c_I2GC3*gIE_GA_par*WS_sumGA * \
            (v_E-VI_par)  # 乘以c_I2GC使得I对E的连接更大
        I_I2I = gII_GA_par*WS_sumGA*(v_I-VI_par)

        # GC对3个神经片的输出#【30,26,30,26】,[30,26]

        WS_sumGCout_AM = compute_WS_sum(WGCout, s_AM[0], Nx, Ny)
        WS_sumGCout_NM = compute_WS_sum(WGCout, s_NM[0], Nx, Ny)
        WS_sumGC2conj_AM = compute_WS_sum(WGC2conj, s_AM[0], Nx, Ny)
        WS_sumGC2conj_NM = compute_WS_sum(WGC2conj, s_NM[0], Nx, Ny)
#         if i==0:
#             print(99,v_E.shape,v_E[1:].shape,np.sum(WS_sumGCout_AM-WS_sumGC2conj_AM),WGC2conj.shape,s_AM[0].shape)
        I_GC2E_AM[0] = gGC2GC_NM_par*NM2AM * \
            (v_E[0]-VE_par)*WS_sumGCout_AM  # gGC2E_AM为【0.1,0.2,0.2】
        I_GC2E_NM[0] = gGC2GC_NM_par * \
            (v_E[0]-VE_par)/(1.0+np.exp(-0.062*v_E[0])/3.57)*WS_sumGCout_NM
        # gGC2E_AM为【0.1,0.2,0.2】
        I_GC2E_AM[1:] = gGC2E_NM_par*NM2AM * \
            (v_E[1:]-VE_par)*WS_sumGC2conj_AM * c_GC2CONJ_par
        I_GC2E_NM[1:] = gGC2E_NM_par*(v_E[1:]-VE_par)/(
            1.0+np.exp(-0.062*v_E[1:])/3.57)*WS_sumGC2conj_NM*c_GC2CONJ_par

        # conj对GC的电流
        WS_sumCONJp_AM = compute_WS_sum(WCONJpout, s_AM[1], Nx, Ny)
        WS_sumCONJp_NM = compute_WS_sum(WCONJpout, s_NM[1], Nx, Ny)
        WS_sumCONJn_AM = compute_WS_sum(WCONJnout, s_AM[2], Nx, Ny)
        WS_sumCONJn_NM = compute_WS_sum(WCONJnout, s_NM[2], Nx, Ny)

        I_CONJp2E_am = gGC2E_NM_par*NM2AM*GC2CONJout_par * \
            (v_E[0]-VE_par)*(WS_sumCONJp_AM)  # 分开，为了画图
        I_CONJn2E_am = gGC2E_NM_par*NM2AM * \
            GC2CONJout_par*(v_E[0]-VE_par)*(WS_sumCONJn_AM)
        I_CONJ2E_AM[0] = I_CONJp2E_am+I_CONJn2E_am
        I_CONJp2E_nm = gGC2E_NM_par*GC2CONJout_par * \
            (v_E[0]-VE_par)/(1.0+np.exp(-0.062*v_E[0])/3.57)*(WS_sumCONJp_NM)
        I_CONJn2E_nm = gGC2E_NM_par*GC2CONJout_par * \
            (v_E[0]-VE_par)/(1.0+np.exp(-0.062*v_E[0])/3.57)*(WS_sumCONJn_NM)
        I_CONJ2E_NM[0] = I_CONJp2E_nm+I_CONJn2E_nm

        WS_sumE2I_AM = np.sum(s_AM)  # I接收到的兴奋电流{可以考虑E到I的连接是随机的
        WS_sumE2I_NM = np.sum(s_NM)
        I_E2I_AM = gE2I_NM_par*NM2AM*(v_I-VE_par)*WS_sumE2I_AM
        I_E2I_NM = gE2I_NM_par*(v_I-VE_par) / \
            (1.0+np.exp(-0.062*v_I)/3.57)*WS_sumE2I_NM

        I_leak_E = gl_I_par*(v_E-VL_par)  # 泄露电流
        I_leak_I = gl_I_par*(v_I-VL_par)
        I_leak_pre = gl_I_par*(v_pre-VL_par)
#         if (i*dt)%1000==0 and (i*dt)!=0:
#             E2I=-np.mean(I_E2I_AM+I_E2I_NM)
#             print('E2I',E2I,'I2I',I2I,'I2E',I2E,f"Iget 300{I2I}+{E2I}")
# #             print('GC2I',-np.mean(I_E2I_AM[0]+I_E2I_NM[0]),'CONJ2I',-np.mean(I_E2I_AM[1:]+I_E2I_NM[1:]))
#             print('GCout',-np.mean(I_GC2E_NM[0]+I_GC2E_AM[0]),'conjcout',-np.mean(I_CONJ2E_AM+I_CONJ2E_NM)*3,'\n')

        dv_E1 = dt*(I_extEt+I_place+I_HD+I_SP-I_noiE-I_leak_E-I_I2E-I_GC2E_AM -
                    I_GC2E_NM-I_CONJ2E_AM-I_CONJ2E_NM)/Cm_E_par  # 电压的更新
        dv_I1 = dt*(I_extI-I_noiI-I_leak_I-I_I2I -
                    I_E2I_AM-I_E2I_NM)/Cm_I_par

        I_CONJ2pre_AM = gGC2E_NM_par*NM2AM * \
            GC2CONJout_par*(v_pre-VE_par)*(WS_sumCONJp_AM)
        I_CONJ2pre_NM = gGC2E_NM_par*GC2CONJout_par * \
            (v_pre-VE_par)/(1.0+np.exp(-0.062*v_pre)/3.57)*(WS_sumCONJp_NM)
        I_CONJ2pre = I_CONJ2pre_AM+I_CONJ2pre_NM

        # 0.1#1.03-speed[i]/100*0.06#越大放电越低
        para_blen = pre_belen_par-speed[i]/100 * pre_add_par
#         pre_shift=pars['pre_shift']#0.6
#         para_blen=1.1-speed[i]/100*0.1#1.03-speed[i]/100*0.06#越大放电越低
#         pre_shift=0.6

        belen = para_blen * \
            np.sum(I_CONJ2pre) / \
            np.sum(I_GC2E_AM[0]+I_GC2E_NM[0]+I_CONJ2E_NM[0]+I_CONJ2E_AM[0])
        # 让pre接收到的输入与GC接收到的一致
        pre_max = np.max(-I_CONJ2pre)
        pre_min = np.min(-I_CONJ2pre)
        I_CONJ2pre = -(pre_min+pre_shift_par*(pre_max-pre_min) +
                       (1-pre_shift_par)*(-I_CONJ2pre-pre_min))
# belence前系数为1.1
        dv_pre1 = dt*(I_extEt0[0]-I_noipre-I_leak_pre -
                      I_I2pre-(I_CONJ2pre)/belen)/Cm_E_par

        v_E1 = v_E+dv_E1
        v_I1 = v_I+dv_I1
        v_pre1 = v_pre+dv_pre1

        ### 龙格库塔第二步################################################################
        # 直接更新GABA，ampa.AMPA权重乘门控直接衰减
        WS_sumGA = WS_sumGA*decre_GA
        WS_sumGCout_AM = WS_sumGCout_AM*decre_AM
        WS_sumGC2conj_AM = WS_sumGC2conj_AM*decre_AM
        WS_sumE2I_AM = WS_sumE2I_AM*decre_AM
        WS_sumCONJp_AM = WS_sumCONJp_AM*decre_AM
        WS_sumCONJn_AM = WS_sumCONJn_AM*decre_AM

        k1_NM = -s_NM/tau_NM_par+alpha_NM_par * \
            x_NM*(1-s_NM)  # 先更新s_NM#求s_E更新的斜率
        s_NM1 = s_NM+dt*k1_NM  # 更新s_E一阶，
        x_NM1 = x_NM*decre_x
        k2_NM = -s_NM1/tau_NM_par+alpha_NM_par*x_NM1*(1-s_NM1)
        s_NM = s_NM+dt*(k1_NM+k2_NM)/2  # s_E二阶#真正更新s——NM######
        s_NM = np.clip(s_NM, s_min, 1).astype(np.float32)

        WS_sumGCout_NM = compute_WS_sum(WGCout, s_NM[0], Nx, Ny)
        WS_sumGC2conj_NM = compute_WS_sum(WGC2conj, s_NM[0], Nx, Ny)
        WS_sumCONJp_NM = compute_WS_sum(WCONJpout, s_NM[1], Nx, Ny)
        WS_sumCONJn_NM = compute_WS_sum(WCONJnout, s_NM[2], Nx, Ny)

        WS_sumE2I_NM = np.sum(s_NM)
        # s_NM2 = s_NM*c_E2I
        # 噪声、I抑制、GC-conj兴奋、对I的兴奋、泄露电流
        I_I2pre = c_I2GC_par*gIE_GA_par*WS_sumGA*(v_pre-VI_par)
        I_I2E = c_I2GC3*gIE_GA_par*WS_sumGA*(v_E1-VI_par)
        I_I2I = gII_GA_par*WS_sumGA*(v_I1-VI_par)

        I_GC2E_AM[0] = gGC2GC_NM_par*NM2AM * \
            (v_E1[0]-VE_par)*WS_sumGCout_AM  # gGC2E_AM为【0.1,0.2,0.2】
        I_GC2E_NM[0] = gGC2GC_NM_par * \
            (v_E1[0]-VE_par) / (1.0+np.exp(-0.062*v_E1[0])/3.57)*WS_sumGCout_NM
        # gGC2E_AM为【0.1,0.2,0.2】
        I_GC2E_AM[1:] = gGC2E_NM_par*NM2AM * \
            (v_E1[1:]-VE_par)*WS_sumGC2conj_AM * c_GC2CONJ_par
        I_GC2E_NM[1:] = gGC2E_NM_par*(v_E1[1:]-VE_par)/(
            1.0+np.exp(-0.062*v_E1[1:])/3.57)*WS_sumGC2conj_NM*c_GC2CONJ_par

        I_CONJ2E_AM[0] = gGC2E_NM_par*GC2CONJout_par * NM2AM * \
            (v_E1[0]-VE_par)*(WS_sumCONJp_AM+WS_sumCONJn_AM)
        I_CONJ2E_NM[0] = gGC2E_NM_par*GC2CONJout_par*(v_E1[0]-VE_par)/(
            1.0+np.exp(-0.062*v_E1[0])/3.57)*(WS_sumCONJp_NM+WS_sumCONJn_NM)

        I_CONJ2pre_AM = gGC2E_NM_par*GC2CONJout_par * \
            NM2AM*(v_pre1-VE_par)*(WS_sumCONJp_AM)
        I_CONJ2pre_NM = gGC2E_NM_par*GC2CONJout_par * \
            (v_pre1-VE_par) / (1.0+np.exp(-0.062*v_pre1)/3.57)*(WS_sumCONJp_NM)
        I_CONJ2pre = I_CONJ2pre_AM+I_CONJ2pre_NM

        belen = para_blen * \
            np.sum(I_CONJ2pre) / \
            np.sum(I_GC2E_AM[0]+I_GC2E_NM[0]+I_CONJ2E_NM[0]+I_CONJ2E_AM[0])
        # 让pre接收到的输入与GC接收到的一致
        pre_max = np.max(-I_CONJ2pre)
        pre_min = np.min(-I_CONJ2pre)
        I_CONJ2pre = -(pre_min+pre_shift_par*(pre_max-pre_min) +
                       (1-pre_shift_par)*(-I_CONJ2pre-pre_min))

        I_E2I_AM = gE2I_NM_par*NM2AM*(v_I1-VE_par)*WS_sumE2I_AM
        I_E2I_NM = gE2I_NM_par*(v_I1-VE_par) / \
            (1.0+np.exp(-0.062*v_I1)/3.57)*WS_sumE2I_NM
        I_leak_E = gl_I_par*(v_E1-VL_par)  # 泄露电流
        I_leak_I = gl_I_par*(v_I1-VL_par)
        I_leak_pre = gl_I_par*(v_pre1-VL_par)

        dv_E2 = dt*(I_extEt+I_place+I_HD+I_SP-I_noiE-I_leak_E-I_I2E-I_GC2E_AM -
                    I_GC2E_NM-I_CONJ2E_AM-I_CONJ2E_NM)/Cm_E_par  # 电压的更新
        dv_I2 = dt*(I_extI-I_noiI-I_leak_I-I_I2I -
                    I_E2I_AM-I_E2I_NM)/Cm_I_par
        dv_pre2 = dt*(I_extEt0[0]-I_noipre-I_leak_pre -
                      I_I2pre-(I_CONJ2pre)/belen)/Cm_E_par
        v_E = v_E+out_refE*(dv_E1+dv_E2)/2
        v_I = v_I+out_refI*(dv_I1+dv_I2)/2
        v_pre = v_pre+out_refpre*(dv_pre1+dv_pre2)/2

        spike_I = (v_I >= Vth_par)
        v_I = spike_I*Vreset_par+(1-spike_I)*v_I
        N_refI = (1-spike_I)*(N_refI+(N_refI < Nmax_refI))
        spike_E = (v_E >= Vth_par)
        v_E = spike_E*Vreset_par+(1-spike_E)*v_E
        N_refE = (1-spike_E)*(N_refE+(N_refE < Nmax_refE))
        spike_pre = (v_pre >= Vth_par)
        v_pre = spike_pre*Vreset_par+(1-spike_pre)*v_pre
        N_refpre = (1-spike_pre)*(N_refpre+(N_refpre < Nmax_refE))
        #### 3群E神经元加I的模拟####

        # 真正改变突触(sNM在runE内改变)
        x_NM = x_NM*decre_x+spike_E
        s_AM = s_AM*decre_AM+spike_E
        s_GA = s_GA*decre_GA+spike_I
        # 如果s特别小，直接变成0
        s_GA = np.clip(s_GA, s_min, 1)  # s要小于1
        s_AM = np.clip(s_AM, s_min, 1).astype(np.float32)
        # s_NM = np.clip(s_NM, s_min, 1)  # s要小于1
        x_NM = np.clip(x_NM, s_min, 1)

        # 记录电流
        dI_CONJpout_rec[int(t_real//t_recbin), :, :] = - \
            (I_CONJp2E_am+I_CONJp2E_nm)/(1/dt)
        dI_CONJnout_rec[int(t_real//t_recbin), :, :] = - \
            (I_CONJn2E_am+I_CONJn2E_nm)/(1/dt)
#         dI_GCout_rec[int(t_real//t_recbin),:,:,:]+=(-I_GC2E_AM-I_GC2E_NM)/(1/dt)（###可删去###）
#         dI_CONJ2E_rec[int(t_real//t_recbin),:,:,:]+=(-I_CONJ2E_NM-I_CONJ2E_AM)/(1/dt)

        if (i*dt) % 1000 == 0 and (i*dt) != 0:
            print(i*dt/1000, 'GCout', np.sum((-I_GC2E_AM-I_GC2E_NM)/(1/dt))/Nx /
                  Ny/3, np.sum((-I_CONJ2E_AM[0]-I_CONJ2E_NM[0])/(1/dt))/Nx/Ny,
                  belen, 'NM/AM:', np.mean((I_GC2E_NM+I_CONJ2E_NM)/(I_GC2E_AM+I_CONJ2E_AM)))
#             print(i*dt/1000,'GCout',np.sum((-I_GC2E_AM-I_GC2E_NM)/(1/dt))/Nx/Ny/3,'Iout',np.sum(-I_I2E/(1/dt))/Nx/Ny/3,'Iget',np.sum(-I_E2I_AM-I_E2I_NM/(1/dt))/Nx/Ny/3)
#             print('noise',np.sum(dInoiE)/Nx/Ny,np.sum(dInoiI)/NIx/NIy,np.sum(dIHD)/Nx/Ny, \
#                   'GA',np.sum(dIE2)/Nx/Ny,'NM',np.sum(dEI2)/NIx/NIy,'I2I',np.sum(dII)/NIx/NIy)
        row_E, col_E = np.where(spike_pre)  # 记录spikes的时间
        for row, col in zip(row_E, col_E):
            sptime_pre[row, col].append(i*dt)

        row_E, col_E = np.where(spike_E[0])
        for row, col in zip(row_E, col_E):
            sptime_GC[row, col].append(i*dt)
        row_E, col_E = np.where(spike_E[1])
        for row, col in zip(row_E, col_E):
            sptime_CONJp[row, col].append(i*dt)
        row_E, col_E = np.where(spike_E[2])
        for row, col in zip(row_E, col_E):
            sptime_CONJn[row, col].append(i*dt)
        row_I, col_I = np.where(spike_I)
        for row, col in zip(row_I, col_I):
            sptime_I[row, col].append(i*dt)
    # ,dI_CONJpout_rec,dI_CONJnout_rec,dI_Eout_rec#,dI_I2E_rec
    if outI == False:
        return sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre
    else:
        return sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre, dI_CONJpout_rec, dI_CONJnout_rec
