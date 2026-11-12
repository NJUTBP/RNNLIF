# 安装=ipympl，mplcursors
# 【零.引入库】
# %%
import task
import random
import pstats
import cProfile  # 分析程序耗时
import matplotlib  # mplcursors.cursor(hover=True)
import mplcursors
import matplotlib.pyplot as plt
import numpy as np
import importlib
import model
import analyse
importlib.reload(model)
importlib.reload(task)
importlib.reload(analyse)

# matplotlib.use('Qt5Agg')
matplotlib.use('TkAgg')
plt.ion()
# %matplotlib qt5

# %matplotlib widget
# 设置字体和样式
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
np.set_printoptions(precision=5, suppress=True)
print('0\imported')
# 【一.设置参数】[调用了才有后续函数用到的全局变量]
# %%
pars = model.G_pars(place_in=True, position_isZ=False, randxy0=False, HDisrand=False, is_GC2GC=True,
                    W_noise_ratio=0.2, speed_noise=0.2, eta_noise_E=120, eta_noise_I=70,
                    I_place=100, time_Ip=1000, distime=int(1*1000))  # E=22*1.5
dt = pars['dt']
Nx = pars['Nx']
Ny = pars['Ny']
NIx = pars['NIx']
NIy = pars['NIy']
# 【二.得到hd，权重】
# HD_pres, WGCout, WGC2conj, WCONJpout, WCONJnout = model.GET4W(pars)
all_HD, all_W = model.GET4W(pars)
print('2\wight')
# 【三.模拟】
# %%
T = 3  # stimulat里不设随机数，随机数一样-结果一模一样
trajectory = task.generate_trajectory(
    T, 1, bins=20, x0=0, y0=0, box_width=0.6, box_height=0.6)
speed, hd = task.trajectory2sphd(
    T, dt, trajectory)  # speed0-50,hd-pi*pi
traxy = np.stack([trajectory['target_x'], trajectory['target_y']])
# hd = np.ones(int(1000*T/dt))*(np.pi*(60)/180)
# speed = np.ones(int(1000*T/dt))*40  # 40
sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre = model.stimulate(
    pars, T, hd, speed,  all_HD, all_W, traxy, 0.678)  # 噪声大小正常时
# sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre = model.stimulate(
#     pars, T, hd, speed,  all_HD, all_W)
# 处理放电
# %%
dt_bin = pars['dt_bin']  # 20ms,放电率的窗口为20ms
spike_data = {
    "E9": sptime_GC,
    "CONJp9": sptime_CONJp,
    "CONJn9": sptime_CONJn,
    "I9": sptime_I,
    "pre9": sptime_pre,
}
train_para = {
    "E9": (Nx, Ny),
    "CONJp9": (Nx, Ny),
    "CONJn9": (Nx, Ny),
    "I9": (3 * NIx, NIy),
    "pre9": (Nx, Ny),
}
trains = {}
# 处理每个 spike 数据
for key, sptime in spike_data.items():
    Nx, Ny = train_para[key]
    train = analyse.time2trainxy(sptime, T, Nx, Ny, t_l=dt_bin)
    trains[key] = train
rates = {}
core = analyse.get_gauss_core(dt_bin, t_smooth=100)
# 处理每个 train 数据
for key, train in trains.items():
    rate = analyse.train2rate(train, core)
    rates[key] = rate


n_in1 = 20  # 1秒n张
ndata = int(1000/n_in1)  # dI
ndata2 = int(ndata/dt_bin)  # rateE
tstat = 50
GC_mean = np.sum(trains['E9'][:, :, tstat:])/Nx/Ny / \
    ((trains['E9'].shape[2]-tstat)/50)
CONJp_mean = np.sum(trains['CONJp9'][:, :, tstat:])/Nx / \
    Ny/((trains['CONJp9'].shape[2]-tstat)/50)
CONJn_mean = np.sum(trains['CONJn9'][:, :, tstat:])/Nx / \
    Ny/((trains['CONJn9'].shape[2]-tstat)/50)
I_mean = np.sum(trains['I9'][:, :, tstat:])/(3*NIx) / \
    NIy/((trains['I9'].shape[2]-tstat)/50)
pre_mean = np.sum(trains['pre9'][:, :, tstat:])/Nx / \
    Ny/((trains['pre9'].shape[2]-tstat)/50)
print(pre_mean, 'GC_mean', GC_mean, 'I_mean', I_mean, 'p,n',
      CONJp_mean, CONJn_mean)  # 3-15[I=13g=0.4抑制电流-550]
# %%
# 画25张图
yplt = model.get_points_ij(pars, Nx, Ny)[:, :, 1].T
xplt = model.get_points_ij(pars, Nx, Ny)[:, :, 0].T
yplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 1].T
xplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 0].T
nt = 12  # 共5*5张
ntt = int(T*50/nt)
tt = 0
fig, ax = plt.subplots(6, nt, figsize=(18, 8))

# 存储每个 pcolormesh 对象
ims = []

for j in range(nt):
    im0 = ax[0, j].pcolormesh(xplt, yplt, rates['E9'][:, :, ntt * j].T)
    im2 = ax[2, j].pcolormesh(xplt, yplt, rates['CONJp9'][:, :, ntt * j].T)
    im3 = ax[3, j].pcolormesh(xplt, yplt, rates['CONJn9'][:, :, ntt * j].T)
    im4 = ax[4, j].pcolormesh(
        xplt0, yplt0, rates['I9'][10:10 + NIx, :, ntt * j].T)
    im5 = ax[5, j].pcolormesh(xplt, yplt, rates['pre9'][:, :, ntt * j].T)
    im1 = ax[1, j].pcolormesh(analyse.rate2square(
        pars, rates['E9'][:, :, ntt * j]))

    # 存储每个 pcolormesh 对象
    ims.append([im0, im1, im2, im3, im4, im5])

    for i in range(6):
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        ax[i, j].axis('equal')

# 添加 colorbar 到每一行的最后一个子图
for i in range(6):
    cbar = fig.colorbar(ims[-1][i], ax=ax[i, -1])  # 在每一行的最后一个子图添加 colorbar
    cbar.ax.tick_params(labelsize=8)  # 调整 colorbar 字体大小

# 设置总标题
fig.suptitle(
    f'pre={pre_mean:.2f} gc={GC_mean:.2f} I={I_mean:.2f} pn={CONJp_mean:.2f}-{CONJn_mean:.2f}',
    fontsize=16
)
# 调整子图间距
plt.subplots_adjust(hspace=0.1, wspace=0.05)
# %%

# %%
# x_a = [random.uniform(-200, 200) for _ in range(200)]
# y_a = [random.uniform(-200, 200) for _ in range(200)]
# ans = np.zeros((len(x_a), 2))
# for i in range(len(x_a)):
#     ans[i] = model.xy_big2sheet(30, 28, x_a[i], y_a[i])

a = model.bump_sheet(pars, 24, 14)
plt.figure(figsize=(6, 6))
plt.pcolormesh(xplt, yplt, a.T)
# plt.scatter(ans[:, 0], ans[:, 1])
# plt.scatter(x_a, y_a, c=ans[:, 0])
plt.axis('equal')
# 1-6-10-32（60cm）
# %%
# 看不同方向的放电
staT = 50
N_HD = 16
M16 = model.get_M16(Nx, Ny)
theta_rate = np.zeros(N_HD)
theta_rate2 = np.zeros(N_HD)
for i in range(N_HD):
    theta_rate[i] = np.mean(rates['CONJp9'][M16 == i][:, staT:])
    theta_rate2[i] = np.mean(rates['CONJn9'][M16 == i][:, staT:])
fig = plt.figure(figsize=(10, 6))
# 121 means 1 row, 2 columns, and this is the first subplot
ax1 = fig.add_subplot(121, projection='polar')
# 122 means 1 row, 2 columns, and this is the second subplot
ax2 = fig.add_subplot(122, projection='polar')
theta = np.linspace(0, 2 * np.pi*(N_HD-1)/N_HD, N_HD)
ax1.plot(theta, theta_rate)
ax2.plot(theta, theta_rate2)
plt.show()
# 看HD电流输入曲线
# %%
HD_pre = np.linspace(0, 360, 100)
dHD = abs(np.radians(HD_pre % 360)-np.pi)  # 与目标角度的差距(0-2pi)-hd-0-2pi)
dHD = dHD*(dHD <= np.pi)+(2*np.pi-dHD)*(dHD > np.pi)  # 变到0-180
sigm_HD2CONJ = 45/180*np.pi
ix = model.hd2I(dHD, pars['IHDmax'], sigm_HD2CONJ)
plt.figure(figsize=(8, 8))
plt.plot(ix)
# %%
x_value, y_value = analyse.rate2xy(pars, rates['E9'], t_start=1, nslice=10)
# %%
plt.figure(figsize=(6, 6))
plt.scatter(x_value/32*67.5, y_value/32*67.5)
plt.scatter(traxy[0][::5]*100, traxy[1][::5]*100)
# print(np.arctan(y_value[-1]/x_value[-1])/np.pi*180)
ang9 = np.arctan(y_value[-1]/x_value[-1])/np.pi*180
run9 = np.sqrt(x_value[-1]**2+y_value[-1]**2)/(T-1)
plt.title(f'angle={ang9:.2f}-run{run9:.2f}')
# %%
# 看不同方向的放电
staT = 50
N_HD = 16
M16 = model.get_M16(Nx, Ny)
theta_rate = np.zeros(N_HD)
theta_rate2 = np.zeros(N_HD)
for i in range(N_HD):
    theta_rate[i] = np.mean(rates['CONJp9'][M16 == i][:, staT:])
    theta_rate2[i] = np.mean(rates['CONJn9'][M16 == i][:, staT:])
fig = plt.figure(figsize=(10, 6))
# 121 means 1 row, 2 columns, and this is the first subplot
ax1 = fig.add_subplot(121, projection='polar')
# 122 means 1 row, 2 columns, and this is the second subplot
ax2 = fig.add_subplot(122, projection='polar')
theta = np.linspace(0, 2 * np.pi*(N_HD-1)/N_HD, N_HD)
ax1.plot(theta, theta_rate)
ax2.plot(theta, theta_rate2)
plt.show()

# %%
# 看conj的shift是否正确
cell_position = model.get_points_ij(pars, Nx, Ny)
coj_pos = model.position_GC2I(pars, HD_pres[0])
# %%
plt.figure(figsize=(8, 8))
plt.imshow(coj_pos[:, :, 0])
# %%
plt.figure(figsize=(8, 8))
# plt.imshow(coj_pos[:,:,1])
# plt.imshow(HD_pres[0])
plt.imshow(i32)
# %%
plt.figure(figsize=(8, 8))
# plt.pcolormesh(xplt,yplt,squre2para(WGCout[cellx,celly]).T)
# plt.imshow(xplt, yplt, WGCout[ncellx, ncelly].T)
plt.imshow(HD_pres[0].T)
# plt.scatter(cellx, celly, c='r', s=40)
plt.axis('equal')
mplcursors.cursor(hover=True)
plt.show()
# 画权重图
# %%

yplt = model.get_points_ij(pars, Nx, Ny)[:, :, 1].T
xplt = model.get_points_ij(pars, Nx, Ny)[:, :, 0].T
yplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 1].T
xplt0 = model.get_points_ij(pars, NIx, NIy)[:, :, 0].T

ncellx = 16
ncelly = 16
cellx = ncellx+ncelly/2
celly = ncelly/2*np.sqrt(3)

# cell_hd=theta_GCpre[ncellx,ncelly]#
plt.figure(figsize=(16, 10))

# 第一个子图
plt.subplot(2, 2, 1)
plt.title('网格细胞对外权重')
mesh1 = plt.pcolormesh(xplt, yplt, all_W[0][ncellx, ncelly].T)
max_val1 = np.max(all_W[0][ncellx, ncelly].T)  # 计算最大值
ticks1 = np.linspace(0, max_val1, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh1, label='权重值', ticks=ticks1)  #
plt.scatter(cellx, celly, c='r', s=40)
plt.axis('equal')

# 第二个子图
plt.subplot(2, 2, 2)
plt.title('网格细胞对联合权重')
mesh2 = plt.pcolormesh(xplt, yplt, all_W[1][ncellx, ncelly].T)
max_val2 = np.max(all_W[1][ncellx, ncelly].T)  # 计算最大值
ticks2 = np.linspace(0, max_val2, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh2, label='权重值', ticks=ticks2)  #
plt.scatter(cellx, celly, c='r', s=40)
plt.axis('equal')

# 第三个子图
plt.subplot(2, 2, 3)
plt.title('速度正调节联合细胞对外权重')
mesh3 = plt.pcolormesh(xplt, yplt, all_W[2][ncellx, ncelly].T)
max_val3 = np.max(all_W[2][ncellx, ncelly].T)  # 计算最大值
ticks3 = np.linspace(0, max_val3, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh3, label='权重值', ticks=ticks3)  #
plt.scatter(cellx, celly, c='r', s=40)
plt.axis('equal')

# 第四个子图
plt.subplot(2, 2, 4)
plt.title('速度负调节联合细胞对外权重')
mesh4 = plt.pcolormesh(xplt, yplt, all_W[3][ncellx, ncelly].T)
max_val4 = np.max(all_W[3][ncellx, ncelly].T)  # 计算最大值
ticks4 = np.linspace(0, max_val4, num=6)  # 生成6个均匀分布的刻度
plt.colorbar(mesh4, label='权重值', ticks=ticks4)  #
plt.scatter(cellx, celly, c='r', s=40)
plt.axis('equal')

plt.show()

plt.show()
# %%
I_HD32_32, I16 = model.getI_HD16(pars, 3.14, model.get_M16(Nx, Ny))
# %%
plt.figure(figsize=(8, 8))
plt.plot(I16)
# plt.imshow(I_HD32_32.T)
# %%
# 你的输入参数
T = 4  # stimulat里不设随机数，随机数一样-结果一模一样
hd = np.ones(int(1000 * T / dt)) * (np.pi * (0) / 180)
speed = np.ones(int(1000 * T / dt)) * 40

# 创建 cProfile 分析器
profiler = cProfile.Profile()

# 开始分析
profiler.enable()

# 运行你要分析的函数
sptime_GC, sptime_CONJp, sptime_CONJn, sptime_I, sptime_pre = model.stimulate(
    pars, T, hd, speed, HD_pres, WGCout, WGC2conj, WCONJpout, WCONJnout
)

# 结束分析
profiler.disable()

# 保存分析结果到文件
profiler.dump_stats("stimulate_profile.prof")

# 打印分析结果
stats = pstats.Stats("stimulate_profile.prof")
stats.sort_stats("cumulative")  # 按累计时间排序
stats.print_stats(10)  # 打印前 10 个最耗时的函数
# %%
W = np.random.rand(10, 10, 5, 5)  # 形状 (i, j, k, l)
s = np.random.rand(10, 10)        # 形状 (i, j)

# 原始方法
result_tensordot = np.tensordot(W, s, axes=([0, 1], [0, 1]))

# 你提供的方法
W_reshaped = W.reshape(-1, W.shape[2] * W.shape[3])
s_reshaped = s.reshape(-1)
result_dot = np.dot(s_reshaped, W_reshaped).reshape(W.shape[2], W.shape[3])

# 检查结果是否一致
print("结果是否一致:", np.allclose(result_tensordot, result_dot))
# %%
