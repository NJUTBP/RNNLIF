# %%
import os
import numpy as np
import sys
import importlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Path
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.unicode_minus'] = False
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
func = importlib.import_module('func')  # 如果未导入，则导入；如果已导入，则直接使用
f_plot = importlib.import_module('f_plot')  # 同上
func = importlib.reload(func)
f_plot = importlib.reload(f_plot)

data_name = str(np.load('data_name.npy',  allow_pickle=True))
print(data_name)
folder_path_fig = os.path.join(
    current_dir, '..', "figures", data_name, '5HDV')  # 图片保存位置
if not os.path.exists(folder_path_fig):
    os.makedirs(folder_path_fig, exist_ok=True)

# 载入数据
folder_path = os.path.join(
    current_dir, '..', '..', 'trian_rnn', 'rnn_data', data_name)
rnn_data = func.read_rnn(folder_path)
rnn0 = func.RNNData(rnn_data)  # rnn全部数据
# rate_map,rate_count,hd_tuning,hd_count,v_tuning,v_count,HDV_tuning,HDV_count,
# W_ih,W_hh,W_deco
scores_dir = os.path.join(current_dir, '..', 'data',
                          data_name, 'scores')  # 注意路径
cellid_dir = os.path.join(current_dir, '..', 'data', data_name, 'cellid')
phases_dir = os.path.join(current_dir, '..', 'data', data_name,  'phases')
weight_shift_dir = os.path.join(
    current_dir, '..', 'data', data_name, 'weight_shift')
HDV_input_dir = os.path.join(
    current_dir, '..', 'data', data_name, 'HDV_input')
# %%
HDV_from_input = np.load(os.path.join(
    HDV_input_dir, 'HDV_from_input.npy'), allow_pickle=True)
HDV_from_rnn = np.load(os.path.join(
    HDV_input_dir, 'HDV_from_rnn.npy'), allow_pickle=True)
HDV_from_input_shift = np.load(os.path.join(
    HDV_input_dir, 'HDV_from_input_shift.npy'), allow_pickle=True)
HDV_from_rnn_shift = np.load(os.path.join(
    HDV_input_dir, 'HDV_from_rnn_shift.npy'), allow_pickle=True)
sumHDV = np.load(os.path.join(
    HDV_input_dir, 'sumHDV.npy'), allow_pickle=True)
line_2 = np.load(os.path.join(
    HDV_input_dir, 'line_2.npy'), allow_pickle=True)

line_2_rand = np.load(os.path.join(
    HDV_input_dir, 'line_2_rand.npy'), allow_pickle=True)
mean_line_2 = np.load(os.path.join(
    HDV_input_dir, 'mean_line_2.npy'), allow_pickle=True)
std_line_2 = np.load(os.path.join(
    HDV_input_dir, 'std_line_2.npy'), allow_pickle=True)

filename = data_name+'-' + 'HDV_from_input' + ".png"
f_plot.drawmany_save(
    HDV_from_input[:36],  filename, folder_path_fig)
filename = data_name+'-' + 'HDV_from_input_shift' + ".png"
f_plot.drawmany_save(
    HDV_from_input_shift[:36],  filename, folder_path_fig)


filename = data_name+'-' + 'HDV_from_rnn' + ".png"
f_plot.drawmany_save(
    HDV_from_rnn[:36],  filename, folder_path_fig)
filename = data_name+'-' + 'HDV_from_rnn_shift' + ".png"
f_plot.drawmany_save(
    HDV_from_rnn_shift[:36],  filename, folder_path_fig)

filename = data_name+'-' + 'HDV_all' + ".png"
f_plot.drawmany_save(
    HDV_from_rnn[:36]+HDV_from_input[:36],  filename, folder_path_fig)
filename = data_name+'-' + 'HDV__all_shift' + ".png"
f_plot.drawmany_save(
    HDV_from_rnn_shift[:36]+HDV_from_input_shift[:36],  filename, folder_path_fig)


# f_plot.drawmanyT(HDV_from_rnn[:25]+HDV_from_input[:25])
# f_plot.drawmanyT(HDV_from_rnn_shift[:36]+HDV_from_input_shift[:36])
# f_plot.drawmanyT(HDV_from_input_shift[:36])
# %%#查看外界3个输入，隐藏层输入
HDV_input = func.RNN_inputcells(nbins=24)
fig, axs = plt.subplots(1, 3, figsize=(17, 5))
new_x_range = (-180, 180)  # 新的x轴范围
y_range = (0, 2)  # y轴保持不变，根据数据实际高度设定
# 绘制第一个图像并添加颜色条
cax1 = axs[0].imshow(HDV_input[0].T, extent=[*new_x_range, *y_range], aspect='auto', origin='lower',
                     cmap='viridis')
fig.colorbar(cax1, ax=axs[0])
axs[0].set_title('速率输入')
axs[0].set_xticks(np.arange(-180, 181, 90))
axs[0].set_xlabel('输入角度(度)')
axs[0].set_ylabel('输入速率(cm/s)')
# axs[0].set_aspect('equal')
# 绘制第二个图像并添加颜色条
cax2 = axs[1].imshow(HDV_input[1].T, extent=[*new_x_range, *y_range], aspect='auto', origin='lower',
                     cmap='viridis')
fig.colorbar(cax2, ax=axs[1])
axs[1].set_title(r'方向输入 $cos\theta$')
axs[1].set_xticks(np.arange(-180, 181, 90))
axs[1].set_xlabel('输入角度(度)')
axs[1].set_ylabel('输入速率(cm/s)')
# 绘制第三个图像并添加颜色条
cax3 = axs[2].imshow(HDV_input[2].T, extent=[*new_x_range, *y_range], aspect='auto', origin='lower',
                     cmap='viridis')
cbar = fig.colorbar(cax3, ax=axs[2])
cbar.set_label('网络输入大小')  # 为最后一个子图的 colorbar 添加标题
axs[2].set_title(r'方向输入 $sin\theta$')
axs[2].set_xticks(np.arange(-180, 181, 90))
axs[2].set_xlabel('输入角度(度)')
axs[2].set_ylabel('输入速率(cm/s)')
# 调整布局以防止重叠
plt.tight_layout()
filename = data_name+'-' + '03out_input' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
sumHDV_input = np.load(os.path.join(
    HDV_input_dir, 'sumHDV_input.npy'), allow_pickle=True)
sumHDV_rnn = np.load(os.path.join(
    HDV_input_dir, 'sumHDV_rnn.npy'), allow_pickle=True)
plt.figure(figsize=(10, 10))
# plt.pcolormesh(sumHDV_rnn.T)
# plt.pcolormesh(sumHDV_input.T)
imshow = plt.imshow(sumHDV.T, origin='lower',
                    extent=[-180, 180, 0, 2], aspect='auto')

# 设置横纵坐标刻度
plt.xticks(np.arange(-180, 181, 60))  # 横轴从-180到180，每隔60度一个刻度
plt.yticks(np.arange(0, 2.1, 0.5))    # 纵轴从0到2，每隔0.5一个刻度
# plt.axis('equal')
plt.xlabel('角度差(度)')
plt.ylabel('速度(cm/s)')
colorbar = plt.colorbar(imshow)
colorbar.set_label('输入强度')
# plt.show()
plt.title('网格细胞接受到的所有输入')
filename = data_name+'-' + '1sumHDV' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# plt.show()
# %%
plt.figure(figsize=(10, 10))
imshow = plt.imshow(sumHDV_input.T, origin='lower',
                    extent=[-180, 180, 0, 2], aspect='auto')
# 设置横纵坐标刻度
plt.xticks(np.arange(-180, 181, 60))  # 横轴从-180到180，每隔60度一个刻度
plt.yticks(np.arange(0, 2.1, 0.5))    # 纵轴从0到2，每隔0.5一个刻度
# plt.axis('equal')
plt.xlabel('角度差(度)')
plt.ylabel('速度(cm/s)')
colorbar = plt.colorbar(imshow)
colorbar.set_label('输入强度')
plt.title('网格细胞接受到来自网络外的输入')
filename = data_name+'-' + '3sumHDV_input' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()

############ rwr#######
plt.figure(figsize=(10, 10))
imshow = plt.imshow(sumHDV_rnn.T, origin='lower',
                    extent=[-180, 180, 0, 2], aspect='auto')
# 设置横纵坐标刻度
plt.xticks(np.arange(-180, 181, 60))  # 横轴从-180到180，每隔60度一个刻度
plt.yticks(np.arange(0, 2.1, 0.5))    # 纵轴从0到2，每隔0.5一个刻度
# plt.axis('equal')
plt.xlabel('角度差(度)')
plt.ylabel('速度(cm/s)')
plt.title('网格细胞收到来自RNN隐藏单元的输入')
colorbar = plt.colorbar(imshow)
colorbar.set_label('输入强度')
filename = data_name+'-' + '3sumHDV_rnn' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
plt.figure(figsize=(10, 10))  # 画图##################################
plt.plot(line_2[1], label='180度', color='blue')
plt.plot(line_2[0], label='0度', color='red')

x = np.arange(mean_line_2.shape[1])

plt.plot(x, mean_line_2[0], label='角度随机平均值—0度', color='black')
plt.fill_between(x, mean_line_2[0] - std_line_2[0], mean_line_2[0] +
                 std_line_2[0], color='black', alpha=0.2, label='角度随机标准差—0度')

plt.plot(x, mean_line_2[1], label='角度随机平均值—180度', color='green')
plt.fill_between(x, mean_line_2[1] - std_line_2[1], mean_line_2[1] +
                 std_line_2[1], color='green', alpha=0.2, label='角度随机标准差—180度')
plt.legend()
plt.xticks(np.arange(0, 24, 5), labels=np.arange(0, 2.4, 0.5))  # 将0-20映射为0-2
plt.xlabel('速度(cm/s)')
plt.ylabel('输入强度')
plt.title('接受到的输入在不同方向上受速度的调谐')
filename = data_name+'-' + '2lines' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%#  标准的Vx
nbins = np.shape(sumHDV)[0]
prefect_vx = np.zeros((nbins, nbins))
for i in range(nbins):
    for j in range(nbins):
        v = j/(nbins)*2
        theta = i/(nbins)*2*np.pi-np.pi
        prefect_vx[i, j] = np.cos(theta)*v
plt.figure(figsize=(10, 10))
imshow2 = plt.imshow(prefect_vx.T, origin='lower',
                     extent=[-180, 180, 0, 2], aspect='auto')
# 设置横纵坐标刻度
plt.xticks(np.arange(-180, 181, 60))  # 横轴从-180到180，每隔60度一个刻度
plt.yticks(np.arange(0, 2.1, 0.5))    # 纵轴从0到2，每隔0.5一个刻度
# plt.axis('equal')
plt.xlabel('角度差(度)')
plt.ylabel('速度(cm/s)')
plt.title(r'$|V| \times  \cos\theta$ 输入')
colorbar = plt.colorbar(imshow2)
colorbar.set_label('输入强度')
# plt.show()
filename = data_name+'-' + 'HDV_Vx' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()

# %%#画两条线的斜率
diff_slop = np.load(os.path.join(
    HDV_input_dir, 'diff_slop.npy'), allow_pickle=True)
diff_slop_rand = np.load(os.path.join(
    HDV_input_dir, 'diff_slop_rand.npy'), allow_pickle=True)
plt.figure(figsize=(10, 10))  # 得分分布
n, bins, patches = plt.hist(diff_slop_rand, bins=10)
max_y = n.max()
plt.vlines(diff_slop, 0, max_y, colors='r', linewidth=2)
# plt.title('偏移角度是随机的')
plt.xlabel('相反方向上速度调谐斜率差')
plt.ylabel('数量')
plt.title('偏移角度随机时斜率差分布与真实情况对比')
filename = data_name+'-' + 'slop' + ".png"  # 如 "J
file_path = os.path.join(folder_path_fig, filename)
plt.savefig(file_path, dpi=300)  # dpi参数是可选的，它控制了图片的质
plt.close()
# %%
