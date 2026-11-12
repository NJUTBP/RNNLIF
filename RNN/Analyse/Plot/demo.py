import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['SimHei', 'Times New Roman']
plt.rcParams['font.size'] = 14
plt.rcParams['axes.unicode_minus'] = False

bins = 24
v = np.linspace(2, 0, 24)
theta = np.linspace(0, 360-360/24, 24)/180*np.pi-np.pi
theta2 = np.linspace(0, 360-360/24, 24)-180
sin = np.cos(theta)
result = np.outer(v, sin)
# 示例数据
# theta = np.linspace(0, 23, 24)  # 横坐标列表


# 创建图像
plt.figure(figsize=(6, 6))

# 使用 extent 设置坐标范围
plt.imshow(result, extent=[theta2[0], theta2[-1], v[-1], v[0]], aspect='auto')

# 设置横纵坐标刻度和标签（减少刻度数量）
step = 6  # 每隔 4 个刻度显示一个标签
plt.xticks(theta2[::step], labels=[
           f'{t:.1f}' for t in theta2[::step]])  # 横坐标, rotation=45
plt.yticks(v[::step], labels=[f'{val:.1f}' for val in v[::step]])  # 纵坐标

# 添加 colorbar
plt.colorbar()
plt.title(r'$V \cdot \cos(\theta)$', fontsize=14)
# 添加标签
plt.xlabel(r'$\theta$', fontsize=14)
plt.ylabel('V')

# 显示图像
plt.show()
