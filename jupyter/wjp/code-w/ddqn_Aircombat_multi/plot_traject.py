import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.ticker as ticker
import re

# ==============================
# 1. 全局样式设置
# ==============================
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "Times New Roman",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 14,
    "axes.linewidth": 1.5,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.5
})

# ==============================
# 2. 配置参数 - 可以修改这里来适应不同文件
# ==============================
# 文件路径配置
csv_file_path = 'battle_test_results_table/trajectories/episode_1_trajectory.csv'
title_suffix = "WAMSA vs TOPSIS (Table Init)"  # 可以修改标题

# ==============================
# 3. 读取 & 处理 3D 轨迹数据
# ==============================
df_traj = pd.read_csv(csv_file_path)
max_step = 6000
df_traj = df_traj[df_traj['Step'] <= max_step]

# 固定红队和蓝队的颜色和线型
red_colors = ["firebrick", "darkred"]
blue_colors = ["navy", "royalblue"]
red_linestyles = ["solid", "dashed"]
blue_linestyles = ["solid", "dashed"]

markers = ['o', 's', '^', 'D']  # 起点标记
agent_ids = df_traj['AgentID'].unique()

# ==============================
# 4. 创建画布
# ==============================
fig = plt.figure(figsize=(10, 8))
ax1 = fig.add_subplot(111, projection='3d')

red_index = 0
blue_index = 0

for i, agent_id in enumerate(agent_ids):
    agent_data = df_traj[df_traj['AgentID'] == agent_id]
    if agent_data.empty:
        continue

    # 通用的前缀处理 - 去除exp数字_前缀
    display_id = re.sub(r'exp\d+_', '', agent_id)

    team = agent_data['Team'].iloc[0]
    if team == "Red":
        color = red_colors[red_index % 2]
        linestyle = red_linestyles[red_index % 2]
        red_index += 1
    elif team == "Blue":
        color = blue_colors[blue_index % 2]
        linestyle = blue_linestyles[blue_index % 2]
        blue_index += 1
    else:
        color = 'black'
        linestyle = 'solid'

    marker = markers[i % len(markers)]

    # 绘制轨迹
    ax1.plot(agent_data['X'], agent_data['Y'], agent_data['Z'],
             color=color, linestyle=linestyle, linewidth=2, alpha=0.7,
             label=f"{display_id}")

    # 绘制起点标记
    ax1.scatter(agent_data['X'].iloc[0],
                agent_data['Y'].iloc[0],
                agent_data['Z'].iloc[0],
                color=color, marker=marker, s=80)

# 绘制终点标记
for i, agent_id in enumerate(agent_ids):
    agent_data = df_traj[df_traj['AgentID'] == agent_id]
    if agent_data.empty:
        continue

    team = agent_data['Team'].iloc[0]
    if team == "Red":
        color = red_colors[(i // 2) % 2] if i < 2 else red_colors[1]
    else:
        color = blue_colors[(i // 2) % 2] if i >= 2 else blue_colors[1]

    # 绘制终点标记
    ax1.scatter(agent_data['X'].iloc[-1],
                agent_data['Y'].iloc[-1],
                agent_data['Z'].iloc[-1],
                color=color, marker='X', s=100, alpha=0.8)

ax1.set_xlabel('X (m)', labelpad=8)
ax1.set_ylabel('Y (m)', labelpad=8)
ax1.set_zlabel('Z (m)', labelpad=8)
ax1.set_title(f'3D Flight Trajectories - {title_suffix}', pad=10)
ax1.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
ax1.zaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
ax1.grid(True, linestyle=':', linewidth=0.7, alpha=0.6)
ax1.legend(loc='upper right', frameon=False)

plt.tight_layout()
plt.show()