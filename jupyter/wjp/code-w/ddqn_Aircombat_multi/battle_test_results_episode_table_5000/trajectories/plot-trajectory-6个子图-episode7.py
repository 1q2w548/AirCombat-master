import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.ticker as ticker

# 1. 读取 CSV 文件
df = pd.read_csv('episode_9_trajectory.csv')

# 2. 预先定义要展示的时间步（仿真步数）
time_steps = [50, 200, 400, 600, 800, 1000]
subfig_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

# 3. 设置学术化风格
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 12,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "axes.linewidth": 1.3  # 加粗坐标轴
})

# 4. 固定红队和蓝队的颜色、线型以及起点标记
red_colors = ["firebrick", "darkred"]
blue_colors = ["navy", "royalblue"]
red_linestyles = ["solid", "dashed"]
blue_linestyles = ["solid", "dashed"]
markers = ['o', 's', '^', 'D']  # 用于起点标记，循环使用

# 5. 创建 2×3 的子图布局
fig = plt.figure(figsize=(16, 8))
plt.suptitle('Multi-Agent Flight Trajectories at Different Simulation Steps',
             fontsize=18, fontweight='bold', y=0.97)

# 用于记录红/蓝队在当前子图的绘图次数，以分配颜色和线型
def get_plot_style(team, red_count, blue_count):
    """根据团队和计数器，返回颜色、线型、计数器更新后的值。"""
    if team == "Red":
        color = red_colors[red_count % 2]
        linestyle = red_linestyles[red_count % 2]
        red_count += 1
    elif team == "Blue":
        color = blue_colors[blue_count % 2]
        linestyle = blue_linestyles[blue_count % 2]
        blue_count += 1
    else:
        color = 'black'
        linestyle = 'solid'
    return color, linestyle, red_count, blue_count

# 6. 逐个时间步绘制子图
for idx, t_end in enumerate(time_steps):
    ax = fig.add_subplot(2, 3, idx + 1, projection='3d')

    # 筛选出当前时间步内的数据
    df_sub = df[df['Step'] <= t_end]
    # 获取所有智能机ID
    agent_ids = df_sub['AgentID'].unique()

    # 重置红/蓝队绘图计数
    red_count = 0
    blue_count = 0

    # 遍历每个智能机并绘制轨迹
    for i, agent_id in enumerate(agent_ids):
        agent_data = df_sub[df_sub['AgentID'] == agent_id]
        if agent_data.empty:
            continue
        team = agent_data['Team'].iloc[0]

        # 根据团队分配颜色和线型
        color, linestyle, red_count, blue_count = get_plot_style(team, red_count, blue_count)

        # 选择 marker（循环使用）
        marker = markers[i % len(markers)]

        # 修改图例标签：移除 "exp" 前缀
        label_parts = agent_id.split('_', 1) # Split only once at the first underscore
        if len(label_parts) > 1 and label_parts[0].startswith('exp'):
            legend_label = label_parts[1] # Take the part after the first underscore
        else:
            legend_label = agent_id # Keep original agent_id if no "exp" prefix

        # 绘制轨迹
        ax.plot(agent_data['X'], agent_data['Y'], agent_data['Z'],
                color=color, linestyle=linestyle, alpha=0.7,
                label=legend_label if idx == 0 else None)  # 仅在第一个子图显示图例

        # 绘制起点标记
        ax.scatter(agent_data['X'].iloc[0],
                   agent_data['Y'].iloc[0],
                   agent_data['Z'].iloc[0],
                   color=color, marker=marker, s=80)

    # 设置坐标轴标签
    ax.set_xlabel('X (m)', labelpad=8)
    ax.set_ylabel('Y (m)', labelpad=8)
    ax.set_zlabel('Z (m)', labelpad=8)

    # 设置子图标题
    ax.set_title(f'Trajectory up to {t_end} Steps',
                 fontsize=14, fontweight='bold', pad=10)

    # 在左下角添加子图标注 (a), (b), ...
    ax.text2D(0.01, 0.90, subfig_labels[idx], transform=ax.transAxes,
              fontsize=14, fontweight='bold', color='black')

    # 美化坐标轴
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.zaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.grid(True, linestyle='--', linewidth=0.7, alpha=0.6)

    # 设置观察角度 (可根据需要调整 elev/azim)
    ax.view_init(elev=30, azim=-120)

    # 在第一个子图中添加图例
    if idx == 0:
        ax.legend(loc='upper right', frameon=False, fontsize=10)

# 调整子图与边缘、标题之间的间距
plt.subplots_adjust(left=0.05, right=0.95, top=0.90, bottom=0.08,
                    wspace=0.20, hspace=0.25)

plt.show()
