import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker

# 设置全局字体 (Times New Roman, 符合学术期刊标准)
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14
plt.rcParams['axes.linewidth'] = 1.5  # 坐标轴加粗，提高清晰度

# 加载CSV数据 - MaxMembership对战数据
csv_file = 'WAMSA_vs_MaxMembership_battle_records.csv'
df = pd.read_csv(csv_file)

# 获取Battle_Result列 (红方WAMSA的战斗结果)
battle_results_agent = df['Battle_Result']

# 计算蓝方MaxMembership的战斗结果
battle_results_enemy = []
for result in battle_results_agent:
    if result == 1:
        battle_results_enemy.append(0)  # 红方获胜，蓝方失败
    elif result == 0:
        battle_results_enemy.append(1)  # 红方失败，蓝方获胜
    else:  # result == 0.5:
        battle_results_enemy.append(0.5)  # 平局
battle_results_enemy = pd.Series(battle_results_enemy)

# 滑动窗口大小
window_size = 75

# 创建滑动窗口函数
def calculate_win_rate_window(results, window_size):
    win_rates = []
    for i in range(len(results)):
        start_idx = max(0, i - window_size + 1)
        window_results = results[start_idx:i+1]
        wins = sum(r == 1 for r in window_results)
        draws = sum(r == 0.5 for r in window_results)
        win_rate = (wins + 0.5 * draws) / len(window_results)
        win_rates.append(win_rate)
    return win_rates

# 计算滑动窗口胜率
smoothed_win_rate_agent = calculate_win_rate_window(battle_results_agent, window_size)
smoothed_win_rate_enemy = calculate_win_rate_window(battle_results_enemy, window_size)

# 创建图表
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111)

# 颜色方案 - 修改部分
red_color = '#C8102E'  # 学术风格红色
blue_color = '#0033A0'  # 学术风格蓝色 (与TOPSIS保持一致)

# 绘制主要曲线 - 修改部分
agent_line, = ax.plot(df['Episode_ID'], smoothed_win_rate_agent, color=red_color,
                     linestyle='-', linewidth=2.5, label='Red-WAMSA')
enemy_line, = ax.plot(df['Episode_ID'], smoothed_win_rate_enemy, color=blue_color,
                     linestyle='-', linewidth=2.5, label='Blue-MaxMembership')

# 添加网格线 - 使用点线和较低的透明度
ax.grid(True, linestyle=':', linewidth=0.7, alpha=0.6)

# 自定义轴和标签
ax.set_xlabel('Episode', fontsize=14, labelpad=8)
ax.set_ylabel('Win Rate', fontsize=14, labelpad=8)
ax.set_title('Win Rate in Multi-Agent Situation Assessment', fontsize=16, fontweight='bold', pad=10)

# 设置轴范围和刻度
ax.set_xlim(df['Episode_ID'].min(), df['Episode_ID'].max())
ax.set_ylim(0, 1)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))

# 格式化刻度
ax.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))

# 移除上方和右侧的边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 创建无框图例
legend = ax.legend(handles=[agent_line, enemy_line],
                  loc='upper right',
                  frameon=False,
                  fontsize=12)

# 调整布局
plt.tight_layout()

# 保存为高分辨率PNG格式
plt.savefig('WAMSA_vs_MaxMembership_win_rate_comparison.png', bbox_inches='tight', dpi=300)

plt.show()