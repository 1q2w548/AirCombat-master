import math
import numpy as np

# 单次态势评估

# 战斗机类，包含坐标、俯仰角、航向角和速度
class AirCombat:
    def __init__(self, x, y, z, gamma, fai_v, speed):
        self.x = x
        self.y = y
        self.z = z
        self.gamma = gamma  # 俯仰角
        self.fai_v = fai_v  # 航向角
        self.speed = speed

    @staticmethod
    def distance(agent, opponent):
        # 计算两架飞机的三维欧氏距离
        return np.sqrt((agent.x - opponent.x) ** 2 + (agent.y - opponent.y) ** 2 + (agent.z - opponent.z) ** 2)

    def target_angle(self, opponent):
        # 计算攻击角
        value = ((opponent.x - self.x) * math.cos(self.gamma) * math.sin(self.fai_v)
                 + (opponent.y - self.y) * math.cos(self.gamma) * math.cos(self.fai_v)
                 + (opponent.z - self.z) * math.sin(self.gamma)) / AirCombat.distance(self, opponent)
        value = max(min(value, 1), -1)  # 限制在[-1, 1]范围内
        target_angle = math.acos(value)
        return np.abs(target_angle)


# 计算敌方下一时刻可能的27种位置
def calculate_position_variants(current_position, speed, pitch, heading, delta_t, angle_step=20, speed_step=20):
    # 保存所有81种可能的下一时刻位置和对应的角度与速度信息
    positions = []

    # 定义状态增量：-1表示减小，0表示不变，1表示加大
    for pitch_state in [-1, 0, 1]:
        for heading_state in [-1, 0, 1]:
            for speed_state in [-1, 0, 1]:
    # for pitch_state in [0, 0, 0]:
    #      for heading_state in [0, 0, 0]:
    #         for speed_state in [0, 0, 0]:
                # 根据状态增量调整俯仰角、航向角和速度
                adjusted_pitch = pitch + pitch_state * angle_step
                adjusted_heading = heading + heading_state * angle_step
                adjusted_speed = speed + speed_state * speed_step

                # 将角度转化为弧度
                pitch_rad = np.radians(adjusted_pitch)
                heading_rad = np.radians(adjusted_heading)

                # 计算方向向量
                direction_vector = np.array([
                    np.cos(pitch_rad) * np.cos(heading_rad),
                    np.cos(pitch_rad) * np.sin(heading_rad),
                    np.sin(pitch_rad)
                ])

                # 计算位移
                displacement = adjusted_speed * delta_t * direction_vector

                # 计算下一时刻位置
                next_position = current_position + displacement
                # next_position = current_position

                # 将位置和对应的参数保存到列表中
                positions.append({
                    "position": next_position,
                    "pitch": adjusted_pitch,
                    "heading": adjusted_heading,
                    "speed": adjusted_speed
                })

    return positions


# 态势评估函数
def evaluate_position(v_1, v_2, angle_agent, angle_enemy, Ep, Et, h_1, h_2, φr):
    # 速度态势评估
    Sv12 = (v_1 / (2 * v_2)) * np.e ** (-abs(v_1 - 2 * v_2) / v_1)
    Sv21 = (v_2 / (2 * v_1)) * np.e ** (-abs(v_2 - 2 * v_1) / v_2)

    # 角度态势评估
    So12 = (2 * (v_1 / 600) * np.e ** (-abs(angle_agent) / (φr / 2))) if -30 <= angle_agent <= 30 else \
        (2 * (v_1 / 600) * (0.36 - ((abs(angle_agent - (φr / 2)) / (10 * (180 - (φr / 2)))))))
    So21 = (2 * (v_2 / 600) * np.e ** (-abs(angle_enemy) / (φr / 2))) if -30 <= angle_enemy <= 30 else \
        (2 * (v_2 / 600) * (0.36 - ((abs(angle_enemy - (φr / 2)) / (10 * (180 - (φr / 2)))))))

    # 能量态势评估
    Se1 = 1 if (Ep / Et >= 2) else (0.1 if (Ep / Et <= 0.5) else 1 + (0.9 * (Ep - 2 * Et)) / (1.5 * Et))
    Se2 = 1 if (Et / Ep >= 2) else (0.1 if (Et / Ep <= 0.5) else 1 + (0.9 * (Et - 2 * Ep)) / (1.5 * Ep))

    # 高度态势评估
    h_12 = h_1 - h_2
    Sh12 = 0.1 if (h_12 < -2000) else (0.9 if (h_12 > 2000) else 0.5 + 0.0002 * h_12)
    h_21 = h_2 - h_1
    Sh21 = 0.1 if (h_21 < -2000) else (0.9 if (h_21 > 2000) else 0.5 + 0.0002 * h_21)

    return np.array([Sv12, So12, Se1, Sh12]), np.array([Sv21, So21, Se2, Sh21])


# 权重矩阵
W_e = [[0.4, 0.3, 0.2, 0.1]]

# 我方当前状态信息
agent = AirCombat(0, 500, 1000, 0, 0, 300)
φr = 60  # 攻击角范围
Ep = 0.5 * (agent.speed ** 2) + 9.81 * agent.z
h_1 = agent.z

# 获取敌方下一时刻位置的所有组合
current_position = np.array([0, 500, 2000])
speed = 300
pitch = 0
heading = 0
delta_t = 1

positions = calculate_position_variants(current_position, speed, pitch, heading, delta_t)

# # 初始化最大态势分数
# max_score = -np.inf
# best_position = None
#
# # 遍历所有敌方位置，计算评估分数
# for pos_info in positions:
#     opponent = AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
#                          pos_info["pitch"], pos_info["heading"], pos_info["speed"])
#
#     # 计算攻击角
#     angle_agent = agent.target_angle(opponent)
#     angle_enemy = opponent.target_angle(agent)
#
#     # 动态计算敌方能量 Et
#     Et = 0.5 * (opponent.speed ** 2) + 9.81 * opponent.z
#
#     # 计算态势评估值
#     S, S_e = evaluate_position(agent.speed, opponent.speed, angle_agent, angle_enemy, Ep, Et, h_1, opponent.z, φr)
#
#     # 计算敌方评估分数
#     score2 = np.dot(W_e[0], S_e)
#
#     # 更新最大分数和最佳位置
#     if score2 > max_score:
#         max_score = score2
#         best_position = pos_info
#
#
#
#
#
# # 输出最大评估分数和对应的敌方位置
# print(f"敌方态势评估值最大的点：位置={best_position['position']}, 俯仰角={best_position['pitch']}, 航向角={best_position['heading']}, 速度={best_position['speed']}")
# print(f"最大评估分数：{max_score}")


import numpy as np
import matplotlib.pyplot as plt

# 初始化最大态势分数
max_score = -np.inf
best_position = None

# 用于保存位置和对应的态势值
scores = []

# 遍历所有敌方位置，计算评估分数
for idx, pos_info in enumerate(positions):
    opponent = AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                         pos_info["pitch"], pos_info["heading"], pos_info["speed"])

    # 计算攻击角
    angle_agent = agent.target_angle(opponent)
    angle_enemy = opponent.target_angle(agent)

    # 动态计算敌方能量 Et
    Et = 0.5 * (opponent.speed ** 2) + 9.81 * opponent.z

    # 计算态势评估值
    S, S_e = evaluate_position(agent.speed, opponent.speed, angle_agent, angle_enemy, Ep, Et, h_1, opponent.z, φr)

    # 计算敌方评估分数
    score2 = np.dot(W_e[0], S_e)

    # 保存当前敌方位置和评估分数
    scores.append((idx, score2))

    # 更新最大分数和最佳位置
    if score2 > max_score:
        max_score = score2
        best_position = pos_info

# 输出最大评估分数和对应的敌方位置
print(f"敌方态势评估值最大的点：位置={best_position['position']}, 俯仰角={best_position['pitch']}, 航向角={best_position['heading']}, 速度={best_position['speed']}")
print(f"最大评估值：{max_score}")

# 提取位置索引和对应的评估分数
positions_idx = [score[0] for score in scores]
score_values = [score[1] for score in scores]

# 使用matplotlib绘图
plt.figure(figsize=(10, 6))
plt.plot(positions_idx, score_values, label="态势评估值")

# 标记最大评估分数的位置
max_position_idx = positions_idx[np.argmax(score_values)]
plt.scatter(max_position_idx, max_score, color='r', label="最大态势值")  # 红色标记最大值


# 设置图表标题和标签
# plt.title("敌方位置与态势评估分数", fontsize=14)
# plt.ylim(0.47, 0.6)
plt.xlabel("敌方位置 (0-26)", fontsize=14)
plt.ylabel("态势评估值", fontsize=14)
# plt.grid(True)
plt.legend()

# 显示图表
plt.show()
