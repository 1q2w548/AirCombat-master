import math
import numpy as np

# 三次态势评估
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


# 计算敌方下一时刻可能的81种位置
def calculate_position_variants(current_position, speed, pitch, heading, delta_t, angle_step=20, speed_step=20):
    positions = []
    for pitch_state in [-1, 0, 1]:
        for heading_state in [-1, 0, 1]:
            for speed_state in [-1, 0, 1]:
                adjusted_pitch = pitch + pitch_state * angle_step
                adjusted_heading = heading + heading_state * angle_step
                adjusted_speed = speed + speed_state * speed_step
                pitch_rad = np.radians(adjusted_pitch)
                heading_rad = np.radians(adjusted_heading)
                direction_vector = np.array([
                    np.cos(pitch_rad) * np.cos(heading_rad),
                    np.cos(pitch_rad) * np.sin(heading_rad),
                    np.sin(pitch_rad)
                ])
                displacement = adjusted_speed * delta_t * direction_vector
                next_position = current_position + displacement
                positions.append({
                    "position": next_position,
                    "pitch": adjusted_pitch,
                    "heading": adjusted_heading,
                    "speed": adjusted_speed
                })
    return positions


# 态势评估函数
def evaluate_position(v_1, v_2, angle_agent, angle_enemy, Ep, Et, h_1, h_2, φr):
    Sv12 = (v_1 / (2 * v_2)) * np.e ** (-abs(v_1 - 2 * v_2) / v_1)
    Sv21 = (v_2 / (2 * v_1)) * np.e ** (-abs(v_2 - 2 * v_1) / v_2)
    So12 = (2 * (v_1 / 600) * np.e ** (-abs(angle_agent) / (φr / 2))) if -30 <= angle_agent <= 30 else \
        (2 * (v_1 / 600) * (0.36 - ((abs(angle_agent - (φr / 2)) / (10 * (180 - (φr / 2)))))))
    So21 = (2 * (v_2 / 600) * np.e ** (-abs(angle_enemy) / (φr / 2))) if -30 <= angle_enemy <= 30 else \
        (2 * (v_2 / 600) * (0.36 - ((abs(angle_enemy - (φr / 2)) / (10 * (180 - (φr / 2)))))))
    Se1 = 1 if (Ep / Et >= 2) else (0.1 if (Ep / Et <= 0.5) else 1 + (0.9 * (Ep - 2 * Et)) / (1.5 * Et))
    Se2 = 1 if (Et / Ep >= 2) else (0.1 if (Et / Ep <= 0.5) else 1 + (0.9 * (Et - 2 * Ep)) / (1.5 * Ep))
    h_12 = h_1 - h_2
    Sh12 = 0.1 if (h_12 < -2000) else (0.9 if (h_12 > 2000) else 0.5 + 0.0002 * h_12)
    h_21 = h_2 - h_1
    Sh21 = 0.1 if (h_21 < -2000) else (0.9 if (h_21 > 2000) else 0.5 + 0.0002 * h_21)
    return np.array([Sv12, So12, Se1, Sh12]), np.array([Sv21, So21, Se2, Sh21])


# 权重矩阵
W_e = [[0.4, 0.3, 0.2, 0.1]]
agent = AirCombat(0, 500, 2000, 0, 0, 300)
φr = 60
Ep = 0.5 * (agent.speed ** 2) + 9.81 * agent.z
h_1 = agent.z


import numpy as np
import matplotlib.pyplot as plt

# 假设这些函数和变量已经定义

def progressive_screening(current_position, speed, pitch, heading, delta_t):
    positions = calculate_position_variants(current_position, speed, pitch, heading, delta_t)

    # 计算所有位置的态势值
    scores = []
    for pos_info in positions:
        angle_agent = agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                                   pos_info["pitch"], pos_info["heading"], pos_info["speed"]))
        angle_enemy = AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent)
        Et = 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2]
        _, S_e = evaluate_position(agent.speed, pos_info["speed"], angle_agent, angle_enemy, Ep, Et, h_1, pos_info["position"][2], φr)
        score = np.dot(W_e[0], S_e)
        scores.append(score)

    # 第一次筛选：选出态势得分最高的5个位置
    top_5_indices = np.argsort(scores)[-5:]
    top_5_positions = [positions[i] for i in top_5_indices]
    top_5_scores = [scores[i] for i in top_5_indices]

    # 绘制第一张图
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(scores)), scores, label="态势评估值")
    plt.scatter(top_5_indices, top_5_scores, color='red', label="Top 5 ")
    plt.xlabel("敌方位置 (0 - 26)",fontsize=14)
    plt.ylabel("态势评估值",fontsize=14)
    # plt.title("敌方位置与态势评估分数关系图")
    plt.legend()
    plt.show()

    # 第二次筛选：细化到5 * 27个点，选出3个
    refined_positions = []
    for pos_info in top_5_positions:
        refined_positions.extend(calculate_position_variants(pos_info["position"], pos_info["speed"],
                                                             pos_info["pitch"], pos_info["heading"], delta_t, 10, 10))

    refined_scores = []
    for pos_info in refined_positions:
        angle_agent = agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                                   pos_info["pitch"], pos_info["heading"], pos_info["speed"]))
        angle_enemy = AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent)
        Et = 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2]
        _, S_e = evaluate_position(agent.speed, pos_info["speed"], angle_agent, angle_enemy, Ep, Et, h_1, pos_info["position"][2], φr)
        score = np.dot(W_e[0], S_e)
        refined_scores.append(score)

    top_3_indices = np.argsort(refined_scores)[-3:]
    top_3_positions = [refined_positions[i] for i in top_3_indices]
    top_3_scores = [refined_scores[i] for i in top_3_indices]

    # 绘制第二张图
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(refined_scores)), refined_scores, label="态势评估值")
    plt.scatter(top_3_indices, top_3_scores, color='red', label="Top 3 ")
    plt.xlabel("敌方位置 (0 - {})".format(len(refined_scores) - 1),fontsize=14)
    plt.ylabel("态势评估值",fontsize=14)
    # plt.title("敌方位置与态势评估分数关系图")
    plt.legend()
    plt.show()

    # 最终筛选：从3 * 27个点中选出一个最佳位置
    final_positions = []
    for pos_info in top_3_positions:
        final_positions.extend(calculate_position_variants(pos_info["position"], pos_info["speed"],
                                                           pos_info["pitch"], pos_info["heading"], delta_t, 5, 5))

    final_scores = []
    for pos_info in final_positions:
        angle_agent = agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                                   pos_info["pitch"], pos_info["heading"], pos_info["speed"]))
        angle_enemy = AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent)
        Et = 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2]
        _, S_e = evaluate_position(agent.speed, pos_info["speed"], angle_agent, angle_enemy, Ep, Et, h_1, pos_info["position"][2], φr)
        score = np.dot(W_e[0], S_e)
        final_scores.append(score)

    best_index = np.argmax(final_scores)
    best_position = final_positions[best_index]
    best_score = final_scores[best_index]

    # 绘制第三张图
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(final_scores)), final_scores, label="态势评估值")
    plt.scatter([best_index], [best_score], color='red', label="最大态势值")
    plt.xlabel("敌方位置 (0 - {})".format(len(final_scores) - 1),fontsize=14)
    plt.ylabel("态势评估值",fontsize=14)
    # plt.title("敌方位置与态势评估分数关系图")
    plt.legend()
    plt.show()

    return best_position

# 获取最佳敌方位置
current_position = np.array([0, 500, 1000])
speed = 300
pitch = 0
heading = 0
delta_t = 1
best_position = progressive_screening(current_position, speed, pitch, heading, delta_t)

# 计算并输出最佳位置的态势评估得分
opponent = AirCombat(best_position["position"][0], best_position["position"][1], best_position["position"][2],
                     best_position["pitch"], best_position["heading"], best_position["speed"])
angle_agent = agent.target_angle(opponent)
angle_enemy = opponent.target_angle(agent)
Et = 0.5 * (opponent.speed ** 2) + 9.81 * opponent.z
_, S_e = evaluate_position(agent.speed, opponent.speed, angle_agent, angle_enemy, Ep, Et, h_1, opponent.z, φr)
max_score = np.dot(W_e[0], S_e)

print(f"敌方态势评估值最大的点：位置={best_position['position']}, 俯仰角={best_position['pitch']}, 航向角={best_position['heading']}, 速度={best_position['speed']}")
print(f"最大评估分数：{max_score}")


# # 获取所有组合
# def progressive_screening(current_position, speed, pitch, heading, delta_t):
#     positions = calculate_position_variants(current_position, speed, pitch, heading, delta_t)
#
#     # 第一次筛选：选出态势得分最高的5个位置
#     top_5_positions = sorted(
#         positions,
#         key=lambda pos_info: np.dot(W_e[0], evaluate_position(
#             agent.speed, pos_info["speed"],
#             agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
#                                          pos_info["pitch"], pos_info["heading"], pos_info["speed"])),
#             AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
#                       pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent),
#             Ep, 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2], h_1, pos_info["position"][2], φr
#         )[1]))[-5:]
#
#     # 第二次筛选：细化到5 * 27个点，选出3个
#     refined_positions = []
#     for pos_info in top_5_positions:
#         refined_positions.extend(calculate_position_variants(pos_info["position"], pos_info["speed"],
#                                                              pos_info["pitch"], pos_info["heading"], delta_t, 10, 10))
#     top_3_positions = sorted(
#         refined_positions,
#         key=lambda pos_info: np.dot(W_e[0], evaluate_position(
#             agent.speed, pos_info["speed"],
#             agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
#                                          pos_info["pitch"], pos_info["heading"], pos_info["speed"])),
#             AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
#                       pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent),
#             Ep, 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2], h_1, pos_info["position"][2], φr
#         )[1]))[-3:]
#
#     # 最终筛选：从3 * 27个点中选出一个最佳位置
#     final_positions = []
#     for pos_info in top_3_positions:
#         final_positions.extend(calculate_position_variants(pos_info["position"], pos_info["speed"],
#                                                            pos_info["pitch"], pos_info["heading"], delta_t, 5, 5))
#
#     best_position = max(
#         final_positions,
#         key=lambda pos_info: np.dot(W_e[0], evaluate_position(
#             agent.speed, pos_info["speed"],
#             agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
#                                          pos_info["pitch"], pos_info["heading"], pos_info["speed"])),
#             AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
#                       pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent),
#             Ep, 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2], h_1, pos_info["position"][2], φr
#         )[1]))
#
#     return best_position
#
#
# # 获取最佳敌方位置
# current_position = np.array([0, 500, 1000])
# speed = 300
# pitch = 0
# heading = 0
# delta_t = 1
# best_position = progressive_screening(current_position, speed, pitch, heading, delta_t)
#
# # 计算并输出最佳位置的态势评估得分
# opponent = AirCombat(best_position["position"][0], best_position["position"][1], best_position["position"][2],
#                      best_position["pitch"], best_position["heading"], best_position["speed"])
# angle_agent = agent.target_angle(opponent)
# angle_enemy = opponent.target_angle(agent)
# Et = 0.5 * (opponent.speed ** 2) + 9.81 * opponent.z
# _, S_e = evaluate_position(agent.speed, opponent.speed, angle_agent, angle_enemy, Ep, Et, h_1, opponent.z, φr)
# max_score = np.dot(W_e[0], S_e)
#
# print(f"敌方态势评估值最大的点：位置={best_position['position']}, 俯仰角={best_position['pitch']}, 航向角={best_position['heading']}, 速度={best_position['speed']}")
# print(f"最大评估分数：{max_score}")
