import math
import numpy as np
import os
import random
import torch
import numpy as np
from PIL import Image
import time
import pickle
import matplotlib.pyplot as plt
from matplotlib import style
from scipy.integrate import odeint
from mpl_toolkits.mplot3d import Axes3D
import math
import copy
import pandas as pd
import csv
import time
import matplotlib

"""
三次细粒度控制
一个专家算法一个态势评估方法
一个专家算法一个态势评估方法
一个专家算法一个态势评估方法
一个专家算法一个态势评估方法
空战环境
引入态势评估,使用稠密奖励
"""
style.use("ggplot")
CONTROL1_MAX = 3  # 对应最大速度变化量为39.24m/s2 类似于加速度
CONTROL1_MIN = -3  # 力的影响
OVERLOAD_MAX = 3  # 最大负载 向上飞
OVERLOAD_MIN = -3  # 最小负载G 向下飞
speed_MIN = 260  # 最低速度
speed_MAX = 600  # 最大速度
t = np.linspace(0, 1, 20)  # 产生50个点
dt = t[1] - t[0]  # dt计算差分
g = 9.81  # 重力加速度
φr = 60
"""
设置奖励大小
"""
PERISH_TOGETHER = 1  # 同归于尽得分
SHOOT_REWARD = 100  # 击落得分
ENEMY_PENALITY = 60  # 被敌机击落惩罚
jump_into_earth = 100  # 坠机的惩罚
MOVE_PENALITY = 0.3  # 移动损失(可以接受的最小态势值)
def min_best(X):
    for i in range(len(X)):
        X[i] = max(X) - X[i]
    return X


# 归一化程序
def standard(X):
    xmin = X.min(axis=0)
    xmax = X.max(axis=0)
    xmaxmin = xmax - xmin
    n, m = X.shape
    for i in range(n):
        for j in range(m):
            if xmaxmin[j] == 0:
                X[i, j] = 0.001
            else:
                X[i, j] = (X[i, j] - xmin[j]) / (xmaxmin[j])
    return X

# 战斗机类，包含坐标、俯仰角、航向角和速度
class AirCombat:
    def __init__(self, x, y, z, gamma, fai_v, speed):
        self.x = x
        self.y = y
        self.z = z
        self.gamma = gamma  # 俯仰角
        self.fai_v = fai_v  # 航向角
        self.speed = speed
        self.control1 = 0
        self.control2 = 0
        self.control3 = 0
        self.CAPTURE_DIST = 2000
        self.CAPTURE_ANGLE = np.pi / 12
        self.speed = 300
        self.K = 0
        self.position = np.empty((0, 6))
        self.MAX_STEPS = 1000
        self.trc_x = []
        self.trc_y = []
        self.trc_z = []
        self.trc_gamma = []
        self.trc_fai_v = []
        self.trc_v = []
        self.action_dim = 27
        self.state_dim = 5
        self.my_matrix1 = pd.DataFrame(columns=range(4))
        self.reward = 0
        self.action_bound = 1  # 动作的最大范围
        self.agent = None
        self.enemy = None
        self.bound_low = np.array([-3, -3, -np.pi])
        self.bound_high = np.array([3, 3, np.pi])
        # 生成随机种子数，方便重复实验

    def seed(self, seed=None):
        np.random.seed(seed)
        # 是否好的开局

    def is_good_start(self, opponent):
        both_fire = self.check_both_can_fire(opponent)
        return not both_fire

        # 是否都能开火

    def check_both_can_fire(self, opponent):  # 验证双方是否都能开火
        agent_can_fire = AirCombat.is_able_to_fire(self, opponent)
        opponent_can_fire = AirCombat.is_able_to_fire(opponent, self)
        return agent_can_fire or opponent_can_fire

    def is_able_to_fire(self, opponent):  # 真正的开火条件
        return AirCombat.is_within_capture_dist(self, opponent) and AirCombat.is_within_capture_angle(self, opponent)

    def is_within_capture_dist(self, opponent):
        return AirCombat.distance(self, opponent) < self.CAPTURE_DIST  # 有没有达到攻击距离

    def is_within_capture_angle(self, opponent):
        # 攻击角小于在攻击范围内时开火
        target_angle = self.target_angle(opponent)
        return np.abs(target_angle) < self.CAPTURE_ANGLE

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

    def action(self, choise):
        if isinstance(choise, np.ndarray):
            # print(choise)
            nx, nz, guanzhuan = choise  # 解构操作
            self.move(nx, nz, guanzhuan)
        else:
            if choise == 0:
                self.move(0, 0, 0)
            elif choise == 1:
                self.move(0, 0, 2)
            elif choise == 2:
                self.move(0, 2, 0)
            elif choise == 3:
                self.move(0, 2, 2)
            elif choise == 4:
                self.move(2, 0, 0)
            elif choise == 5:
                self.move(2, 0, 1)
            elif choise == 6:
                self.move(2, 2, 0)
            elif choise == 7:
                self.move(2, 2, 2)
            elif choise == 8:
                self.move(0, 0, -2)
            elif choise == 9:
                self.move(0, -2, 0)
            elif choise == 10:
                self.move(0, -2, -2)
            elif choise == 11:
                self.move(-2, 0, 0)
            elif choise == 12:
                self.move(-2, 0, -2)
            elif choise == 13:
                self.move(-2, -2, 0)
            elif choise == 14:
                self.move(2, 2, -2)
            elif choise == 15:
                self.move(2, -2, 2)
            elif choise == 16:
                self.move(2, 1, -2)
            elif choise == 17:
                self.move(-2, 2, 2)
            elif choise == 18:
                self.move(-2, 2, -2)
            elif choise == 19:
                self.move(-2, -2, 2)
            elif choise == 20:
                self.move(-2, -2, -2)
            elif choise == 21:
                self.move(0, 2, -2)
            elif choise == 22:
                self.move(0, -2, 2)
            elif choise == 23:
                self.move(2, 0, -2)
            elif choise == 24:
                self.move(2, -2, 0)
            elif choise == 25:
                self.move(-2, 2, 0)
            elif choise == 26:
                self.move(-2, 0, 2)
    def move(self, control1, control2, control3):
        self.control1 = control1
        self.control2 = control2
        self.control3 = (np.pi / 12 * control3)

        if self.control1 < CONTROL1_MIN:
            self.control1 = CONTROL1_MIN
        elif self.control1 >= CONTROL1_MAX:
            self.control1 = CONTROL1_MAX

        if self.control2 < OVERLOAD_MIN:
            self.control2 = OVERLOAD_MIN
        elif self.control2 >= OVERLOAD_MAX:
            self.control2 = OVERLOAD_MAX

        tspan = [t[0], t[1]]
        po = odeint(AirCombat.dmove2, (self.speed, self.gamma, self.fai_v), tspan,
                    args=([self.control1, self.control2, self.control3],))
        self.speed, self.gamma, self.fai_v = po[1, :]

        # 速度限制
        if self.speed < speed_MIN:
            self.speed = speed_MIN
        if self.speed > speed_MAX:
            self.speed = speed_MAX
        # y轴方向是航向角的方向
        dx = self.speed * np.cos(self.gamma) * np.sin(self.fai_v) * dt
        dy = self.speed * np.cos(self.gamma) * np.cos(self.fai_v) * dt
        dz = self.speed * np.sin(self.gamma) * dt

        self.x = self.x + dx
        self.y = self.y + dy
        self.z = self.z + dz
        self.position = np.vstack((self.position, [self.x, self.y, self.z, self.speed, self.gamma, self.fai_v]))


    def move2(self, control1, control2, control3):
        self.control1 += control1
        self.control2 += control2
        self.control3 += (np.pi / 12 * control3)

        if self.control1 < CONTROL1_MIN:
            self.control1 = CONTROL1_MIN
        elif self.control1 >= CONTROL1_MAX:
            self.control1 = CONTROL1_MAX

        if self.control2 < OVERLOAD_MIN:
            self.control2 = OVERLOAD_MIN
        elif self.control2 >= OVERLOAD_MAX:
            self.control2 = OVERLOAD_MAX

        tspan = [t[0], t[1]]
        po = odeint(AirCombat.dmove2, (self.speed, self.gamma, self.fai_v), tspan,
                    args=([self.control1, self.control2, self.control3],))
        self.speed, self.gamma, self.fai_v = po[1, :]

        # 速度限制
        if self.speed < speed_MIN:
            self.speed = speed_MIN
        if self.speed > speed_MAX:
            self.speed = speed_MAX
        # y轴方向是航向角的方向
        dx = self.speed * np.cos(self.gamma) * np.sin(self.fai_v) * dt
        dy = self.speed * np.cos(self.gamma) * np.cos(self.fai_v) * dt
        dz = self.speed * np.sin(self.gamma) * dt

        self.x = self.x + dx
        self.y = self.y + dy
        self.z = self.z + dz
        self.position = np.vstack((self.position, [self.x, self.y, self.z, self.speed, self.gamma, self.fai_v]))

    def dmove2(x_input, t, control):  # 计算d666v dgama dfai
        speed, gamma, fai = x_input
        nx, nz, gunzhuan = control
        speed_ = g * (nx - np.sin(gamma))  # # 米每秒
        gamma_ = (g / speed) * (nz * np.cos(gunzhuan) - np.cos(gamma))  # 弧度每秒
        fai_ = g * nz * np.sin(gunzhuan) / (speed * np.cos(gamma))
        return np.array([speed_, gamma_, fai_])

    # 计算奖励的分数
    def score(self, result):
        honor = 0
        # 平局
        if result == 'none':
            honor = -PERISH_TOGETHER
        # 失败
        if result == 'enemy':
            if self.agent.z < 50:
                honor = -jump_into_earth  # 坠机的惩罚
            else:
                honor = -ENEMY_PENALITY  # 被击落的惩罚

        # 胜利
        if result == 'agent':
            honor = SHOOT_REWARD
        return honor

    def whowin(agent, enemy):
        winner = None
        if AirCombat.is_able_to_fire(agent, enemy) == False and AirCombat.is_able_to_fire(enemy, agent) == False:
            winner = "continue"
        if AirCombat.is_able_to_fire(agent, enemy) and AirCombat.is_able_to_fire(enemy, agent):
            winner = "none"
        if (AirCombat.is_able_to_fire(enemy, agent) and AirCombat.is_able_to_fire(agent,
                                                                                  enemy) == False) or agent.z < 50:
            winner = "enemy"
        if (AirCombat.is_able_to_fire(enemy, agent) == False and AirCombat.is_able_to_fire(agent,
                                                                                           enemy)) or enemy.z < 50:
            winner = "agent"
        return winner
    def reset(self):
        # 初始化,生成飞机
        while True:
            self.agent = AirCombat(random.uniform(-3, 3), random.uniform(-3, 3), 5000, 0, 0, 300)
            self.enemy = AirCombat(random.uniform(-3, 3), random.uniform(-3, 3), 5000, 0, 0, 300)
            if self.agent.is_good_start(self.enemy):
                break
        """设置初始进入战场的状态"""

        self.my_matrix1 = pd.DataFrame(columns=range(4))

        self.agent.trc_x = []
        self.agent.trc_y = []
        self.agent.trc_z = []
        self.agent.trc_gamma = []
        self.agent.trc_fai_v = []
        self.agent.trc_speed = []
        self.enemy.trc_x = []
        self.enemy.trc_y = []
        self.enemy.trc_z = []
        self.agent.trc_x.append(self.agent.x)
        self.agent.trc_y.append(self.agent.y)
        self.agent.trc_z.append(self.agent.z)
        self.agent.trc_gamma.append(self.agent.gamma)
        self.agent.trc_fai_v.append(self.agent.fai_v)
        self.agent.trc_speed.append(self.agent.speed)
        self.enemy.trc_x.append(self.enemy.x)
        self.enemy.trc_y.append(self.enemy.y)
        self.enemy.trc_z.append(self.enemy.z)
        # 返回观测值
        observation = np.array(
            [self.agent.z, self.agent.speed - self.enemy.speed,
             AirCombat.distance(self.enemy, self.agent),
             AirCombat.target_angle(self.agent, self.enemy),
             AirCombat.target_angle(self.enemy, self.agent)])
        # observation = np.array(
        #     [self.agent.z])
        # print(observation)
        self.episode_step = 0
        return observation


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
agent = AirCombat(0, 0, 1000, 0, 0, 300)
φr = 60
Ep = 0.5 * (agent.speed ** 2) + 9.81 * agent.z
h_1 = agent.z


# 获取所有组合
def progressive_screening(current_position, speed, pitch, heading, delta_t):
    positions = calculate_position_variants(current_position, speed, pitch, heading, delta_t)

    # 第一次筛选：选出态势得分最高的5个位置
    top_5_positions = sorted(
        positions,
        key=lambda pos_info: np.dot(W_e[0], evaluate_position(
            agent.speed, pos_info["speed"],
            agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                         pos_info["pitch"], pos_info["heading"], pos_info["speed"])),
            AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                      pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent),
            Ep, 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2], h_1, pos_info["position"][2], φr
        )[1]))[-5:]

    # 第二次筛选：细化到5 * 27个点，选出3个
    refined_positions = []
    for pos_info in top_5_positions:
        refined_positions.extend(calculate_position_variants(pos_info["position"], pos_info["speed"],
                                                             pos_info["pitch"], pos_info["heading"], delta_t, 10, 10))
    top_3_positions = sorted(
        refined_positions,
        key=lambda pos_info: np.dot(W_e[0], evaluate_position(
            agent.speed, pos_info["speed"],
            agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                         pos_info["pitch"], pos_info["heading"], pos_info["speed"])),
            AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                      pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent),
            Ep, 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2], h_1, pos_info["position"][2], φr
        )[1]))[-3:]

    # 最终筛选：从3 * 27个点中选出一个最佳位置
    final_positions = []
    for pos_info in top_3_positions:
        final_positions.extend(calculate_position_variants(pos_info["position"], pos_info["speed"],
                                                           pos_info["pitch"], pos_info["heading"], delta_t, 5, 5))

    best_position = max(
        final_positions,
        key=lambda pos_info: np.dot(W_e[0], evaluate_position(
            agent.speed, pos_info["speed"],
            agent.target_angle(AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                                         pos_info["pitch"], pos_info["heading"], pos_info["speed"])),
            AirCombat(pos_info["position"][0], pos_info["position"][1], pos_info["position"][2],
                      pos_info["pitch"], pos_info["heading"], pos_info["speed"]).target_angle(agent),
            Ep, 0.5 * pos_info["speed"] ** 2 + 9.81 * pos_info["position"][2], h_1, pos_info["position"][2], φr
        )[1]))

    return best_position


# 获取最佳敌方位置
current_position = np.array([500, 0, 1000])
speed = 300
pitch = 0
heading = 180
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
