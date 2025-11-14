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
VELOCITY_MIN = 260  # 最低速度
VELOCITY_MAX = 600  # 最大速度
t = np.linspace(0, 20, 20)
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

"""滑动窗口CRITIC-G1态势评估方法"""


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


class AirCombat:
    def __init__(self):
        # self.x = np.random.randint(-3000, 3000)
        # self.y = np.random.randint(-3000, 3000)
        self.x = np.random.randint(-5000, 5000)
        self.y = np.random.randint(-5000, 5000)
        self.z = np.random.randint(5000, 8000)
        self.gamma = np.random.uniform(0, 2 * np.pi)
        self.fai_v = np.random.uniform(0, 2 * np.pi)
        self.control1 = 0
        self.control2 = 0
        self.control3 = 0
        self.CAPTURE_DIST = 2000
        self.CAPTURE_ANGLE = np.pi / 12
        self.velocity = 300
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

    def distance(self, opponent):
        return np.sqrt(np.square(self.x - opponent.x) + np.square(self.y - opponent.y) + np.square(self.z - opponent.z))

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

    def target_angle(self, opponent):
        # 计算攻击角
        value = ((opponent.x - self.x) * math.cos(self.gamma) * math.sin(self.fai_v)
                 + (opponent.y - self.y) * math.cos(self.gamma) * math.cos(self.fai_v)
                 + (opponent.z - self.z) * math.sin(self.gamma)) / AirCombat.distance(self, opponent)
        if value < -1:
            value = -1
        if value > 1:
            value = 1
        target_angle = math.acos(value)
        return np.abs(target_angle)

    def calculate_position_variants(current_position, speed, pitch, heading, delta_t,  pitch_step=20, heading_step=10,speed_step=20):
        # 保存所有27种可能的下一时刻位置和对应的角度与速度信息
        positions = []

        # 定义状态增量：-1表示减小，0表示不变，1表示加大
        for pitch_state in [-1, 0, 1]:
            for heading_state in [-1, 0, 1]:
                for speed_state in [-1, 0, 1]:
                    # 根据状态增量调整俯仰角、航向角和速度
                    adjusted_pitch = pitch + pitch_state * pitch_step
                    # print("pitch:")
                    # print(pitch)
                    # print("adjusted_pitch")
                    # print(adjusted_pitch)
                    adjusted_heading = heading + heading_state * heading_step
                    adjusted_speed = speed + speed_state * speed_step

                    # 将角度转化为弧度
                    # pitch_rad = np.radians(adjusted_pitch)
                    # heading_rad = np.radians(adjusted_heading)

                    # 计算方向向量
                    # direction_vector = np.array([
                    #     np.cos(pitch_rad) * np.cos(heading_rad),
                    #     np.cos(pitch_rad) * np.sin(heading_rad),
                    #     np.sin(pitch_rad)
                    # ])

                    direction_vector = np.array([
                        np.cos(adjusted_pitch) * np.cos(adjusted_heading),
                        np.cos(adjusted_pitch) * np.sin(adjusted_heading),
                        np.sin(adjusted_pitch)
                    ])

                    # 计算位移
                    displacement = adjusted_speed * delta_t * direction_vector

                    # 计算下一时刻位置
                    next_position = current_position + displacement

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

    # 动作库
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

    def action2(self, choise):
        if isinstance(choise, np.ndarray):
            # print(choise)
            nx, nz, guanzhuan = choise  # 解构操作
            self.move(nx, nz, guanzhuan)
        else:
            if choise == 0:
                self.move2(0, 0, 0)
            elif choise == 1:
                self.move2(0, 0, 1)
            elif choise == 2:
                self.move2(0, 1, 0)
            elif choise == 3:
                self.move2(0, 1, 1)
            elif choise == 4:
                self.move2(1, 0, 0)
            elif choise == 5:
                self.move2(1, 0, 1)
            elif choise == 6:
                self.move2(1, 1, 0)
            elif choise == 7:
                self.move2(1, 1, 1)
            elif choise == 8:
                self.move2(0, 0, -1)
            elif choise == 9:
                self.move2(0, -1, 0)
            elif choise == 10:
                self.move2(0, -1, -1)
            elif choise == 11:
                self.move2(-1, 0, 0)
            elif choise == 12:
                self.move2(-1, 0, -1)
            elif choise == 13:
                self.move2(-1, -1, 0)
            elif choise == 14:
                self.move2(1, 1, -1)
            elif choise == 15:
                self.move2(1, -1, 1)
            elif choise == 16:
                self.move2(1, 1, -1)
            elif choise == 17:
                self.move2(-1, 1, 1)
            elif choise == 18:
                self.move2(-1, 1, -1)
            elif choise == 19:
                self.move2(-1, -1, 1)
            elif choise == 20:
                self.move2(-1, -1, -1)
            elif choise == 21:
                self.move2(0, 1, -1)
            elif choise == 22:
                self.move2(0, -1, 1)
            elif choise == 23:
                self.move2(1, 0, -1)
            elif choise == 24:
                self.move2(1, -1, 0)
            elif choise == 25:
                self.move2(-1, 1, 0)
            elif choise == 26:
                self.move2(-1, 0, 1)

    """
    机动动作的动力学方程
    """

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
        po = odeint(AirCombat.dmove2, (self.velocity, self.gamma, self.fai_v), tspan,
                    args=([self.control1, self.control2, self.control3],))
        self.velocity, self.gamma, self.fai_v = po[1, :]

        # 速度限制
        if self.velocity < VELOCITY_MIN:
            self.velocity = VELOCITY_MIN
        if self.velocity > VELOCITY_MAX:
            self.velocity = VELOCITY_MAX
        # y轴方向是航向角的方向
        dx = self.velocity * np.cos(self.gamma) * np.sin(self.fai_v) * dt
        dy = self.velocity * np.cos(self.gamma) * np.cos(self.fai_v) * dt
        dz = self.velocity * np.sin(self.gamma) * dt

        self.x = self.x + dx
        self.y = self.y + dy
        self.z = self.z + dz
        self.position = np.vstack((self.position, [self.x, self.y, self.z, self.velocity, self.gamma, self.fai_v]))

    # 移动方案2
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
        po = odeint(AirCombat.dmove2, (self.velocity, self.gamma, self.fai_v), tspan,
                    args=([self.control1, self.control2, self.control3],))
        self.velocity, self.gamma, self.fai_v = po[1, :]

        # 速度限制
        if self.velocity < VELOCITY_MIN:
            self.velocity = VELOCITY_MIN
        if self.velocity > VELOCITY_MAX:
            self.velocity = VELOCITY_MAX
        # y轴方向是航向角的方向
        dx = self.velocity * np.cos(self.gamma) * np.sin(self.fai_v) * dt
        dy = self.velocity * np.cos(self.gamma) * np.cos(self.fai_v) * dt
        dz = self.velocity * np.sin(self.gamma) * dt

        self.x = self.x + dx
        self.y = self.y + dy
        self.z = self.z + dz
        self.position = np.vstack((self.position, [self.x, self.y, self.z, self.velocity, self.gamma, self.fai_v]))

    def dmove2(x_input, t, control):  # 计算d666v dgama dfai
        velocity, gamma, fai = x_input
        nx, nz, gunzhuan = control
        velocity_ = g * (nx - np.sin(gamma))  # # 米每秒
        gamma_ = (g / velocity) * (nz * np.cos(gunzhuan) - np.cos(gamma))  # 弧度每秒
        fai_ = g * nz * np.sin(gunzhuan) / (velocity * np.cos(gamma))
        return np.array([velocity_, gamma_, fai_])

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

    """
    强化学习核心程序
    """

    def reset(self):
        # 初始化,生成飞机
        while True:
            self.agent = AirCombat()
            self.enemy = AirCombat()
            if self.agent.is_good_start(self.enemy):
                break
        """设置初始进入战场的状态"""
        # self.agent.x = 0
        # self.agent.y = 0
        self.agent.z = 5000
        # self.agent.gamma = 0
        self.agent.fai_v = 0
        # self.enemy.x = 0
        # self.enemy.y = -1000
        self.enemy.z = 5000
        # self.enemy.gamma = 0
        self.enemy.fai_v = 0


        self.my_matrix1 = pd.DataFrame(columns=range(4))
        self.reward = 0  # 累计奖励
        self.agent.trc_x = []
        self.agent.trc_y = []
        self.agent.trc_z = []
        self.agent.trc_gamma = []
        self.agent.trc_fai_v = []
        self.agent.trc_velocity = []
        self.enemy.trc_x = []
        self.enemy.trc_y = []
        self.enemy.trc_z = []
        self.agent.trc_x.append(self.agent.x)
        self.agent.trc_y.append(self.agent.y)
        self.agent.trc_z.append(self.agent.z)
        self.agent.trc_gamma.append(self.agent.gamma)
        self.agent.trc_fai_v.append(self.agent.fai_v)
        self.agent.trc_velocity.append(self.agent.velocity)
        self.enemy.trc_x.append(self.enemy.x)
        self.enemy.trc_y.append(self.enemy.y)
        self.enemy.trc_z.append(self.enemy.z)
        # 返回观测值
        observation = np.array(
            [self.agent.z, self.agent.velocity - self.enemy.velocity,
             AirCombat.distance(self.enemy, self.agent),
             AirCombat.target_angle(self.agent, self.enemy),
             AirCombat.target_angle(self.enemy, self.agent)])
        # observation = np.array(
        #     [self.agent.z])
        # print(observation)
        self.episode_step = 0
        return observation

    def step(self):
        self.episode_step += 1
        time_expired = self.episode_step >= self.MAX_STEPS
        # 深复制飞机信息
        agent2 = copy.deepcopy(self.agent)
        enemy2 = copy.deepcopy(self.enemy)
        enemy3 = copy.deepcopy(self.enemy)

        # 智能体策略部分
        W_e = [[0.4, 0.3, 0.2, 0.1]]

        # 我方当前状态信息

        # φr = 60  # 攻击角范围
        φr = np.pi / 12  # 攻击角范围
        Ep = 0.5 * (self.agent.velocity ** 2) + 9.81 * self.agent.z
        h_1 = self.agent.z

        # 获取敌方下一时刻位置的所有组合
        current_position = np.array([self.enemy.x, self.enemy.y, self.enemy.z])

        delta_t = 1

        positions = AirCombat.calculate_position_variants(current_position, self.enemy.velocity, self.enemy.gamma,
                                                          self.enemy.fai_v, delta_t)

        # 初始化最大态势分数
        max_score1 = -np.inf
        max_score2 = -np.inf
        best_position = None

        # 遍历所有敌方位置，计算评估分数
        for pos_info in positions:

            enemy3.x = pos_info["position"][0]
            enemy3.y = pos_info["position"][1]
            enemy3.z = pos_info["position"][2]
            enemy3.gamma = pos_info["pitch"]
            enemy3.fai_v = pos_info["heading"]
            enemy3.velocity = pos_info["speed"]
            # 计算攻击角
            angle_agent = self.agent.target_angle(enemy3)
            angle_enemy = enemy3.target_angle(self.agent)

            # 动态计算敌方能量 Et
            Et = 0.5 * (enemy3.velocity ** 2) + 9.81 * enemy3.z

            # 计算态势评估值
            S, S_e = AirCombat.evaluate_position(self.agent.velocity, enemy3.velocity, angle_agent, angle_enemy, Ep, Et,
                                                 h_1, enemy3.z,
                                                 φr)


            # 计算敌方评估分数
            score1 = np.dot(W_e[0], S_e)

            # 更新最大分数和最佳位置
            if score1 > max_score1:
                max_score1 = score1
                best_position = pos_info

            # 计算敌方评估分数
            score2 = np.dot(W_e[0], S_e)

            # 更新最大分数和最佳位置
            if score2 > max_score2:
                max_score2 = score2
                best_position = pos_info

        # 输出最大评估分数和对应的敌方位置

        print(
            f"敌方态势评估值最大的点：位置={best_position['position']}, 俯仰角={best_position['pitch']}, 航向角={best_position['heading']}, 速度={best_position['speed']}")
        print(f"最大评估分数：{max_score2}")
        # 把最佳态势点的位置给到enemy来进行评估
        enemy3.x = best_position["position"][0]
        enemy3.y = best_position["position"][1]
        enemy3.z = best_position["position"][2]
        enemy3.gamma = best_position["pitch"]
        enemy3.fai_v = best_position["heading"]
        enemy3.velocity = best_position["speed"]

        max_angle2 = 0
        distance_min2 = 0
        higher_z_agent = agent2.z
        j2 = 0
        h_min_agent = -1000

        for i in range(27):
            agent_action = copy.deepcopy(self.agent)  # 深复制 agent
            agent_action.action(i)  # 执行当前动作
            distance_agent = AirCombat.distance(agent_action, enemy3)  # 计算与敌方的距离
            angle_to_enemy = AirCombat.target_angle(enemy3, agent2)  # 敌方视角中的agent角度

            # 防止坠机策略
            if agent2.z < 2000:
                if agent_action.z - higher_z_agent > h_min_agent:
                    j2 = i
                    h_min_agent = agent_action.z - higher_z_agent
            else:
                # 逃跑策略
                # 角度条件和距离条件设定
                if angle_to_enemy <= enemy3.CAPTURE_ANGLE * 2 and agent2.CAPTURE_DIST < enemy3.CAPTURE_DIST and distance_agent < enemy3.CAPTURE_DIST * 2:
                    if AirCombat.target_angle(enemy3, agent_action) > max_angle2:  # 如果这个动作可以使得agent的攻击角更大，则选择这个动作
                        max_angle2 = AirCombat.target_angle(enemy3, agent_action)
                        j2 = i
                else:
                    if distance_min2 == 0:
                        distance_min2 = distance_agent
                    if distance_min2 > distance_agent:
                        distance_min2 = distance_agent
                        j2 = i

        self.agent.action(j2)  # 执行选择的动作
        self.agent.CAPTURE_DIST = 2000 + (self.agent.velocity - 400) * 1.5

        """
        敌方策略部分
        """

        max_angle1 = 0
        distance_min1 = 0
        higher_z = enemy2.z
        j1 = 0
        h_min = -1000

        for i in range(27):
            enemy1 = copy.deepcopy(self.enemy)
            enemy1.action(i)
            distance = AirCombat.distance(enemy1, agent2)
            angle_to_agent = AirCombat.target_angle(agent2, enemy2)  # 在agent眼中enemy的角度
            # 防止坠机策略
            if enemy2.z < 2000:
                if enemy1.z - higher_z > h_min:
                    j1 = i
                    h_min = enemy1.z - higher_z
            else:
                # 逃跑策略
                # 角度条件和距离条件设定
                if angle_to_agent <= agent2.CAPTURE_ANGLE * 2 and enemy2.CAPTURE_DIST < agent2.CAPTURE_DIST and distance < agent2.CAPTURE_DIST * 2:
                    if AirCombat.target_angle(agent2, enemy1) > max_angle1:  # 如果这个动作可以使得智能机的攻击角更大，则选择这个动作
                        max_angle1 = AirCombat.target_angle(agent2, enemy1)
                        j1 = i
                else:
                    if distance_min1 == 0:
                        distance_min1 = distance
                    if distance_min1 > distance:
                        distance_min1 = distance
                        j1 = i
        self.enemy.action(j1)
        self.enemy.CAPTURE_DIST = 2000 + (self.enemy.velocity - 400) * 1.5

        self.agent.trc_x.append(self.agent.x)
        self.agent.trc_y.append(self.agent.y)
        self.agent.trc_z.append(self.agent.z)
        self.agent.trc_gamma.append(self.agent.gamma)
        self.agent.trc_fai_v.append(self.agent.fai_v)
        self.agent.trc_velocity.append(self.agent.velocity)
        self.enemy.trc_x.append(self.enemy.x)
        self.enemy.trc_y.append(self.enemy.y)
        self.enemy.trc_z.append(self.enemy.z)
        # 归一化特征值
        observation = np.array(
            [self.agent.z, self.agent.velocity - self.enemy.velocity,
             AirCombat.distance(self.enemy, self.agent),
             AirCombat.target_angle(self.agent, self.enemy),
             AirCombat.target_angle(self.enemy, self.agent)])

        # 判断是否结束
        done = AirCombat.check_both_can_fire(self.agent,
                                             self.enemy) or time_expired or self.agent.z < 50 or self.enemy.z < 50
        if done:
            return observation, done, AirCombat.whowin(self.agent, self.enemy)  # 获取谁赢了的信息
        else:
            return observation, done, self.reward

    def render(self, eipoch_num):
        matplotlib.use('TkAgg')
        fig = plt.figure()
        ax = fig.add_axes(Axes3D(fig))
        ax.set_title("Air flight 3D trajectory")
        ax.set_xlabel('x/m')
        ax.set_ylabel('y/m')
        ax.set_zlabel('z/m')
        ax.plot(self.agent.trc_x, self.agent.trc_y, self.agent.trc_z, c='red')
        ax.plot(self.enemy.trc_x, self.enemy.trc_y, self.enemy.trc_z, c='blue')
        ax.scatter(self.agent.trc_x[0], self.agent.trc_y[0], self.agent.trc_z[0], c='pink', linewidths=2)
        ax.scatter(self.enemy.trc_x[0], self.enemy.trc_y[0], self.enemy.trc_z[0], c='purple', linewidths=2)
        figure_save_path = "../combat_trajectory"  # 存储文件的目录
        if not os.path.exists(figure_save_path):
            os.makedirs(figure_save_path)  # 如果不存在目录figure_save_path，则创建
        plt.savefig(os.path.join(figure_save_path, 'tra{}.png'.format(eipoch_num)))  # 第一个是指存储路径，第二个是图片名字
        plt.show()
        plt.close()

    def resave_history(self):
        data = pd.DataFrame({'agent_x': self.agent.trc_x, 'agent_y': self.agent.trc_y, 'agent_z': self.agent.trc_z,
                             'trc_gamma': self.agent.trc_gamma, 'trc_fai_v': self.agent.trc_fai_v,
                             'trc_velocity': self.agent.trc_velocity,
                             'enemy_x': self.enemy.trc_x, 'enemy_y': self.enemy.trc_y, 'enemy_z': self.enemy.trc_z})
        data.to_csv("history.csv", index=False)



env = AirCombat()
with open('output.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['i', 'Done', 'Info'])  # 写入表头
    for i in range(1):
        env.reset()
        done = False
        while not done:
            observation, done, info = env.step()
            if done:
                print(i, done, info)
                writer.writerow([i, done, info])
                env.render(i)

        env.resave_history()