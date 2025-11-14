import random
import numpy as np
from PIL import Image
import time
import pickle
import matplotlib.pyplot as plt
# from matplotlib import style
# style.use("ggplot")   # 目前本文档不涉及画图
from mpl_toolkits.mplot3d import Axes3D  # 三维绘图模型库

from scipy.integrate import odeint, solve_ivp  # scipy库中integrate中的odient来解一些微分方程数值解
import math
import copy
import pandas as pd
import csv  # csv 文件模块

'''
过载力的范围应该对称，连续应该是个范围[-6，8]，
而直接赋值控制的力应该也要对称，比如最大拉升为[0,2,0],则俯冲为[0,-1,0]
'''
'''
2.6版本
攻击距离已经是 capture_dist = self.CAPTURE_DIST + pow(self.velocity, 2) / (10*g)
拉升力的大小 设置为1G
开火角度 20度
'''
# SIZE = 1000 #
# EPISODES = 30000  # 训练批次
# SHOW_EVERY = 3000
CONTROL1_MAX = 3  # 对应最大速度变化量为39.24m/s2，表示self.control1的最大值
CONTROL1_MIN = -3  # 表示self.control1的最小值
OVERLOAD_MAX = 9  # 表示self.control2的最大值,最大负载 向上飞
OVERLOAD_MIN = -3  # 表示self.control2的最小值,最小负载G 向下飞
VELOCITY_MIN = 80  # 表示智能机的最小速度
VELOCITY_MAX = 600  # 最大速度,单位是m/s
time = 10  # 单位未知？ 200s
n = 501  # 采样次数  200dian
t = np.linspace(0, time, n)  # 作为序列生成器，numpy.linspace()函数用于在线性空间中以均匀步长生成数字序列，返回array
dt = t[1] - t[0]  # 约为0.02 50hz 表示在空战中的时间步长


class AirCombat():
    def __init__(self, x, y, z, gamma, fai_v, velocity):
        self.x = x
        self.y = y
        self.z = z
        self.gamma = gamma  # 俯仰角
        self.fai_v = fai_v  # 航向角
        # 将智能机的初始状态设置为 （0，0，0），表示智能机此时只受重力
        # 参考空战机动动作库及控制算法设计研究_董肖杰
        self.control1 = 0  # 表示推力和阻力的合力对速度产生的影响
        self.control2 = 0  # 表示飞行器的过载
        self.control3 = 0  # 表示飞机的滚转角
        self.CAPTURE_DIST = 2000  # 表示智能机的最大开火距离
        self.CAPTURE_ANGLE = 0.3665  # 表示智能机的最大开火角度,20度， /// (22.5度会使得最小攻击角度比较容易达到）
        self.velocity = velocity  # 表示智能机的速度
        self.K = 0  #
        # self.position = np.empty((0, 6))

        k = self.K

    def __str__(self):
        return f'{self.x},{self.y},{self.z},{self.gamma},{self.fai_v},{self.control1},{self.control2},{self.control3}'

    def __sub__(self, opponent):
        return (opponent.x - self.x, opponent.y - self.y, opponent.z - self.z)

    def distance(self, opponent):  # 求解双方智能机之间的距离
        return np.sqrt(np.square(self.x - opponent.x) + np.square(self.y - opponent.y) + np.square(self.z - opponent.z))

    # def is_good_start(self, opponent):  # 检查双方在起始点是否已经达到开火条件
    #     # 注意下方的代码细节self 与 opponent的位置顺序
    #     agent_can_fire = AirCombat.is_able_to_fire(self, opponent)
    #     opponent_can_fire = AirCombat.is_able_to_fire(self, opponent)
    #     return not (agent_can_fire or opponent_can_fire)

    # def check_both_can_fire(self, opponent):
    #     agent_can_fire = AirCombat.is_able_to_fire(self, opponent)
    #     opponent_can_fire = AirCombat.is_able_to_fire(opponent, self)
    #     return agent_can_fire and opponent_can_fire

    def is_able_to_fire(self, opponent):  # 检查是否能够开火
        return AirCombat.is_within_capture_dist(self, opponent) and AirCombat.is_within_capture_angle(self, opponent)

    def is_within_capture_dist(self, opponent):  # 判断是否达到攻击距离
        capture_dist = self.CAPTURE_DIST + pow(self.velocity, 2) / (10 * g)
        if capture_dist < 2000:
            capture_dist = 2000
        return AirCombat.distance(self, opponent) < capture_dist

        # return AirCombat.distance(self, opponent) < self.CAPTURE_DIST + (self.velocity - 300) * 10

    def is_within_capture_angle(self, opponent):  # 判断是否达到攻击角度
        # 攻击角小于在攻击范围内时开火
        target_angle = math.acos(((opponent.x - self.x) * math.cos(self.gamma) * math.sin(self.fai_v)
                                  + (opponent.y - self.y) * math.cos(self.gamma) * math.cos(self.fai_v)
                                  + (opponent.z - self.z) * math.sin(self.gamma)) / AirCombat.distance(self, opponent))
        return np.abs(target_angle) < self.CAPTURE_ANGLE

    def is_within_safe_altitude(self):
        # 判断高度是否在100m以上，只有在合理的飞行高度上，才能进行空战
        return self.z > 100

    def target_angle(self, opponent):
        # 计算攻击角 此时计算的是self代表变量的攻击角
        target_angle = math.acos(((opponent.x - self.x) * math.cos(self.gamma) * math.sin(self.fai_v)
                                  + (opponent.y - self.y) * math.cos(self.gamma) * math.cos(self.fai_v)
                                  + (opponent.z - self.z) * math.sin(self.gamma)) / AirCombat.distance(self, opponent))
        return np.abs(target_angle)

    # def Energy_characteristic(self):
    #     # 计算智能机的能量，智能机的能量是空战中重力势能和动能的综合体现
    #     Energy = self.z + (self.velocity ** 2) / (2 * 9.81)   # 9.81为重力加速度
    #     return Energy

    def move(self, control1, control2, control3):
        # 直接设置控制输入
        self.control1 = control1
        self.control2 = control2
        self.control3 = control3

        # 应用控制输入的约束
        if self.control1 < CONTROL1_MIN:
            self.control1 = CONTROL1_MIN
        elif self.control1 >= CONTROL1_MAX:
            self.control1 = CONTROL1_MAX

        if self.control2 < OVERLOAD_MIN:
            self.control2 = OVERLOAD_MIN
        elif self.control2 >= OVERLOAD_MAX:
            self.control2 = OVERLOAD_MAX

            # 如果control3也有约束，可以添加类似的代码

        tspan = (0, dt)  # 假设dt是定义的时间步长
        initial_state = [self.velocity, self.gamma, self.fai_v]
        control = (self.control1, self.control2, self.control3)

        sol = solve_ivp(
            lambda t, y: AirCombat.dmove2(y, t, control),
            tspan,
            initial_state,
            method='RK45',
            t_eval=[tspan[1]]  # 只需要最终状态
        )

        self.velocity, self.gamma, self.fai_v = sol.y[:, -1]  # 更新状态为最终值

        # 速度限制
        if self.velocity < VELOCITY_MIN:
            self.velocity = VELOCITY_MIN
        if self.velocity > VELOCITY_MAX:
            self.velocity = VELOCITY_MAX

            # 计算位置变化
        dx = self.velocity * np.cos(self.gamma) * np.sin(self.fai_v) * dt
        dy = self.velocity * np.cos(self.gamma) * np.cos(self.fai_v) * dt
        dz = self.velocity * np.sin(self.gamma) * dt

        # 更新位置
        self.x += dx
        self.y += dy
        self.z += dz

        # 修改dmove2函数以适应solve_ivp的要求

    @staticmethod
    def dmove2(x_input, t, control):
        g = 9.81  # 重力加速度
        velocity, gamma, fai = x_input
        nx, nz, gunzhuan = control

        velocity_ = g * (nx - np.sin(gamma))
        gamma_ = (g / velocity) * (nz * np.cos(gunzhuan) - np.cos(gamma))
        fai_ = g * nz * np.sin(gunzhuan) / (velocity * np.cos(gamma))

        return [velocity_, gamma_, fai_]

    def win(agent, enemy):  # 此函数的作用为统计胜率
        if AirCombat.is_within_safe_altitude(agent) and AirCombat.is_within_safe_altitude(enemy):
            if (AirCombat.is_able_to_fire(agent, enemy) and AirCombat.is_able_to_fire(enemy, agent)) or (
                    AirCombat.is_able_to_fire(agent, enemy) == False and AirCombat.is_able_to_fire(enemy,
                                                                                                   agent) == False):
                honor = 0.5
            if AirCombat.is_able_to_fire(enemy, agent) and AirCombat.is_able_to_fire(agent, enemy) == False:
                honor = 0
            if AirCombat.is_able_to_fire(enemy, agent) == False and AirCombat.is_able_to_fire(agent, enemy):
                honor = 1
        else:
            if AirCombat.is_within_safe_altitude(agent) and AirCombat.is_within_safe_altitude(enemy) == False:
                honor = 1
            if AirCombat.is_within_safe_altitude(agent) == False and AirCombat.is_within_safe_altitude(enemy):
                honor = 0
            if AirCombat.is_within_safe_altitude(agent) == False and AirCombat.is_within_safe_altitude(enemy) == False:
                honor = 0.5
        return honor

    def whowin(agent, enemy):  # 判断谁胜谁负函数
        if AirCombat.is_able_to_fire(agent, enemy) and AirCombat.is_able_to_fire(enemy, agent):
            winner = "none"
        if AirCombat.is_able_to_fire(enemy, agent) and AirCombat.is_able_to_fire(agent, enemy) == False:
            winner = "enemy"
        if AirCombat.is_able_to_fire(enemy, agent) == False and AirCombat.is_able_to_fire(agent, enemy):
            winner = "agent"
        if AirCombat.is_able_to_fire(agent, enemy) == False and AirCombat.is_able_to_fire(enemy, agent) == False:
            winner = "none"
        return winner


def calculate_relative_direction(our_position, enemy_position, our_pitch_angle, our_yaw_angle):
    # 计算敌方相对于我方的方向向量
    enemy_vector = (
        enemy_position[0] - our_position[0], enemy_position[1] - our_position[1],
        enemy_position[2] - our_position[2])

    # 计算相对于我方的高度
    relative_height = math.atan2(enemy_vector[2], math.sqrt(enemy_vector[0] ** 2 + enemy_vector[1] ** 2))

    # 计算相对于我方的航向角
    relative_yaw = math.atan2(enemy_vector[0], enemy_vector[1])

    # 计算最终的相对俯仰角和航向角
    relative_pitch = relative_height - our_pitch_angle
    relative_yaw = relative_yaw - our_yaw_angle
    # 为了保证航向角的范围在（-pi,pi）之间
    if (abs(relative_yaw) > np.pi):
        relative_yaw += 2 * np.pi
    # 消除红蓝双方尾对尾的时刻，向y轴
    # 负方向运动时，双方x坐标一致出现的误差
    if (relative_yaw < -3.141591):  # 179.999828度
        relative_yaw = 3.141594

    return relative_pitch, relative_yaw


g = 9.81

# 添加胜率统计变量
total_rounds = 100
agent_wins = 0
tie_games = 0
enemy_wins = 0

# 记录开始时间
# start_time = time.time()

# 创建结果CSV文件的表头
with open('AirCombat_WinRate_Results.csv', 'w', encoding='utf-8', newline='') as file_obj:
    writer = csv.writer(file_obj)
    writer.writerow(['Round', 'Distance', 'Enemy_Gamma', 'Enemy_Fai_v', 'Result', 'Steps', 'Agent_Z', 'Enemy_Z'])

# 开始循环测试
for round_num in range(total_rounds):
    z = 8500
    # 随机设置敌方的俯仰角和航向角
    enemy_gamma = random.uniform(-np.pi / 4, np.pi / 4)  # 随机俯仰角，范围在-45°到45°之间
    # enemy_fai_v = random.uniform(0, 2 * np.pi)  # 随机航向角，完整360°范围
    # --- 敌方航向角修改为围绕 pi (180度) 分布 ---
    # 使用正态分布，均值为 pi，标准差可以调整以控制随机程度
    # 例如，标准差为 pi/4 (45度)，表示大部分值会在 180±45度 范围内
    yaw_mean = np.pi
    yaw_std_dev = np.pi / 4  # 标准差，可调整。值越小，越集中在180度；值越大，越分散。
    enemy_fai_v = random.normalvariate(yaw_mean, yaw_std_dev)
    # 将角度规范化到 [0, 2*pi) 范围内
    enemy_fai_v = enemy_fai_v % (2 * np.pi)

    # 随机设置交战距离（4000-7000米）
    engagement_distance = random.uniform(4000, 5000)

    # 计算enemy的y坐标，使得双方实际距离等于随机生成的交战距离
    # 考虑到高度差1500米，计算y坐标差
    height_diff = 1500  # agent.z - enemy.z = 8500 - 7000 = 1500
    # 检查 engagement_distance 是否小于 height_diff，避免 math.sqrt 报错
    if engagement_distance <= height_diff:
        # 如果距离小于高度差，可以将距离设为一个稍大的值或跳过此轮
        # 这里我们简单地设置为略大于高度差，例如：
        engagement_distance = height_diff + 100  # 或者选择其他处理方式
        print(f"Warning: Round {round_num + 1} engagement distance too small, adjusted to {engagement_distance}")

    y_diff = math.sqrt(engagement_distance ** 2 - height_diff ** 2)

    # 设置双方坐标，保持agent在固定位置，调整enemy位置
    agent_x, agent_y = 1000, 4000
    # enemy位于agent的正后方(尾追位置)，所以enemy_y小于agent_y
    enemy_y = agent_y - y_diff

    # 初始化agent和enemy
    agent = AirCombat(agent_x, agent_y, z, 0, np.pi, 325)  # agent朝向y轴负方向
    enemy = AirCombat(agent_x, enemy_y, 7000, enemy_gamma, enemy_fai_v, 200)

    # 计算实际距离以验证
    actual_distance = agent.distance(enemy)

    # 计算攻击角度
    agentRed_angle = AirCombat.target_angle(agent, enemy)  # 计算的是红方的攻击角度
    agentBlue_angle = AirCombat.target_angle(enemy, agent)  # 计算的是蓝方的攻击角度
    SubAngleRed_Blue = agentRed_angle - agentBlue_angle  # 红方对于蓝方的攻击角度差值
    agent_Fai_v = agent.fai_v  # 取到agent的航向角

    k = 0
    # 实例策略：贪心算法，选择逐步减小距离的动作，当AirCombat.is_able_to_fire为true时，表示对方已被锁定，任务结束
    # 当irCombat.is_able_to_fire为False时,智能机还未到达开火条件时，进行贪心策略,并每次判断双方智能机是否会高度不够而坠机
    while not (AirCombat.is_able_to_fire(enemy, agent) or AirCombat.is_able_to_fire(agent, enemy)
               or AirCombat.is_within_safe_altitude(enemy) == False or AirCombat.is_within_safe_altitude(
                agent) == False):

        # 下面的代码开始记录红蓝双方的x,y,z三个维度的信息
        xyz_path = [(k, round_num, agent.x, agent.y, agent.z, enemy.x, enemy.y, enemy.z, engagement_distance)]
        # 一定要确保上方的xyz_path里的变量个数与下方state里的变量个数一致
        with open('Angle2.8_single_action_expertSystem.csv', 'a', encoding='utf-8', newline='') as file_obj:
            # 1:创建writer对象
            writer = csv.writer(file_obj)
            # 3:遍历列表，将每一行的数据写入csv
            for xyz in xyz_path:
                writer.writerow(xyz)

        # print(xyz_path)
        heightmax_1 = 0
        heightmax_2 = 0
        angle_1 = 0  # 记录对角度的贪婪的最小值，enemy中的
        angle_2 = 0
        angle_1_turn = 0
        angle_2_turn = 0
        distance_min_1 = 0
        distance_min_2 = 0
        j1 = 0
        j2 = 0
        # copy.deepcopy()的用法是将某一个变量的值赋值给另一个变量(此时两个变量地址不同)，因为地址不同，所以可以防止变量间相互干扰
        agent2 = copy.deepcopy(agent)  # 同上，这是agent 的副本，可以保证agent执行完上一步后的新的状态
        enemy2 = copy.deepcopy(enemy)  # 这是enemy的副本，保证enemy不污染

        # --------------------------------------先enemy，后agent，攻防双边策略--------------------------------------
        # 如果飞机的高度小于坠机危险高度,则进行高度上升，高度优先
        if enemy.z <= 1000:
            # 最大拉升，防止坠机
            enemy.move(2, 9, 0)

        # 己方高度高于坠机危险高度
        else:
            pitch_gammma = 0
            heading_fai_v = 0
            # 传入己方的位置信息和姿态信息、传入敌方的位置信息，计算敌方在己方的某个位置
            my_position = (enemy.x, enemy.y, enemy.z)  # 传入己方的三维坐标
            # my_attitude = (enemy.gamma, enemy.fai_v)  # 传入己方的俯仰角和航向角
            opponent_position = (agent2.x, agent2.y, agent2.z)  # 传入敌方的三维坐标
            pitch_gammma, heading_fai_v = calculate_relative_direction(my_position, opponent_position, enemy.gamma,
                                                                       enemy.fai_v)  # 返回于敌方对于我方的航向角和俯仰角
            # 下方开始计算双方角度态势,如果己方角度态势占优则如下：
            enemy_attackAngle = enemy.target_angle(agent2)
            agent2_attackAngle = agent2.target_angle(enemy)
            attack_difference_enemy = enemy.target_angle(agent2) - agent2.target_angle(enemy)
            attack_distance_agent = agent2.CAPTURE_DIST + pow(agent2.velocity, 2) / (10 * g)
            if enemy.target_angle(agent2) - agent2.target_angle(enemy) <= 0.175:  # 原来是0.001，小于弧度0.175就是小于10度
                # 如果己方的距离大于攻击捕捉距离
                if enemy.distance(agent2) >= agent2.CAPTURE_DIST + pow(agent2.velocity, 2) / (
                        10 * g):  # pow(self.velocity, 2) / (10*g)
                    # 判断敌方对我方的航向角小于22.5度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 加速左俯冲
                            enemy.move(2, 8, -3 * np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速俯冲
                            enemy.move(2, -8, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 加速右俯冲
                            enemy.move(2, 8, 3 * np.pi / 4)
                    # 前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 加速前飞左转
                            enemy.move(2, 2, -np.pi / 3)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速前飞
                            enemy.move(2, 1, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 加速前飞右转
                            enemy.move(2, 2, np.pi / 3)
                    # 上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        if heading_fai_v < -np.pi / 10:
                            # 加速左爬升
                            enemy.move(2, 5, -np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速爬升
                            enemy.move(2, 5, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 加速右爬升
                            enemy.move(2, 5, np.pi / 4)

                # 如果己方的距离小于攻击捕捉距离
                else:
                    # 判断敌方对我方的航向角小于22度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左俯冲
                            enemy.move(0, 8, -3 * np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速俯冲
                            enemy.move(0, -8, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右俯冲
                            enemy.move(0, 8, 3 * np.pi / 4)
                    # 前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        if heading_fai_v < -np.pi / 8:
                            # 匀速前飞左转
                            enemy.move(0, 2, -np.pi / 3)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速前飞
                            enemy.move(0, 1, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速前飞右转
                            enemy.move(0, 2, np.pi / 3)
                    # 上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左爬升
                            enemy.move(0, 5, -np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速爬升
                            enemy.move(0, 5, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右爬升
                            enemy.move(0, 5, np.pi / 4)
            # 如果己方的角度态势不占优势，劣势
            else:
                # 己方大于敌方的攻击距离
                if enemy.distance(agent2) >= agent2.CAPTURE_DIST:
                    # 判断敌方对我方的航向角小于22度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左俯冲，加大机动性
                            enemy.move(0, 9, -3 * np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速俯冲，加大机动性
                            enemy.move(0, -9, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右俯冲，加大机动性
                            enemy.move(0, 9, 3 * np.pi / 4)
                        # 前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        if heading_fai_v < -np.pi / 8:
                            # 匀速前飞左转
                            enemy.move(0, 2, -np.pi / 3)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速前飞
                            enemy.move(0, 1, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速前飞右转
                            enemy.move(0, 2, np.pi / 3)
                        # 上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左爬升，加大机动性
                            enemy.move(0, 8, -np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速爬升，加大机动性
                            enemy.move(0, 8, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右爬升，加大机动性
                            enemy.move(0, 8, np.pi / 4)

                # 己方小于敌方的攻击距离,并且角度劣势，执行防守角
                else:
                    # 持续调到防守角并且加速逃离
                    # 敌方相对于己方的位置信息[俯仰角，航向角]已算出，下来根据敌方在己方的相对位置来进行逃离
                    # 己方会朝敌方的相反方向飞行，这是保证距离远离，且角度过敌方攻击角基础上的90度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        # 敌方在己方的左下后方
                        if heading_fai_v < -np.pi / 10:
                            # 敌方对己方的攻击角小于90度执行，己方向右前上方飞行
                            # while(agent2.target_angle(enemy) <=  np.pi/2):
                            # 加速右上爬升
                            enemy.move(2, 5, np.pi / 4)
                        # 敌方在前下方区域，己方右转弯加速逃离
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速向上爬升
                            enemy.move(2, 5, 0)
                        # 敌方在右下方区域
                        if np.pi / 10 < heading_fai_v:
                            # 加速左上爬升
                            enemy.move(2, 5, -np.pi / 4)
                    # 敌方在前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        # 敌方在左方区域
                        if heading_fai_v < -np.pi / 10:
                            # 加速前飞右转
                            enemy.move(2, 2, np.pi / 3)
                        # 敌方在前方区域
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速前飞右转
                            enemy.move(2, 2, np.pi / 3)
                        # 敌方在右方区域
                        if np.pi / 10 < heading_fai_v:
                            # 加速前飞左转
                            enemy.move(2, 2, -np.pi / 3)
                    # 敌方在上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        # 敌方在左上方区域
                        if heading_fai_v < -np.pi / 10:
                            # 加速右俯冲
                            enemy.move(2, 8, 3 * np.pi / 4)
                        # 敌方在前上方区域
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速俯冲
                            enemy.move(2, -8, 0)
                        # 敌方在右上方区域
                        if np.pi / 10 < heading_fai_v:
                            # 加速左俯冲
                            enemy.move(2, 8, -3 * np.pi / 4)

        # ---------------------------------------------agent，攻防双边策略------------------------------------------------------
        # agent的高度小于坠机危险高度，调整高度
        if agent.z <= 1000:
            # 最大拉升，防止坠机
            agent.move(2, 9, 0)
        # agent的高度高于坠机危险高度
        else:
            pitch_gammma = 0
            heading_fai_v = 0
            # 传入己方的位置信息和姿态信息、传入敌方的位置信息，计算敌方在己方的某个位置
            my_position = (agent.x, agent.y, agent.z)  # 传入己方的三维坐标
            # my_attitude = (agent.gamma, agent.fai_v)  # 传入己方的俯仰角和航向角
            opponent_position = (enemy2.x, enemy2.y, enemy2.z)  # 传入敌方的三维坐标
            pitch_gammma, heading_fai_v = calculate_relative_direction(my_position, opponent_position, agent.gamma,
                                                                       agent.fai_v)  # 返回于敌方对于我方的航向角和俯仰角
            # 下方开始计算双方角度态势,如果agent角度态势占优则如下：
            enemy2_attackAngle = enemy2.target_angle(agent)
            agent_attackAngle = agent.target_angle(enemy2)
            attack_difference_agent = agent.target_angle(enemy2) - enemy2.target_angle(agent)
            attack_difference_enemy = enemy2.CAPTURE_DIST + pow(enemy2.velocity, 2) / (10 * g)
            if agent.target_angle(enemy2) - enemy2.target_angle(agent) <= 0.175:  # 原来是0.001，小于弧度0.175就是小于10度
                # agent大于enemy的攻击距离
                if agent.distance(enemy2) >= enemy2.CAPTURE_DIST + pow(enemy2.velocity, 2) / (
                        10 * g):  # (enemy2.CAPTURE_DIST + (enemy2.velocity - 300) * 10)
                    # 判断敌方对我方的航向角小于22度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 加速左俯冲
                            agent.move(2, 8, -3 * np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速俯冲
                            agent.move(2, -8, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 加速右俯冲
                            agent.move(2, 8, 3 * np.pi / 4)
                    # 前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 加速前飞左转
                            agent.move(2, 2, -np.pi / 3)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速前飞
                            agent.move(2, 1, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 加速前飞右转
                            agent.move(2, 2, np.pi / 3)
                    # 上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        if heading_fai_v < -np.pi / 10:
                            # 加速左爬升
                            agent.move(2, 5, -np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速爬升
                            agent.move(2, 5, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 加速右爬升
                            agent.move(2, 5, np.pi / 4)

                # agent小于enemy的攻击距离
                else:
                    # 判断敌方对我方的航向角小于22度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左俯冲
                            agent.move(0, 8, -3 * np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速俯冲
                            agent.move(0, -8, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右俯冲
                            agent.move(0, 8, 3 * np.pi / 4)
                    # 前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速前飞左转
                            agent.move(0, 2, -np.pi / 3)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速前飞
                            agent.move(0, 1, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速前飞右转
                            agent.move(0, 2, np.pi / 3)
                    # 上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左爬升
                            agent.move(0, 5, -np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速爬升
                            agent.move(0, 5, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右爬升
                            agent.move(0, 5, np.pi / 4)

            # agent的角度态势不占优，劣势
            else:
                # agent大于enemy的攻击距离
                if agent.distance(enemy2) >= enemy2.CAPTURE_DIST:
                    # 判断敌方对我方的航向角小于22度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左俯冲，加大机动性
                            agent.move(0, 9, -3 * np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速俯冲，加大机动性
                            agent.move(0, -9, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右俯冲，加大机动性
                            agent.move(0, 9, 3 * np.pi / 4)
                        # 前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速前飞左转
                            agent.move(0, 2, -np.pi / 3)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速前飞
                            agent.move(0, 1, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速前飞右转
                            agent.move(0, 2, np.pi / 3)
                        # 上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        if heading_fai_v < -np.pi / 10:
                            # 匀速左爬升，加大机动性
                            agent.move(0, 8, -np.pi / 4)
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 匀速爬升，加大机动性
                            agent.move(0, 8, 0)
                        if np.pi / 10 < heading_fai_v:
                            # 匀速右爬升，加大机动性
                            agent.move(0, 8, np.pi / 4)

                # agent 小于enemy的攻击距离，并且角度劣势，执行防守角
                else:
                    # 持续调到防守角并且加速逃离
                    # 敌方相对于己方的位置信息[俯仰角，航向角]已算出，下来根据敌方在己方的相对位置来进行逃离
                    # 己方会朝敌方的相反方向飞行，这是保证距离远离，且角度过敌方攻击角基础上的90度
                    # 下方三个区域
                    if pitch_gammma < -np.pi / 10:
                        # 敌方在己方的左下后方
                        if heading_fai_v < -np.pi / 10:
                            # 敌方对己方的攻击角小于90度执行，己方向右前上方飞行
                            # while(agent2.target_angle(enemy) <=  np.pi/2):
                            # 加速右上爬升
                            agent.move(2, 5, np.pi / 4)
                        # 敌方在前下方区域，己方右转弯加速逃离
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速向上爬升
                            agent.move(2, 5, 0)
                        # 敌方在右下方区域
                        if np.pi / 10 < heading_fai_v:
                            # 加速左上爬升
                            agent.move(2, 5, -np.pi / 4)
                    # 敌方在前方三个区域
                    if -np.pi / 10 <= pitch_gammma <= np.pi / 10:
                        # 敌方在左方区域
                        if heading_fai_v < -np.pi / 10:
                            # 加速前飞右转
                            agent.move(2, 2, np.pi / 3)
                        # 敌方在前方区域
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速前飞右转
                            agent.move(2, 2, np.pi / 3)
                        # 敌方在右方区域
                        if np.pi / 10 < heading_fai_v:
                            # 加速前飞左转
                            agent.move(2, 2, -np.pi / 3)
                    # 敌方在上方三个区域
                    if np.pi / 10 < pitch_gammma:
                        # 敌方在左上方区域
                        if heading_fai_v < -np.pi / 10:
                            # 加速右俯冲
                            agent.move(2, 8, 3 * np.pi / 4)
                        # 敌方在前上方区域
                        if -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                            # 加速俯冲
                            agent.move(2, -8, 0)
                        # 敌方在右上方区域
                        if np.pi / 10 < heading_fai_v:
                            # 加速左俯冲
                            agent.move(2, 8, -3 * np.pi / 4)
        # agent.x -= abs(agent.y - agent2.y) * 0.000118
        # agent.y -= abs(agent.x - agent2.x) * 0.0000625
        # enemy.x -= abs(enemy.y - enemy2.y) * 0.000118
        # enemy.y -= abs(enemy.x - enemy2.x) * 0.0000625
        k += 1
        if k == 40000:
            break

    # 确定本轮的胜负结果
    win_value = AirCombat.win(agent, enemy)
    if win_value == 1:
        agent_wins += 1
        result_str = "Agent胜利"
    elif win_value == 0:
        enemy_wins += 1
        result_str = "Enemy胜利"
    else:  # win_value == 0.5
        tie_games += 1
        result_str = "平局"

    # 记录本轮的结果
    with open('AirCombat_WinRate_Results.csv', 'a', encoding='utf-8', newline='') as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow([round_num + 1, engagement_distance, enemy_gamma, enemy_fai_v, result_str, k, agent.z, enemy.z])

    # 输出本轮结果
    print(f"轮次 {round_num + 1}/{total_rounds}: {result_str}")
    print(f"  交战距离: {engagement_distance:.2f}m")
    print(f"  敌方角度: 俯仰角={enemy_gamma:.2f}rad, 航向角={enemy_fai_v:.2f}rad")
    print(f"  迭代次数: {k}, Agent高度: {agent.z:.2f}m, Enemy高度: {enemy.z:.2f}m")
    print(f"  实际距离检验: {actual_distance:.2f}m")

    # 每10轮输出一次当前统计
    if (round_num + 1) % 10 == 0:
        print(f"\n当前统计 ({round_num + 1}/{total_rounds}):")
        print(f"Agent胜率: {agent_wins / (round_num + 1):.2%}")
        print(f"Enemy胜率: {enemy_wins / (round_num + 1):.2%}")
        print(f"平局率: {tie_games / (round_num + 1):.2%}\n")

# 计算运行时间
# total_time = time.time() - start_time

# 输出最终统计结果
print("\n最终结果:")
print(f"总轮次: {total_rounds}")
print(f"Agent胜利: {agent_wins} ({agent_wins / total_rounds:.2%})")
print(f"Enemy胜利: {enemy_wins} ({enemy_wins / total_rounds:.2%})")
print(f"平局: {tie_games} ({tie_games / total_rounds:.2%})")
# print(f"总运行时间: {total_time:.2f}秒")

# 保存最终结果到文件
with open('AirCombat_FinalResults.txt', 'w', encoding='utf-8') as f:
    f.write("空战胜率测试最终结果\n")
    f.write("====================\n\n")
    f.write(f"总轮次: {total_rounds}\n")
    f.write(f"Agent胜利: {agent_wins} ({agent_wins / total_rounds:.2%})\n")
    f.write(f"Enemy胜利: {enemy_wins} ({enemy_wins / total_rounds:.2%})\n")
    f.write(f"平局: {tie_games} ({tie_games / total_rounds:.2%})\n")
    # f.write(f"总运行时间: {total_time:.2f}秒\n")

print("\n结果已保存到 'AirCombat_FinalResults.txt' 和 'AirCombat_WinRate_Results.csv'")