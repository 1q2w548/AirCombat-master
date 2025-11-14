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

matplotlib.use('TkAgg')
"""
两个专家算法对战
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
t = np.linspace(0, 1, 20)  # 产生20个点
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


def critic(X):
    n, m = X.shape
    Z = standard(X)  # 标准化X，去量纲
    R = np.array(pd.DataFrame(Z, dtype=np.float64).corr())  # 计算相关系数
    delta = np.zeros(m)  # 创建矩阵
    c = np.zeros(m)  # 创建矩阵
    v = np.zeros(m)  # 创建矩阵
    me = np.zeros(m)  # 创建矩阵
    for j in range(m):
        me[j] = np.mean(Z[:, j])  # 计算均值
        delta[j] = Z[:, j].std()  # 计算标准差
        v[j] = delta[j] / me[j]  # 计算变异系数
        c[j] = R.shape[0] - R[:, j].sum()
    C = v * c  # 参照基于改进CRITIC_G1法组合_省略_权云模型的高阶段充填体稳定性分析
    C_sum = np.sum(C)
    if C_sum != 0 and not np.isnan(C_sum):
        w = C / C_sum
    else:
        w = np.zeros_like(C)
    rk = [4, 8, 2, 1.0]
    w1 = []
    for j in range(4):
        wk = (1 + rk[1] * rk[2] * rk[3] + rk[2] * rk[3] + rk[3]) ** (-1)
        w1.append(rk[j] * wk)
    w1 = np.mat(w1)
    W = np.mat(w)
    W2 = np.multiply(W, w1)
    c = np.dot(W, w1.T)
    if c != 0 and not np.isnan(c):
        w = W2 / c
    else:
        w = np.zeros_like(W2)
    return np.round(w, 4)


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
        self.x = np.random.randint(-3000, 3000)
        self.y = np.random.randint(-3000, 3000)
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
        self.action_dim = 27
        self.state_dim = 5
        self.my_matrix1 = pd.DataFrame(columns=range(4))
        self.reward = 0
        self.action_bound = 1  # 动作的最大范围
        self.agent = None
        self.enemy = None
        self.bound_low = np.array([-3, -3, -np.pi])
        self.bound_high = np.array([3, 3, np.pi])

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

    # 动作库
    def action(self, choise):
        if isinstance(choise, np.ndarray):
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
        velocity_ = g * (nx - np.sin(gamma))  # 米每秒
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
        self.agent.z = 5000
        self.agent.gamma = 0
        self.enemy.z = 5000
        self.enemy.gamma = 0
        self.my_matrix1 = pd.DataFrame(columns=range(4))
        self.reward = 0  # 累计奖励
        self.agent.trc_x = []
        self.agent.trc_y = []
        self.agent.trc_z = []
        self.enemy.trc_x = []
        self.enemy.trc_y = []
        self.enemy.trc_z = []
        self.agent.trc_x.append(self.agent.x)
        self.agent.trc_y.append(self.agent.y)
        self.agent.trc_z.append(self.agent.z)
        self.enemy.trc_x.append(self.enemy.x)
        self.enemy.trc_y.append(self.enemy.y)
        self.enemy.trc_z.append(self.enemy.z)
        # 返回观测值
        observation = np.array(
            [self.agent.z, self.agent.velocity - self.enemy.velocity,
             AirCombat.distance(self.enemy, self.agent),
             AirCombat.target_angle(self.agent, self.enemy),
             AirCombat.target_angle(self.enemy, self.agent)])
        self.episode_step = 0
        return observation

    def step(self):
        self.episode_step += 1
        time_expired = self.episode_step >= self.MAX_STEPS
        # 深复制飞机信息
        agent2 = copy.deepcopy(self.agent)
        enemy2 = copy.deepcopy(self.enemy)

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

        # 智能体策略部分
        max_angle2 = 0
        distance_min2 = 0
        higher_z_agent = agent2.z
        j2 = 0
        h_min_agent = -1000

        for i in range(27):
            agent_action = copy.deepcopy(self.agent)  # 深复制 agent
            agent_action.action(i)  # 执行当前动作
            distance_agent = AirCombat.distance(agent_action, enemy2)  # 计算与敌方的距离
            angle_to_enemy = AirCombat.target_angle(enemy2, agent2)  # 敌方视角中的agent角度

            # 防止坠机策略
            if agent2.z < 2000:
                if agent_action.z - higher_z_agent > h_min_agent:
                    j2 = i
                    h_min_agent = agent_action.z - higher_z_agent
            else:
                # 逃跑策略
                # 角度条件和距离条件设定
                if angle_to_enemy <= enemy2.CAPTURE_ANGLE * 2 and agent2.CAPTURE_DIST < enemy2.CAPTURE_DIST and distance_agent < enemy2.CAPTURE_DIST * 2:
                    if AirCombat.target_angle(enemy2, agent_action) > max_angle2:  # 如果这个动作可以使得agent的攻击角更大，则选择这个动作
                        max_angle2 = AirCombat.target_angle(enemy2, agent_action)
                        j2 = i
                else:
                    if distance_min2 == 0:
                        distance_min2 = distance_agent
                    if distance_min2 > distance_agent:
                        distance_min2 = distance_agent
                        j2 = i

        self.agent.action(j2)  # 执行选择的动作
        self.agent.CAPTURE_DIST = 2000 + (self.agent.velocity - 400) * 1.5

        self.agent.trc_x.append(self.agent.x)
        self.agent.trc_y.append(self.agent.y)
        self.agent.trc_z.append(self.agent.z)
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

    """
    绘图部分 - 优化：agent获胜时绘制绿色曲线连接双方终点
    """

    def render(self, eipoch_num, info):
        matplotlib.use('TkAgg')
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title("Air flight 3D trajectory")
        ax.set_xlabel('x/m')
        ax.set_ylabel('y/m')
        ax.set_zlabel('z/m')

        # 绘制双方轨迹
        ax.plot(self.agent.trc_x, self.agent.trc_y, self.agent.trc_z, c='red', label='agent')
        ax.plot(self.enemy.trc_x, self.enemy.trc_y, self.enemy.trc_z, c='blue', label='enemy')

        # 绘制双方起点
        ax.scatter(self.agent.trc_x[0], self.agent.trc_y[0], self.agent.trc_z[0],
                   c='pink', linewidths=2, label='agent start')
        ax.scatter(self.enemy.trc_x[0], self.enemy.trc_y[0], self.enemy.trc_z[0],
                   c='purple', linewidths=2, label='enemy start')

        # 当agent获胜时，绘制绿色曲线连接双方最后位置
        if info == 'agent' or info == 'enemy':
            # 获取双方最后位置
            agent_last_x = self.agent.trc_x[-1]
            agent_last_y = self.agent.trc_y[-1]
            agent_last_z = self.agent.trc_z[-1]

            enemy_last_x = self.enemy.trc_x[-1]
            enemy_last_y = self.enemy.trc_y[-1]
            enemy_last_z = self.enemy.trc_z[-1]

            # 生成中间点，绘制微微曲线（模拟导弹轨迹）
            num_points = 100  # 曲线点数
            t_curve = np.linspace(0, 1, num_points)
            # x和y方向线性过渡，z方向增加微小弧度
            x_curve = agent_last_x + (enemy_last_x - agent_last_x) * t_curve
            y_curve = agent_last_y + (enemy_last_y - agent_last_y) * t_curve
            z_curve = agent_last_z + (enemy_last_z - agent_last_z) * t_curve + \
                      30 * np.sin(np.pi * t_curve)  # 微小弧度

            # 绘制绿色曲线
            ax.plot(x_curve, y_curve, z_curve, c='green', linestyle='--', linewidth=2, label='hit trajectory')
            if info == 'agent':
                ax.scatter(agent_last_x, agent_last_y, agent_last_z, c='orange', s=60, marker='^', label='Missile Launch')
                ax.scatter(enemy_last_x, enemy_last_y, enemy_last_z, c='red', s=80, marker='x', label='Missile End')
            else:
                ax.scatter(enemy_last_x, enemy_last_y, enemy_last_z, c='orange', s=60, marker='^', label='Missile Launch')
                ax.scatter(agent_last_x, agent_last_y, agent_last_z, c='red', s=80, marker='x', label='Missile End')
        # 添加图例
        ax.legend()

        # 保存图片
        figure_save_path = "../combat_trajectory"
        if not os.path.exists(figure_save_path):
            os.makedirs(figure_save_path)
        plt.savefig(os.path.join(figure_save_path, f'tra1{eipoch_num}.png'))
        plt.close()