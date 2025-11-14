import os
import random
import copy
import math

import matplotlib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import style
from scipy.integrate import odeint
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import pearsonr

style.use("ggplot")
matplotlib.use('TkAgg')

# 物理约束参数（保持原定义不变）
CONTROL1_MAX = 3  # 速度变化量约束
CONTROL1_MIN = -3
OVERLOAD_MAX = 3  # 过载约束
OVERLOAD_MIN = -3
VELOCITY_MIN = 260  # 速度范围（m/s）
VELOCITY_MAX = 600
dt = 0.05263  # 时间步长（由中期报告Δt=0.05263定义）
g = 9.81  # 重力加速度（m/s²）
φr = 30  # 攻击角范围（度）
CAPTURE_DIST = 3000  # 攻击距离（m）
CAPTURE_ANGLE = np.pi / 12  # 攻击角（15度，rad）
MAX_STEPS = 1000  # 最大步数
MISSILE_EXPLODE_RADIUS = 10  # 导弹爆炸半径（m）

# 奖励参数（保持原定义不变）
SHOOT_REWARD = 100  # 胜利奖励
ENEMY_PENALITY = 60  # 失败惩罚
CRASH_PENALITY = 100  # 坠机惩罚
DRAW_PENALITY = 1  # 平局惩罚
MOVE_PENALITY = 0.3  # 移动惩罚


# -------------------------- 核心修改：简化版导弹模型 --------------------------
class SimplifiedMissile:
    """简化版导弹模型（基于飞机模型框架，简化动力学与制导）"""

    def __init__(self, launcher, target):
        # 1. 初始状态：继承发射方（战机）的位置、角度，速度为发射方的1.5倍
        self.x, self.y, self.z = launcher.x, launcher.y, launcher.z  # 初始位置
        self.gamma = launcher.gamma  # 初始俯仰角（与发射方一致）
        self.psi = launcher.fai_v  # 初始航向角（与发射方一致）
        self.v = launcher.velocity * 1.5  # 初始速度（比战机快50%，符合导弹特性）

        # 2. 简化物理参数（无需精确军工数据，保证仿真合理性）
        self.mass = 50  # 导弹质量（kg）
        self.F_thrust_const = 5000  # 恒定推力（N）
        self.t_engine_work = 3  # 发动机工作时间（3秒后关机）
        self.k_drag = 0.01  # 简化阻力系数（与速度成正比）
        self.K_guidance = 2  # 比例导引系数（控制制导激进程度）

        # 3. 状态记录
        self.t_flight = 0  # 飞行时间（s）
        self.target = target  # 追踪目标（敌方战机）
        # 轨迹记录（与战机格式一致，便于后续绘图）
        self.trc_x = [self.x]
        self.trc_y = [self.y]
        self.trc_z = [self.z]

    def thrust_model(self):
        """简化推力模型：3秒内恒定推力，之后关机"""
        if self.t_flight <= self.t_engine_work:
            return self.F_thrust_const
        else:
            return 0.0

    def drag_model(self):
        """简化阻力模型：与速度成正比，方向与飞行方向相反"""
        drag_magnitude = self.k_drag * self.v  # 阻力大小 = 系数×速度
        # 阻力分量（沿速度反方向分解）
        F_dx = -drag_magnitude * np.cos(self.gamma) * np.sin(self.psi)
        F_dy = -drag_magnitude * np.cos(self.gamma) * np.cos(self.psi)
        F_dz = -drag_magnitude * np.sin(self.gamma)
        return np.array([F_dx, F_dy, F_dz])

    def gravity_model(self):
        """重力模型：与战机一致，仅作用于z轴负方向"""
        F_g = self.mass * g
        return np.array([0, 0, -F_g])

    def proportional_guidance(self):
        """简化比例导引：让导弹角度向“目标视线角”靠拢"""
        # 计算导弹到目标的相对位置
        tx, ty, tz = self.target.x, self.target.y, self.target.z
        dx = tx - self.x
        dy = ty - self.y
        dz = tz - self.z
        dist = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

        # 避免除以零（极端情况：已接近目标）
        if dist < 1e-3:
            return self.gamma, self.psi

        # 计算“视线角”（导弹指向目标的理想角度）
        sight_gamma = np.arcsin(dz / dist)  # 视线俯仰角
        sight_psi = np.arctan2(dx, dy)  # 视线航向角（atan2(x,y)对应平面方向）

        # 角度调整：比例系数×（理想角度 - 当前角度），确保平滑调整
        new_gamma = self.gamma + self.K_guidance * (sight_gamma - self.gamma) * dt
        new_psi = self.psi + self.K_guidance * (sight_psi - self.psi) * dt

        # 角度范围限制（避免过度偏转）
        new_gamma = np.clip(new_gamma, -np.pi / 2, np.pi / 2)  # 俯仰角±90°
        new_psi = new_psi % (2 * np.pi)  # 航向角0~360°回绕
        return new_gamma, new_psi

    def update(self):
        """更新导弹状态（与战机update逻辑对齐：角度→力→加速度→速度→位置）"""
        self.t_flight += dt  # 累计飞行时间

        # 1. 制导调整角度（核心：比例导引）
        self.gamma, self.psi = self.proportional_guidance()

        # 2. 计算合力（推力+阻力+重力）
        # 推力分量（沿当前飞行方向分解）
        thrust = self.thrust_model()
        F_tx = thrust * np.cos(self.gamma) * np.sin(self.psi)
        F_ty = thrust * np.cos(self.gamma) * np.cos(self.psi)
        F_tz = thrust * np.sin(self.gamma)
        F_thrust = np.array([F_tx, F_ty, F_tz])

        # 叠加阻力和重力
        F_drag = self.drag_model()
        F_gravity = self.gravity_model()
        F_total = F_thrust + F_drag + F_gravity

        # 3. 计算加速度（牛顿第二定律：a=F/m）
        a_x = F_total[0] / self.mass
        a_y = F_total[1] / self.mass
        a_z = F_total[2] / self.mass

        # 4. 更新速度（速度=原速度+加速度×时间步）
        # 先分解原速度分量
        v_x_old = self.v * np.cos(self.gamma) * np.sin(self.psi)
        v_y_old = self.v * np.cos(self.gamma) * np.cos(self.psi)
        v_z_old = self.v * np.sin(self.gamma)
        # 更新速度分量
        v_x_new = v_x_old + a_x * dt
        v_y_new = v_y_old + a_y * dt
        v_z_new = v_z_old + a_z * dt
        # 重新计算合速度
        self.v = np.sqrt(v_x_new ** 2 + v_y_new ** 2 + v_z_new ** 2)

        # 5. 更新位置（位置=原位置+速度×时间步）
        self.x += v_x_new * dt
        self.y += v_y_new * dt
        self.z += v_z_new * dt

        # 6. 记录轨迹（用于后续绘图）
        self.trc_x.append(self.x)
        self.trc_y.append(self.y)
        self.trc_z.append(self.z)

    def check_hit(self):
        """命中判定：与原逻辑一致（距离≤爆炸半径）"""
        dist = np.sqrt((self.x - self.target.x) ** 2 +
                       (self.y - self.target.y) ** 2 +
                       (self.z - self.target.z) ** 2)
        return dist <= MISSILE_EXPLODE_RADIUS


# -------------------------- 原有AirCombat类（仅修改1行：导弹创建） --------------------------
class AirCombat:
    """空战环境主类（修复角度控制问题）"""

    def __init__(self):
        # 战机状态初始化（保持不变）
        self.agent = self._init_aircraft()  # 红方（我方）
        self.enemy = self._init_aircraft()  # 蓝方（敌方）
        self.missile = None  # 导弹实例（初始无）
        self.episode_step = 0
        self.W_e = np.array([0.4, 0.3, 0.2, 0.1])  # 初始态势权重
        self.prediction_error = 0  # 预测位置误差
        self.missile_trajectory = None  # 存储导弹轨迹

    def _init_aircraft(self):
        """初始化战机状态（保持不变）"""
        aircraft = type('Aircraft', (), {})()
        aircraft.x = np.random.randint(-3000, 3000)
        aircraft.y = np.random.randint(-3000, 3000)
        aircraft.z = np.random.randint(5000, 8000)
        aircraft.gamma = np.random.uniform(-np.pi / 6, np.pi / 6)  # 俯仰角（±30度）
        aircraft.fai_v = np.random.uniform(0, 2 * np.pi)  # 航向角
        aircraft.velocity = np.random.uniform(300, 400)  # 初始速度
        # 轨迹记录（新增角度轨迹）
        aircraft.trc_x = [aircraft.x]
        aircraft.trc_y = [aircraft.y]
        aircraft.trc_z = [aircraft.z]
        aircraft.trc_v = [aircraft.velocity]
        aircraft.trc_gamma = [aircraft.gamma]  # 俯仰角轨迹
        aircraft.trc_fai = [aircraft.fai_v]  # 航向角轨迹
        return aircraft

    def reset(self, scenario="equal"):
        """重置环境（保持不变）"""
        self.episode_step = 0
        self.missile = None
        self.missile_trajectory = None
        self.agent = self._init_aircraft()
        self.enemy = self._init_aircraft()

        # 场景初始化
        if scenario == "equal":  # 均势
            self.agent.z = 5000
            self.agent.velocity = 300
            self.enemy.z = 5000
            self.enemy.velocity = 300
            self.agent.fai_v = 0
            self.enemy.fai_v = np.pi
        elif scenario == "advantage":  # 红方优势
            self.agent.z = 5500
            self.agent.velocity = 350
            self.enemy.z = 4500
            self.enemy.velocity = 280
            self.agent.fai_v = 0
            self.enemy.fai_v = np.pi
        elif scenario == "disadvantage":  # 红方劣势
            self.agent.z = 4500
            self.agent.velocity = 280
            self.enemy.z = 5500
            self.enemy.velocity = 350
            self.agent.fai_v = 0
            self.enemy.fai_v = np.pi

        # 重置轨迹记录
        self.agent.trc_x = [self.agent.x]
        self.agent.trc_y = [self.agent.y]
        self.agent.trc_z = [self.agent.z]
        self.agent.trc_v = [self.agent.velocity]
        self.agent.trc_gamma = [self.agent.gamma]
        self.agent.trc_fai = [self.agent.fai_v]

        self.enemy.trc_x = [self.enemy.x]
        self.enemy.trc_y = [self.enemy.y]
        self.enemy.trc_z = [self.enemy.z]
        self.enemy.trc_v = [self.enemy.velocity]
        self.enemy.trc_gamma = [self.enemy.gamma]
        self.enemy.trc_fai = [self.enemy.fai_v]

        _, S_pred_initial = self.predict_blue_position()  # 获取初始预测态势值
        initial_state = self._get_state()
        return np.hstack([initial_state, [S_pred_initial]])

    def _get_state(self):
        """获取当前状态（保持不变）"""
        d_rb = self.distance(self.agent, self.enemy)  # 相对距离
        theta_rb = self.target_angle(self.agent, self.enemy)  # 红方对蓝方攻击角
        theta_br = self.target_angle(self.enemy, self.agent)  # 蓝方对红方攻击角
        v_diff = self.agent.velocity - self.enemy.velocity  # 速度差
        z_r = self.agent.z  # 红方高度
        return np.array([z_r, v_diff, d_rb, theta_rb, theta_br])

    def distance(self, a, b):
        """计算两战机距离（保持不变）"""
        return np.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)

    def target_angle(self, a, b):
        """计算a对b的攻击角（保持不变）"""
        d = self.distance(a, b)
        if d < 1e-3:
            return 0
        value = ((b.x - a.x) * np.cos(a.gamma) * np.sin(a.fai_v) +
                 (b.y - a.y) * np.cos(a.gamma) * np.cos(a.fai_v) +
                 (b.z - a.z) * np.sin(a.gamma)) / d
        value = np.clip(value, -1, 1)
        return np.arccos(value)

    def is_escape_condition(self, launcher, target):
        """判断是否满足不可逃逸条件（保持不变）"""
        d = self.distance(launcher, target)
        theta = self.target_angle(launcher, target)
        return d <= CAPTURE_DIST and theta <= CAPTURE_ANGLE

    def _dmove(self, x_input, t, control):
        """战机动力学模型（保持不变）"""
        velocity, gamma, fai = x_input  # 状态：速度、俯仰角、航向角
        nx, nz, guanzhuan = control  # 控制量：速度控制、过载、转向角

        # 1. 速度变化率（m/s²）- 保留原逻辑
        velocity_dot = g * (nx - np.sin(gamma))

        # 2. 俯仰角变化率（rad/s）- 主要由过载nz控制，转向角辅助微调
        gamma_dot = (g / velocity) * (nz * np.cos(guanzhuan) - np.cos(gamma))

        # 3. 航向角变化率（rad/s）- 主要由转向角guanzhuan控制
        fai_dot = g * nz * np.sin(guanzhuan) / (velocity * np.cos(gamma))
        return np.array([velocity_dot, gamma_dot, fai_dot])

    def move_aircraft(self, aircraft, action):
        """执行战机机动（保持不变）"""
        # 解析动作：[Δv（速度控制）, Δγ（过载nz）, Δψ（转向角guanzhuan）]
        nx = np.clip(action[0], CONTROL1_MIN, CONTROL1_MAX)  # 速度控制量（±3）
        nz = np.clip(action[1], OVERLOAD_MIN, OVERLOAD_MAX)  # 过载（±3）
        guanzhuan = np.clip(action[2], -np.pi / 12, np.pi / 12)  # 转向角（±15°）
        # 积分动力学方程
        x_input = [aircraft.velocity, aircraft.gamma, aircraft.fai_v]  # 初始状态
        control = [nx, nz, guanzhuan]  # 控制量
        t_span = [0, dt]  # 时间步长
        res = odeint(self._dmove, x_input, t_span, args=(control,))  # 数值积分

        # 提取积分结果（t=dt时的状态）
        new_v, new_gamma, new_fai = res[1]

        # 更新状态（增加物理限制）
        aircraft.velocity = np.clip(new_v, VELOCITY_MIN, VELOCITY_MAX)  # 速度限制
        aircraft.gamma = np.clip(new_gamma, -np.pi / 2, np.pi / 2)  # 俯仰角限制±90°
        aircraft.fai_v = new_fai % (2 * np.pi)  # 航向角0~360°回绕

        # 更新位置
        dx = aircraft.velocity * np.cos(aircraft.gamma) * np.sin(aircraft.fai_v) * dt
        dy = aircraft.velocity * np.cos(aircraft.gamma) * np.cos(aircraft.fai_v) * dt
        dz = aircraft.velocity * np.sin(aircraft.gamma) * dt
        aircraft.x += dx
        aircraft.y += dy
        aircraft.z += dz

        # 更新轨迹记录（包含角度）
        aircraft.trc_x.append(aircraft.x)
        aircraft.trc_y.append(aircraft.y)
        aircraft.trc_z.append(aircraft.z)
        aircraft.trc_v.append(aircraft.velocity)
        aircraft.trc_gamma.append(aircraft.gamma)
        aircraft.trc_fai.append(aircraft.fai_v)

    def evaluate_situation(self, a, b):
        """态势评估（保持不变）"""
        v1, v2 = a.velocity, b.velocity
        z1, z2 = a.z, b.z
        theta12 = self.target_angle(a, b)  # a对b的攻击角
        E1 = 0.5 * v1 ** 2 + g * z1  # a的能量
        E2 = 0.5 * v2 ** 2 + g * z2  # b的能量

        # 1. 速度态势
        S_v = (v1 / (2 * v2 + 1e-6)) * np.exp(-np.abs(v1 - 2 * v2) / (v1 + 1e-6))

        # 2. 角度态势（θ单位：度）
        theta_deg = np.degrees(theta12)
        if -30 <= theta_deg <= 30:
            S_o = 2 * (v1 / 600) * np.exp(-np.abs(theta_deg) / 15)
        else:
            S_o = 2 * (v1 / 600) * (0.36 - np.abs(theta_deg - 30) / (10 * 150))

        # 3. 能量态势
        if E1 / (E2 + 1e-6) >= 2:
            S_e = 1
        elif E1 / (E2 + 1e-6) <= 0.5:
            S_e = 0.1
        else:
            S_e = 1 + (0.9 * (E1 - 2 * E2)) / (1.5 * E2 + 1e-6)

        # 4. 高度态势
        delta_h = z1 - z2
        if delta_h < -2000:
            S_h = 0.1
        elif delta_h > 2000:
            S_h = 0.9
        else:
            S_h = 0.5 + 0.0002 * delta_h

        return np.array([S_v, S_o, S_e, S_h])

    def predict_blue_position(self):
        """多步渐进式轨迹预测（保持不变）"""
        blue = self.enemy
        step1_candidates = []

        # 第一步：生成27个候选位置（步长20）
        for dv in [-20, 0, 20]:
            for dgamma in [-np.pi / 9, 0, np.pi / 9]:  # ±20度（rad）
                for dpsi in [-np.pi / 9, 0, np.pi / 9]:
                    cand = copy.deepcopy(blue)
                    cand.velocity = np.clip(cand.velocity + dv, VELOCITY_MIN, VELOCITY_MAX)
                    cand.gamma += dgamma
                    cand.fai_v += dpsi
                    dx = cand.velocity * np.cos(cand.gamma) * np.sin(cand.fai_v) * dt
                    dy = cand.velocity * np.cos(cand.gamma) * np.cos(cand.fai_v) * dt
                    dz = cand.velocity * np.sin(cand.gamma) * dt
                    cand.x += dx
                    cand.y += dy
                    cand.z += dz
                    S = self.evaluate_situation(cand, self.agent)
                    S_total = np.dot(self.W_e, S)
                    step1_candidates.append((S_total, cand))

        # 第一步筛选：前5个候选位置
        step1_candidates.sort(reverse=True, key=lambda x: x[0])
        step2_candidates = [x[1] for x in step1_candidates[:5]]

        # 第二步：生成5×27=135个候选位置（步长10）
        step2_all = []
        for cand in step2_candidates:
            for dv in [-10, 0, 10]:
                for dgamma in [-np.pi / 18, 0, np.pi / 18]:  # ±10度（rad）
                    for dpsi in [-np.pi / 18, 0, np.pi / 18]:
                        cand2 = copy.deepcopy(cand)
                        cand2.velocity = np.clip(cand2.velocity + dv, VELOCITY_MIN, VELOCITY_MAX)
                        cand2.gamma += dgamma
                        cand2.fai_v += dpsi
                        dx = cand2.velocity * np.cos(cand2.gamma) * np.sin(cand2.fai_v) * dt
                        dy = cand2.velocity * np.cos(cand2.gamma) * np.cos(cand2.fai_v) * dt
                        dz = cand2.velocity * np.sin(cand2.gamma) * dt
                        cand2.x += dx
                        cand2.y += dy
                        cand2.z += dz
                        S = self.evaluate_situation(cand2, self.agent)
                        S_total = np.dot(self.W_e, S)
                        step2_all.append((S_total, cand2))

        # 第二步筛选：前3个候选位置
        step2_all.sort(reverse=True, key=lambda x: x[0])
        step3_candidates = [x[1] for x in step2_all[:3]]

        # 第三步：生成3×27=81个候选位置（步长5）
        step3_all = []
        for cand in step3_candidates:
            for dv in [-5, 0, 5]:
                for dgamma in [-np.pi / 36, 0, np.pi / 36]:  # ±5度（rad）
                    for dpsi in [-np.pi / 36, 0, np.pi / 36]:
                        cand3 = copy.deepcopy(cand)
                        cand3.velocity = np.clip(cand3.velocity + dv, VELOCITY_MIN, VELOCITY_MAX)
                        cand3.gamma += dgamma
                        cand3.fai_v += dpsi
                        dx = cand3.velocity * np.cos(cand3.gamma) * np.sin(cand3.fai_v) * dt
                        dy = cand3.velocity * np.cos(cand3.gamma) * np.cos(cand3.fai_v) * dt
                        dz = cand3.velocity * np.sin(cand3.gamma) * dt
                        cand3.x += dx
                        cand3.y += dy
                        cand3.z += dz
                        S = self.evaluate_situation(cand3, self.agent)
                        S_total = np.dot(self.W_e, S)
                        step3_all.append((S_total, cand3))

        # 第三步筛选：最优预测点
        step3_all.sort(reverse=True, key=lambda x: x[0])
        best_S, best_cand = step3_all[0]

        # 计算预测误差
        blue_next = copy.deepcopy(blue)
        self.move_aircraft(blue_next, [0, 0, 0])  # 蓝方无动作时的实际位置
        self.prediction_error = self.distance(best_cand, blue_next)

        return (best_cand.x, best_cand.y, best_cand.z), best_S

    def calculate_reward(self, winner, S_pred):
        """计算奖励（保持不变）"""
        # 短期态势奖励
        S_curr = np.dot(self.W_e, self.evaluate_situation(self.enemy, self.agent))
        short_reward = 0.5 * (S_curr - S_pred)  # 鼓励降低蓝方当前态势

        # 距离惩罚（避免脱离战斗）
        d_rb = self.distance(self.agent, self.enemy)
        dist_penalty = 0.3 * np.clip(d_rb - 2000, 0, 1000) / 1000

        # 长期胜负奖励
        if winner == "agent":
            long_reward = SHOOT_REWARD
        elif winner == "enemy":
            long_reward = -ENEMY_PENALITY
        elif winner == "crash":
            long_reward = -CRASH_PENALITY
        elif winner == "draw":
            long_reward = -DRAW_PENALITY
        else:
            long_reward = 0

        # 总奖励
        return short_reward - dist_penalty + 0.9 * long_reward

    def step(self, action):
        """环境步进（仅修改1行：导弹创建时调用SimplifiedMissile）"""
        self.episode_step += 1
        done = False
        winner = None

        # 1. 执行红方动作
        self.move_aircraft(self.agent, action)

        # 2. 蓝方动作（攻防兼备专家算法）
        blue_action = self._blue_expert_action()
        self.move_aircraft(self.enemy, blue_action)

        # 3. 导弹处理（核心修改：将Missile_AIM9X改为SimplifiedMissile）
        if self.missile is not None:
            self.missile.update()
            # 检查导弹命中
            if self.missile.check_hit():
                done = True
                winner = "agent"
                self.missile_trajectory = (self.missile.trc_x, self.missile.trc_y, self.missile.trc_z)
            # 导弹超时（飞行时间＞10s）
            elif self.missile.t_flight > 10:
                self.missile_trajectory = (self.missile.trc_x, self.missile.trc_y, self.missile.trc_z)
                self.missile = None
        else:
            # 检查红方是否满足发射条件：满足则创建简化导弹
            if self.is_escape_condition(self.agent, self.enemy):
                self.missile = SimplifiedMissile(self.agent, self.enemy)  # 仅修改这一行

        # 4. 检查结束条件（保持不变）
        # 坠机（高度＜50m）
        if self.agent.z < 50:
            done = True
            winner = "crash"
        elif self.enemy.z < 50:
            done = True
            winner = "agent"
        # 超时
        elif self.episode_step >= MAX_STEPS:
            done = True
            winner = "draw"
        # 蓝方满足发射条件
        if not done and self.is_escape_condition(self.enemy, self.agent):
            done = True
            winner = "enemy"

        # 5. 轨迹预测（保持不变）
        _, S_pred = self.predict_blue_position()

        # 6. 计算奖励（保持不变）
        reward = self.calculate_reward(winner, S_pred)

        # 7. 获取下一状态（保持不变）
        next_state = np.hstack([self._get_state(), [S_pred]])

        return next_state, reward, done, winner

    def _blue_expert_action(self):
        """蓝方专家动作（保持不变）"""
        # 1. 优先防坠机（最高优先级，避免随机动作导致坠机）
        if self.enemy.z < 200:
            return [0, OVERLOAD_MAX, 0]  # 强制最大过载爬升

        # 2. 预设典型动作列表（涵盖俯仰/航向单一操作、组合操作）
        typical_actions = [
            # 单一角度操作
            [0, 1.2, 0],  # 俯仰角增大（爬升）
            [0, 0.5, 0],  # 俯仰角变小（俯冲）
            [0, 0.8, np.pi / 12],  # 航向角增大（右转）
            [0, 0.8, -np.pi / 12],  # 航向角变小（左转）
            [0, 0.9, 0],  # 俯仰角稳定（平飞）
            # 极速动作
            [0, 2.5, 0],  # 急速拉升
            [0, -1, 0],  # 急速俯冲
            [0, 1.5, np.pi / 6],  # 急速右转
            [0, 1.5, -np.pi / 6],  # 急速左转
            # 组合极速动作
            [0, 2.5, np.pi / 6],  # 急速拉升+右转
            [0, -1, -np.pi / 6],  # 急速拉升+左转
            # 组合角度操作
            [0, 1.2, np.pi / 12],  # 爬升+右转
            [0, 0.5, -np.pi / 12],  # 俯冲+左转
            [0, 0.9, np.pi / 12],  # 平飞+右转
            [0, 1.1, -np.pi / 18],  # 爬升+慢左转
            [0, 0.7, np.pi / 18]  # 轻微俯冲+慢右转
        ]

        # 3. 从预设动作中随机选择一个返回
        return random.choice(typical_actions)

    def render(self, episode):
        """绘制3D轨迹（保持不变，兼容简化导弹的轨迹记录）"""
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(self.agent.trc_x, self.agent.trc_y, self.agent.trc_z, c='red', label='Red (Agent)')
        ax.plot(self.enemy.trc_x, self.enemy.trc_y, self.enemy.trc_z, c='blue', label='Blue (Enemy)')
        ax.scatter(self.agent.trc_x[0], self.agent.trc_y[0], self.agent.trc_z[0], c='darkred', s=50, label='Red Start')
        ax.scatter(self.enemy.trc_x[0], self.enemy.trc_y[0], self.enemy.trc_z[0], c='darkblue', s=50,
                   label='Blue Start')

        if self.missile_trajectory is not None:
            m_trc_x, m_trc_y, m_trc_z = self.missile_trajectory
            ax.plot(m_trc_x, m_trc_y, m_trc_z, c='green', linestyle='--', linewidth=2, label='Missile')
            ax.scatter(m_trc_x[0], m_trc_y[0], m_trc_z[0], c='orange', s=60, marker='^', label='Missile Launch')
            ax.scatter(m_trc_x[-1], m_trc_y[-1], m_trc_z[-1], c='red', s=80, marker='x', label='Missile End')
        elif self.missile is not None:
            ax.plot(self.missile.trc_x, self.missile.trc_y, self.missile.trc_z, c='green', linestyle='--', linewidth=2,
                    label='Missile')
            ax.scatter(self.missile.trc_x[0], self.missile.trc_y[0], self.missile.trc_z[0], c='orange', s=60,
                       marker='^', label='Missile Launch')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'Air Combat Trajectory (Episode {episode})')
        ax.legend()
        os.makedirs('trajectory', exist_ok=True)
        random_shu = random.randint(1, 100)
        plt.savefig(f'trajectory/episode_{episode}__{random_shu}.png')
        plt.close()

    def get_prediction_error(self):
        """获取预测位置误差（保持不变）"""
        return self.prediction_error


# -------------------------- 测试代码（可选） --------------------------
if __name__ == "__main__":
    # 初始化空战环境
    env = AirCombat()
    # 重置为均势场景
    state = env.reset(scenario="equal")

    # 运行1个episode（随机动作测试）
    for episode in range(1):
        done = False
        total_reward = 0
        step = 0
        while not done:
            # 生成随机动作（红方）：[速度控制, 过载, 转向角]
            action = [
                random.uniform(CONTROL1_MIN, CONTROL1_MAX),
                random.uniform(OVERLOAD_MIN, OVERLOAD_MAX),
                random.uniform(-np.pi / 12, np.pi / 12)
            ]
            # 环境步进
            next_state, reward, done, winner = env.step(action)
            total_reward += reward
            step += 1
            # 打印进度（每100步）
            if step % 100 == 0:
                print(f"Step: {step}, Reward: {total_reward:.2f}, Winner: {winner}")

        # 绘制轨迹图
        env.render(episode=episode)
        print(f"Episode {episode} End: Total Reward={total_reward:.2f}, Winner={winner}")