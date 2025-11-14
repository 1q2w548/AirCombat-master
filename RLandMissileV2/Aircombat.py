import os
import random

import matplotlib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import style
from scipy.integrate import odeint
from mpl_toolkits.mplot3d import Axes3D
import math
import copy
from scipy.stats import pearsonr

style.use("ggplot")
matplotlib.use('TkAgg')

# 物理约束参数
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

# 奖励参数
SHOOT_REWARD = 100  # 胜利奖励
ENEMY_PENALITY = 60  # 失败惩罚
CRASH_PENALITY = 100  # 坠机惩罚
DRAW_PENALITY = 1  # 平局惩罚
MOVE_PENALITY = 0.3  # 移动惩罚


class Missile_AIM9X:
    """AIM-9X导弹模型（基于中期报告公式）"""
    def __init__(self, launcher, target):
        # 发射参数
        self.x, self.y, self.z = launcher.x, launcher.y, launcher.z  # 初始位置（与发射方一致）
        self.v = 600  # 导弹初始速度（m/s，AIM-9X典型速度）
        self.gamma = launcher.gamma  # 俯仰角（与发射方一致）
        self.psi = launcher.fai_v  # 航向角（与发射方一致）
        self.mass = 85  # 导弹质量（kg，AIM-9X参数）
        self.S_ref = 0.05  # 参考面积（m²）
        self.C_d = 0.22  # 阻力系数（中期报告定义）
        self.rho = 1.225  # 空气密度（kg/m³）
        self.t_engine = 3  # 发动机工作时间（s，中期报告定义）
        self.F0 = 18000  # 初始推力（N，AIM-9X参数）
        self.t_flight = 0  # 飞行时间
        self.K_p = 3  # 比例导引系数（中期报告推荐值）
        self.target = target  # 目标战机
        # 【新增】导弹轨迹记录
        self.trc_x = [self.x]  # 记录X坐标轨迹
        self.trc_y = [self.y]  # 记录Y坐标轨迹
        self.trc_z = [self.z]  # 记录Z坐标轨迹

    def thrust_model(self):
        """发动机推力模型"""
        if self.t_flight <= self.t_engine:
            return self.F0 * (1 - self.t_flight / self.t_engine)  # 推力随时间线性衰减
        else:
            return 0  # 发动机关机

    def drag_model(self):
        """空气阻力模型"""
        F_d = 0.5 * self.rho * self.v ** 2 * self.C_d * self.S_ref
        # 阻力分量（与速度方向相反）
        F_dx = -F_d * np.cos(self.gamma) * np.sin(self.psi)
        F_dy = -F_d * np.cos(self.gamma) * np.cos(self.psi)
        F_dz = -F_d * np.sin(self.gamma)
        return np.array([F_dx, F_dy, F_dz])

    def gravity_model(self):
        """重力模型（中期报告公式）"""
        F_g = self.mass * g
        return np.array([0, 0, -F_g])  # 重力仅作用于z轴负方向

    def proportional_guidance(self):
        """比例导引法"""
        # 计算目标位置与相对距离
        tx, ty, tz = self.target.x, self.target.y, self.target.z
        dx = tx - self.x
        dy = ty - self.y
        dz = tz - self.z
        r = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        if r < 1e-3:
            return self.gamma, self.psi  # 避免除以零

        # 计算视线角变化率
        theta_t = self.target.gamma  # 目标俯仰角
        theta_m = self.gamma  # 导弹俯仰角
        dot_los = self.K_p * (self.target.velocity * np.sin(theta_t) - self.v * np.sin(theta_m)) / r

        # 更新俯仰角和航向角（中期报告式14-15）
        new_gamma = self.gamma + dot_los * dt
        new_psi = self.psi + dot_los * dt * np.cos(new_gamma)  # 航向角调整与俯仰角耦合
        return new_gamma, new_psi

    def update(self):
        """更新导弹状态"""
        self.t_flight += dt
        # 1. 更新角度（比例导引）
        self.gamma, self.psi = self.proportional_guidance()

        # 2. 计算合力
        F_thrust = self.thrust_model()
        # 推力分量（沿导弹飞行方向）
        F_tx = F_thrust * np.cos(self.gamma) * np.sin(self.psi)
        F_ty = F_thrust * np.cos(self.gamma) * np.cos(self.psi)
        F_tz = F_thrust * np.sin(self.gamma)
        F_thrust = np.array([F_tx, F_ty, F_tz])

        F_drag = self.drag_model()
        F_gravity = self.gravity_model()
        F_total = F_thrust + F_drag + F_gravity

        # 3. 计算加速度（F=ma）
        a_x = F_total[0] / self.mass
        a_y = F_total[1] / self.mass
        a_z = F_total[2] / self.mass

        # 4. 更新速度
        self.v_x = self.v * np.cos(self.gamma) * np.sin(self.psi) + a_x * dt
        self.v_y = self.v * np.cos(self.gamma) * np.cos(self.psi) + a_y * dt
        self.v_z = self.v * np.sin(self.gamma) + a_z * dt
        self.v = np.sqrt(self.v_x ** 2 + self.v_y ** 2 + self.v_z ** 2)

        # 5. 更新位置
        self.x += self.v_x * dt
        self.y += self.v_y * dt
        self.z += self.v_z * dt

        # 【新增】更新轨迹记录
        self.trc_x.append(self.x)
        self.trc_y.append(self.y)
        self.trc_z.append(self.z)

    def check_hit(self):
        """检查是否命中目标（10米内爆炸）"""
        r = np.sqrt((self.x - self.target.x) ** 2 + (self.y - self.target.y) ** 2 + (self.z - self.target.z) ** 2)
        return r <= MISSILE_EXPLODE_RADIUS


class AirCombat:
    """空战环境主类（含战机、导弹、轨迹预测）"""
    def __init__(self):
        # 战机状态初始化
        self.agent = self._init_aircraft()  # 红方（我方）
        self.enemy = self._init_aircraft()  # 蓝方（敌方）
        self.missile = None  # 导弹实例（初始无）
        self.episode_step = 0
        self.W_e = np.array([0.4, 0.3, 0.2, 0.1])  # 初始态势权重
        self.prediction_error = 0  # 预测位置误差
        # 【新增】存储导弹轨迹（避免超时后丢失）
        self.missile_trajectory = None  # 格式：(trc_x, trc_y, trc_z)

    def _init_aircraft(self):
        """初始化战机状态"""
        aircraft = type('Aircraft', (), {})()
        aircraft.x = np.random.randint(-3000, 3000)
        aircraft.y = np.random.randint(-3000, 3000)
        aircraft.z = np.random.randint(5000, 8000)
        aircraft.gamma = np.random.uniform(-np.pi/6, np.pi/6)  # 俯仰角（±30度）
        aircraft.fai_v = np.random.uniform(0, 2*np.pi)  # 航向角
        aircraft.velocity = np.random.uniform(300, 400)  # 初始速度
        aircraft.control1 = 0  # 速度控制量
        aircraft.control2 = 0  # 过载控制量
        aircraft.control3 = 0  # 转向控制量
        # 轨迹记录
        aircraft.trc_x = [aircraft.x]
        aircraft.trc_y = [aircraft.y]
        aircraft.trc_z = [aircraft.z]
        aircraft.trc_v = [aircraft.velocity]
        return aircraft

    def reset(self, scenario="equal"):
        """重置环境（支持均势、优势、劣势场景，中期报告定义）"""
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
        self.enemy.trc_x = [self.enemy.x]
        self.enemy.trc_y = [self.enemy.y]
        self.enemy.trc_z = [self.enemy.z]
        self.enemy.trc_v = [self.enemy.velocity]

        _, S_pred_initial = self.predict_blue_position()  # 获取初始预测态势值

        # 返回初始状态（5维基础状态 + 1维预测态势值 → 6维）
        initial_state = self._get_state()
        return np.hstack([initial_state, [S_pred_initial]])


    def _get_state(self):
        """获取当前状态（决策层输入）"""
        d_rb = self.distance(self.agent, self.enemy)  # 相对距离
        theta_rb = self.target_angle(self.agent, self.enemy)  # 红方对蓝方攻击角
        theta_br = self.target_angle(self.enemy, self.agent)  # 蓝方对红方攻击角
        v_diff = self.agent.velocity - self.enemy.velocity  # 速度差
        z_r = self.agent.z  # 红方高度
        return np.array([z_r, v_diff, d_rb, theta_rb, theta_br])

    def distance(self, a, b):
        """计算两战机距离"""
        return np.sqrt((a.x - b.x)**2 + (a.y - b.y)**2 + (a.z - b.z)**2)

    def target_angle(self, a, b):
        """计算a对b的攻击角（中期报告公式）"""
        d = self.distance(a, b)
        if d < 1e-3:
            return 0
        value = ((b.x - a.x)*np.cos(a.gamma)*np.sin(a.fai_v) +
                 (b.y - a.y)*np.cos(a.gamma)*np.cos(a.fai_v) +
                 (b.z - a.z)*np.sin(a.gamma)) / d
        value = np.clip(value, -1, 1)
        return np.arccos(value)

    def is_escape_condition(self, launcher, target):
        """判断是否满足不可逃逸条件"""
        d = self.distance(launcher, target)
        theta = self.target_angle(launcher, target)
        return d <= CAPTURE_DIST and theta <= CAPTURE_ANGLE

    def _dmove(self, x_input, t, control):  # 新增t参数，位置在x_input之后、control之前
        """战机动力学模型（中期报告微分方程）"""
        velocity, gamma, fai = x_input
        nx, nz, guanzhuan = control
        # 速度变化率（m/s²）
        velocity_dot = g * (nx - np.sin(gamma))
        # 俯仰角变化率（rad/s）
        gamma_dot = (g / velocity) * (nz * np.cos(guanzhuan) - np.cos(gamma))
        # 航向角变化率（rad/s）- 修正分母防止cos(gamma)=0导致的除零错误
        gamma_clip = gamma + 1e-6  # 微小值偏移，避免gamma=±π/2时cos值为0
        fai_dot = (g * nz * np.sin(guanzhuan)) / (velocity * np.cos(gamma_clip))
        return np.array([velocity_dot, gamma_dot, fai_dot])

    def move_aircraft(self, aircraft, action):
        """执行战机机动（动作：[Δv, Δγ, Δψ]）"""
        # 解析动作（控制量）
        nx = np.clip(action[0], CONTROL1_MIN, CONTROL1_MAX)
        nz = np.clip(action[1], OVERLOAD_MIN, OVERLOAD_MAX)
        guanzhuan = np.clip(action[2], -np.pi/12, np.pi/12)  # 转向角限制（±15度）

        # 积分动力学方程
        x_input = [aircraft.velocity, aircraft.gamma, aircraft.fai_v]
        control = [nx, nz, guanzhuan]
        t_span = [0, dt]
        res = odeint(self._dmove, x_input, t_span, args=(control,))
        new_v, new_gamma, new_fai = res[1]

        # 更新状态（速度限制）
        aircraft.velocity = np.clip(new_v, VELOCITY_MIN, VELOCITY_MAX)
        aircraft.gamma = new_gamma
        aircraft.fai_v = new_fai

        # 更新位置
        dx = aircraft.velocity * np.cos(aircraft.gamma) * np.sin(aircraft.fai_v) * dt
        dy = aircraft.velocity * np.cos(aircraft.gamma) * np.cos(aircraft.fai_v) * dt
        dz = aircraft.velocity * np.sin(aircraft.gamma) * dt
        aircraft.x += dx
        aircraft.y += dy
        aircraft.z += dz

        # 记录轨迹
        aircraft.trc_x.append(aircraft.x)
        aircraft.trc_y.append(aircraft.y)
        aircraft.trc_z.append(aircraft.z)
        aircraft.trc_v.append(aircraft.velocity)

    def evaluate_situation(self, a, b):
        """态势评估（中期报告公式）"""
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
        """多步渐进式轨迹预测（中期报告流程）"""
        blue = self.enemy
        step1_candidates = []

        # 第一步：生成27个候选位置（步长20）
        for dv in [-20, 0, 20]:
            for dgamma in [-np.pi/9, 0, np.pi/9]:  # ±20度（rad）
                for dpsi in [-np.pi/9, 0, np.pi/9]:
                    # 复制蓝方状态
                    cand = copy.deepcopy(blue)
                    # 调整状态（步长20）
                    cand.velocity = np.clip(cand.velocity + dv, VELOCITY_MIN, VELOCITY_MAX)
                    cand.gamma += dgamma
                    cand.fai_v += dpsi
                    # 计算位置
                    dx = cand.velocity * np.cos(cand.gamma) * np.sin(cand.fai_v) * dt
                    dy = cand.velocity * np.cos(cand.gamma) * np.cos(cand.fai_v) * dt
                    dz = cand.velocity * np.sin(cand.gamma) * dt
                    cand.x += dx
                    cand.y += dy
                    cand.z += dz
                    # 计算态势值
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
                for dgamma in [-np.pi/18, 0, np.pi/18]:  # ±10度（rad）
                    for dpsi in [-np.pi/18, 0, np.pi/18]:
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
                for dgamma in [-np.pi/36, 0, np.pi/36]:  # ±5度（rad）
                    for dpsi in [-np.pi/36, 0, np.pi/36]:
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

        # 计算预测误差（与蓝方下一实际位置的误差）
        blue_next = copy.deepcopy(blue)
        self.move_aircraft(blue_next, [0, 0, 0])  # 蓝方无动作时的实际位置
        self.prediction_error = self.distance(best_cand, blue_next)

        return (best_cand.x, best_cand.y, best_cand.z), best_S

    def calculate_reward(self, winner, S_pred):
        """计算奖励（短期+长期）"""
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
        """环境步进（执行动作，返回状态、奖励、结束标志、胜负结果）"""
        self.episode_step += 1
        done = False
        winner = None

        # 1. 执行红方动作
        self.move_aircraft(self.agent, action)

        # 2. 蓝方动作（攻防兼备专家算法：优先防坠机→规避→拉开距离）
        blue_action = self._blue_expert_action()
        self.move_aircraft(self.enemy, blue_action)

        # 3. 导弹处理（若已发射，更新导弹状态；若未发射，检查是否满足发射条件）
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
            # 检查红方是否满足发射条件
            if self.is_escape_condition(self.agent, self.enemy):
                self.missile = Missile_AIM9X(self.agent, self.enemy)

        # 4. 检查结束条件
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
        # 蓝方满足发射条件（若红方未命中，蓝方获胜）
        if not done and self.is_escape_condition(self.enemy, self.agent):
            done = True
            winner = "enemy"

        # 5. 轨迹预测（获取预测点态势值）
        _, S_pred = self.predict_blue_position()

        # 6. 计算奖励
        reward = 1

        # 7. 获取下一状态（融入预测态势值）
        next_state = np.hstack([self._get_state()])

        return next_state, reward, done, winner

    def _blue_expert_action(self):
        """优化后的蓝方专家动作（强化主动接近红方，优先缩短距离）"""
        blue = self.enemy  # 蓝方战机实例
        red = self.agent  # 红方战机实例（目标）

        # 1. 基础安全检查（最高优先级）
        # 防坠机：高度越低，爬升越激进
        if blue.z < 300:
            climb_overload = np.clip(3 - (blue.z / 100), 1.5, 3)  # 动态调整爬升强度
            return [0, climb_overload, 0]
        # 速度边界修正（避免超出物理极限）
        if blue.velocity < VELOCITY_MIN + 50:
            return [2, 0, 0]  # 加速至安全速度
        if blue.velocity > VELOCITY_MAX - 50:
            return [-1, 0, 0]  # 减速至安全速度

        # 核心变量：计算红蓝相对位置与方向
        d_rb = self.distance(blue, red)  # 蓝红距离
        dx = red.x - blue.x  # x方向相对位移（红方-蓝方）
        dy = red.y - blue.y  # y方向相对位移（红方-蓝方）
        dir_angle = np.arctan2(dx, dy)  # 红方相对于蓝方的方向角（弧度）
        angle_diff = dir_angle - blue.fai_v  # 蓝方当前航向与目标方向的夹角
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi  # 归一化到[-π, π]

        # 2. 防御场景（被红方锁定时优先规避，保留安全性）
        theta_rb = self.target_angle(red, blue)  # 红方对蓝方的攻击角（越小越危险）
        blue_situation = np.dot(self.W_e, self.evaluate_situation(blue, red))  # 蓝方态势值
        if theta_rb <= np.pi / 6 and d_rb <= 4000 and blue_situation < 0.4:
            # 被锁定且态势劣势：随机规避
            evade_strategies = [
                [0, 0, np.pi / 12],  # 右转向
                [0, 0, -np.pi / 12],  # 左转向
                [0, 1, np.pi / 18],  # 爬升+小转向
                [0, -1, np.pi / 18]  # 俯冲+小转向
            ]
            return random.choice(evade_strategies)

        # 3. 攻击场景（强化接近与瞄准红方）
        theta_br = self.target_angle(blue, red)  # 蓝方对红方的攻击角
        # 3.1 已锁定红方（进入攻击范围）：保持瞄准并加速接近
        if theta_br <= CAPTURE_ANGLE and d_rb <= CAPTURE_DIST:
            return [1, 0.5, 0]  # 小幅加速+微调高度，缩短距离并保持锁定
        # 3.2 接近攻击范围（1.5倍攻击距离内）：修正方向+加速
        elif d_rb <= CAPTURE_DIST * 1.5:
            # 航向偏离>5度时优先修正方向
            if abs(angle_diff) > np.pi / 36:  # 5度
                turn_dir = 1 if angle_diff > 0 else -1  # 向红方方向转向
                return [1, 0, turn_dir * np.pi / 18]  # 加速+10度转向修正
            else:  # 航向对准，全力加速接近
                return [2, 0, 0]

        # 4. 远距离场景（超出1.5倍攻击距离）：主动向红方飞行
        else:
            # 4.1 航向偏离>10度时，大幅转向对准红方
            if abs(angle_diff) > np.pi / 18:  # 10度
                turn_dir = 1 if angle_diff > 0 else -1
                return [1, 0, turn_dir * np.pi / 12]  # 小幅加速+15度转向（快速对准）
            # 4.2 航向对准后，加速接近
            else:
                return [2, 0, 0]  # 较大加速度接近

    def render(self, episode):
        """绘制3D轨迹（中期报告可视化要求）"""
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(self.agent.trc_x, self.agent.trc_y, self.agent.trc_z, c='red', label='Red (Agent)')
        ax.plot(self.enemy.trc_x, self.enemy.trc_y, self.enemy.trc_z, c='blue', label='Blue (Enemy)')
        ax.scatter(self.agent.trc_x[0], self.agent.trc_y[0], self.agent.trc_z[0], c='darkred', s=50, label='Red Start')
        ax.scatter(self.enemy.trc_x[0], self.enemy.trc_y[0], self.enemy.trc_z[0], c='darkblue', s=50, label='Blue Start')

        if self.missile_trajectory is not None:
            m_trc_x, m_trc_y, m_trc_z = self.missile_trajectory
            ax.plot(m_trc_x, m_trc_y, m_trc_z, c='green', linestyle='--', linewidth=2, label='Missile')
            ax.scatter(m_trc_x[0], m_trc_y[0], m_trc_z[0], c='orange', s=60, marker='^', label='Missile Launch')
            ax.scatter(m_trc_x[-1], m_trc_y[-1], m_trc_z[-1], c='red', s=80, marker='x', label='Missile End')
        elif self.missile is not None:
            # 导弹仍在飞行中，直接绘制实时轨迹
            ax.plot(self.missile.trc_x, self.missile.trc_y, self.missile.trc_z, c='green', linestyle='--', linewidth=2,
                    label='Missile')
            ax.scatter(self.missile.trc_x[0], self.missile.trc_y[0], self.missile.trc_z[0], c='orange', s=60,
                       marker='^', label='Missile Launch')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'Air Combat Trajectory (Episode {episode})')
        ax.legend()
        # 保存图片
        os.makedirs('trajectory', exist_ok=True)
        random_shu = random.randint(1,100)
        plt.savefig(f'trajectory/episode_{episode}__{random_shu}.png')
        plt.close()

    def get_prediction_error(self):
        """获取预测位置误差"""
        return self.prediction_error