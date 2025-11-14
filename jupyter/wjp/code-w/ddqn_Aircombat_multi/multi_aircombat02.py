import os
import random
import torch
import numpy as np
from PIL import Image
import time
import pickle
import matplotlib.pyplot as plt
from matplotlib import style
from scipy.integrate import solve_ivp
from mpl_toolkits.mplot3d import Axes3D
import math
import copy
import matplotlib
import pandas as pd
import csv
from datetime import datetime

style.use("ggplot")
matplotlib.use('TkAgg')

# 尝试导入态势评估器（用于WAMSA方法）
try:
    from air_combat_assessor import AirCombatAssessor

    ASSESSOR_AVAILABLE = True
except ImportError:
    print("Warning: air_combat_assessor not found. WAMSA method will use backup calculation.")
    ASSESSOR_AVAILABLE = False

# 飞行控制参数
CONTROL1_MAX = 3  # 最大速度变化量
CONTROL1_MIN = -3  # 最小速度变化量
OVERLOAD_MAX = 9  # 最大负载向上飞
OVERLOAD_MIN = -3  # 最小负载向下飞
VELOCITY_MIN = 80  # 最低速度 (m/s)
VELOCITY_MAX = 600  # 最大速度

# 环境参数
dt = 0.05
g = 9.81  # 重力加速度


class AirCombat:
    def __init__(self,
                 is_agent=True,
                 capture_angle=0.3665,
                 max_steps=3500,
                 team="Red",
                 agent_id=None):
        # 位置初始化
        if is_agent:
            self.x = np.random.randint(-1500, 1500)
            self.y = np.random.randint(-1500, 1500)
            self.z = np.random.randint(6000, 8000)
            self.fai_v = np.random.uniform(-np.pi, np.pi)
            self.velocity = np.random.uniform(200, 300)
            self.gamma = np.random.uniform(-np.pi / 4, np.pi / 4)
            self.team = "Red"  # 默认友方为红队
        else:  # enemy
            self.x = np.random.randint(-1500, 1500)
            self.y = np.random.randint(-1500, 1500)
            self.z = np.random.randint(6000, 8000)
            self.fai_v = np.random.uniform(-np.pi, np.pi)
            self.velocity = np.random.uniform(200, 300)
            self.gamma = np.random.uniform(-np.pi / 4, np.pi / 4)
            self.team = "Blue"  # 默认敌方为蓝队

        # 控制变量初始化
        self.control1 = 0
        self.control2 = 0
        self.control3 = 0

        # 其他属性初始化
        self.CAPTURE_ANGLE = capture_angle
        self.update_capture_dist()
        self.position = np.empty((0, 6))
        self.MAX_STEPS = max_steps
        self.fig = None
        self.ax = None
        self.previous_distance = None
        self.previous_angle_difference = None

        # 轨迹记录初始化
        self.trc_x = [self.x]
        self.trc_y = [self.y]
        self.trc_z = [self.z]

        # 动作和状态空间维度
        self.action_dim = 27
        self.state_dim = 8  # 修改为8维观测

        # 奖励和其他游戏状态
        self.reward = 0
        self.episode_step = 0
        self.done = False

        # 多机空战相关属性
        self.agent_id = agent_id if agent_id else ("agent" if is_agent else "enemy")
        self.alive = True

        # 性能参数
        self.min_velocity = VELOCITY_MIN
        self.max_velocity = VELOCITY_MAX
        self.min_overload = OVERLOAD_MIN
        self.max_overload = OVERLOAD_MAX
        self.max_roll_rate = np.pi / 2

        # 用于奖励计算
        self.recent_kills = 0

    # 随机种子数，方便重复实验
    def seed(self, seed=None):
        np.random.seed(seed)

    def distance(self, opponent):
        return np.sqrt(np.square(self.x - opponent.x) + np.square(self.y - opponent.y) + np.square(self.z - opponent.z))

    # 是否好的开局
    @staticmethod
    def is_good_start(agent, enemy):
        distance = agent.distance(enemy)
        # 这里调整距离范围到3000到5000米
        return 3000 < distance < 5000 and not agent.check_both_can_fire(enemy)

    def update_capture_dist(self):
        self.CAPTURE_DIST = 2000 + self.velocity ** 2 / (10 * g)

    # 是否都能开火
    def check_both_can_fire(self, opponent):  # 验证双方是否都能开火
        agent_can_fire = AirCombat.is_able_to_fire(self, opponent)
        opponent_can_fire = AirCombat.is_able_to_fire(opponent, self)
        return agent_can_fire or opponent_can_fire

    def is_able_to_fire(self, opponent):
        return AirCombat.is_within_capture_dist(self, opponent) and AirCombat.is_within_capture_angle(self, opponent)

    def is_within_capture_dist(self, opponent):  # 判断是否达到攻击距离
        capture_dist = self.CAPTURE_DIST + pow(self.velocity, 2) / (10 * g)
        if capture_dist < 2000:
            capture_dist = 2000
        return self.distance(opponent) < capture_dist

    def is_within_capture_angle(self, opponent):
        # 攻击角小于在攻击范围内时开火
        target_angle = self.target_angle(opponent)
        return np.abs(target_angle) < self.CAPTURE_ANGLE

    def target_angle(self, opponent):
        numerator = ((opponent.x - self.x) * math.cos(self.gamma) * math.sin(self.fai_v) +
                     (opponent.y - self.y) * math.cos(self.gamma) * math.cos(self.fai_v) +
                     (opponent.z - self.z) * math.sin(self.gamma))
        denominator = self.distance(opponent)
        # 防止除以零
        if denominator == 0:
            return np.pi
        ratio = numerator / denominator
        # 限制ratio在[-1, 1]之间
        ratio = np.clip(ratio, -1.0, 1.0)
        target_angle = math.acos(ratio)
        return target_angle  # 返回绝对值

    def is_within_safe_altitude(self):
        # 判断高度是否在100m以上，只有在合理的飞行高度上，才能进行空战
        return self.z > 100

    # 动作库 - 保持原有的27维离散动作
    def action(self, choice):
        if isinstance(choice, np.ndarray):
            nx, nz, guanzhuan = choice  # 解构操作
            self.move(nx, nz, guanzhuan)
        else:
            actions = {
                0: (2, 8, -3 * np.pi / 4),  # 加速左俯冲
                1: (2, -8, 0),  # 加速俯冲
                2: (2, 8, 3 * np.pi / 4),  # 加速右俯冲
                3: (2, 2, -np.pi / 3),  # 加速前飞左转
                4: (2, 1, 0),  # 加速前飞
                5: (2, 2, np.pi / 3),  # 加速前飞右转
                6: (2, 5, -np.pi / 4),  # 加速左爬升
                7: (2, 5, 0),  # 加速爬升
                8: (2, 5, np.pi / 4),  # 加速右爬升
                9: (0, 8, -3 * np.pi / 4),  # 匀速左俯冲
                10: (0, -8, 0),  # 匀速俯冲
                11: (0, 8, 3 * np.pi / 4),  # 匀速右俯冲
                12: (0, 2, -np.pi / 3),  # 匀速前飞左转
                13: (0, 1, 0),  # 匀速前飞
                14: (0, 2, np.pi / 3),  # 匀速前飞右转
                15: (0, 5, -np.pi / 4),  # 匀速左爬升
                16: (0, 5, 0),  # 匀速爬升
                17: (0, 5, np.pi / 4),  # 匀速右爬升
                18: (-2, 8, -3 * np.pi / 4),  # 减速左俯冲
                19: (-2, -8, 0),  # 减速俯冲
                20: (-2, 8, 3 * np.pi / 4),  # 减速右俯冲
                21: (-2, 2, -np.pi / 3),  # 减速前飞左转
                22: (-2, 1, 0),  # 减速前飞
                23: (-2, 2, np.pi / 3),  # 减速前飞右转
                24: (-2, 5, -np.pi / 4),  # 减速左爬升
                25: (-2, 5, 0),  # 减速爬升
                26: (-2, 5, np.pi / 4)  # 减速右爬升
            }
            if choice in actions:
                self.move(*actions[choice])
            else:
                raise ValueError(f"Invalid action choice: {choice}")

    def move(self, control1, control2, control3):
        # 直接设置控制输入
        self.control1 = control1
        self.control2 = control2
        self.control3 = control3

        # 应用控制输入的约束
        self.control1 = np.clip(self.control1, CONTROL1_MIN, CONTROL1_MAX)
        self.control2 = np.clip(self.control2, OVERLOAD_MIN, OVERLOAD_MAX)

        tspan = (0, dt)  # 时间步长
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
        self.velocity = np.clip(self.velocity, VELOCITY_MIN, VELOCITY_MAX)

        # 计算位置变化
        dx = self.velocity * np.cos(self.gamma) * np.sin(self.fai_v) * dt
        dy = self.velocity * np.cos(self.gamma) * np.cos(self.fai_v) * dt
        dz = self.velocity * np.sin(self.gamma) * dt

        # 更新位置
        self.x += dx
        self.y += dy
        self.z += dz

        # 更新攻击距离
        self.update_capture_dist()

    @staticmethod
    def dmove2(x_input, t, control):
        g = 9.81  # 重力加速度
        velocity, gamma, fai = x_input
        nx, nz, gunzhuan = control

        velocity_ = g * (nx - np.sin(gamma))
        gamma_ = (g / velocity) * (nz * np.cos(gunzhuan) - np.cos(gamma))
        fai_ = g * nz * np.sin(gunzhuan) / (velocity * np.cos(gamma))

        return [velocity_, gamma_, fai_]

    def calculate_relative_direction(self, our_position, enemy_position, our_pitch_angle, our_yaw_angle):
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
        # 为了保证航向角的范围在（-pi, pi）之间
        relative_yaw = np.arctan2(np.sin(relative_yaw), np.cos(relative_yaw))

        return relative_pitch, relative_yaw

    # 计算飞机的威胁值
    def calculate_threat_value(self, base_threat=0.5):
        """计算飞机的威胁值"""
        velocity_factor = (self.min_velocity + self.max_velocity) / (2 * 300)
        overload_factor = (self.min_overload + self.max_overload) / (2 * 8)
        roll_rate_factor = self.max_roll_rate / (np.pi / 2)
        capture_dist_factor = self.CAPTURE_DIST / 2000
        threat_value = base_threat * (0.3 * velocity_factor + 0.3 * overload_factor +
                                      0.2 * roll_rate_factor + 0.2 * capture_dist_factor)
        return max(0, min(threat_value, 1))

    def is_alive(self):
        """检查飞机是否存活"""
        return self.alive


# =========================== 多机态势评估器 ===========================#
class MultiAgentSituationEvaluator:
    """
    多机态势评估器 - 集成三种方法
    """

    def __init__(self, evaluation_method='weighted_average'):
        self.evaluation_method = evaluation_method
        # 初始化态势评估器（用于WAMSA方法）
        if ASSESSOR_AVAILABLE:
            self.assessor = AirCombatAssessor('', '', '')
        else:
            self.assessor = None

        self.evaluation_history = []

    def evaluate(self, red_agents, blue_agents):
        """主评估接口"""
        if self.evaluation_method == 'weighted_average':
            return self._weighted_average_evaluation(red_agents, blue_agents)
        elif self.evaluation_method == 'topsis':
            return self._topsis_evaluation(red_agents, blue_agents)
        elif self.evaluation_method == 'max_membership':
            return self._max_membership_evaluation(red_agents, blue_agents)
        else:
            raise ValueError(f"Unknown evaluation method: {self.evaluation_method}")

    def _weighted_average_evaluation(self, agent_team, enemy_team):
        """WAMSA方法实现"""
        m = len(agent_team)
        n = len(enemy_team)

        if m == 0 or n == 0:
            return 0.5

        # 构建态势矩阵
        M_agent = np.zeros((m, n))

        for i, agent in enumerate(agent_team):
            for j, enemy in enumerate(enemy_team):
                if (not agent.alive) or (not enemy.alive):
                    overall_agent = 0.5
                else:
                    # 计算态势参数
                    speed_diff = agent.velocity - enemy.velocity
                    height_diff = agent.z - enemy.z
                    angle_diff = np.degrees(agent.target_angle(enemy)) - np.degrees(enemy.target_angle(agent))

                    # 使用UDSA计算态势值
                    if self.assessor:
                        overall_agent = self.assessor.assess_situation_unified_improved2(
                            speed_diff, angle_diff, height_diff)
                    else:
                        # 备用计算方法
                        overall_agent = self._backup_situation_calculation(speed_diff, angle_diff, height_diff)

                M_agent[i, j] = overall_agent

        # 权重计算
        w_agent = np.array([agent.calculate_threat_value() if agent.alive else 0 for agent in agent_team])
        w_enemy = np.array([enemy.calculate_threat_value() if enemy.alive else 0 for enemy in enemy_team])

        denom = np.sum(w_agent) * np.sum(w_enemy)
        if denom == 0:
            return 0.5

        V_agent = np.sum(np.outer(w_agent, w_enemy) * M_agent) / denom
        return V_agent

    def _backup_situation_calculation(self, speed_diff, angle_diff, height_diff):
        """备用态势计算方法"""
        # 简化的态势评估
        speed_factor = np.tanh(speed_diff / 100.0) * 0.5 + 0.5
        angle_factor = np.exp(-abs(angle_diff) / 30.0)
        height_factor = np.tanh(height_diff / 1000.0) * 0.5 + 0.5

        return (speed_factor * 0.4 + angle_factor * 0.4 + height_factor * 0.2)

    def _topsis_evaluation(self, agent_team, enemy_team):
        """TOPSIS方法实现"""
        num_agents = len(agent_team)
        num_enemies = len(enemy_team)

        if num_enemies == 0:
            return 1.0
        if num_agents == 0:
            return 0.0

        situation_matrix = np.zeros((num_agents, num_enemies))

        for i, agent in enumerate(agent_team):
            if not agent.alive:
                continue

            for j, enemy in enumerate(enemy_team):
                if not enemy.alive:
                    continue

                # 计算TOPSIS指标
                Ta = self._calculate_angle_threat_topsis(agent, enemy)
                Tr = self._calculate_distance_threat_topsis(agent, enemy)
                Tv = self._calculate_velocity_threat_topsis(agent, enemy)
                Tc = enemy.calculate_threat_value()

                # TOPSIS计算
                decision_vector = np.array([Ta, Tr, Tv, Tc])

                # 向量规范化
                norm = np.linalg.norm(decision_vector)
                if norm > 0:
                    normalized_vector = decision_vector / norm
                else:
                    normalized_vector = np.zeros(4)

                # 权重
                weights = np.array([0.45, 0.27, 0.20, 0.08])
                weighted_normalized_vector = normalized_vector * weights

                # 理想解和负理想解
                ideal_solution = np.min(weighted_normalized_vector)
                negative_ideal_solution = np.max(weighted_normalized_vector)

                # 计算距离
                distance_to_ideal = np.sqrt(np.sum((weighted_normalized_vector - ideal_solution) ** 2))
                distance_to_negative_ideal = np.sqrt(
                    np.sum((weighted_normalized_vector - negative_ideal_solution) ** 2))

                # 相对接近度
                relative_closeness = distance_to_negative_ideal / (
                            distance_to_ideal + distance_to_negative_ideal + 1e-6)
                situation_matrix[i, j] = relative_closeness

        # 最优匹配
        optimal_situation_values = []
        for j in range(num_enemies):
            if enemy_team[j].alive:
                agent_values = [situation_matrix[i, j] for i in range(num_agents) if agent_team[i].alive]
                if agent_values:
                    optimal_situation_values.append(max(agent_values))

        if not optimal_situation_values:
            return 0.5
        return np.mean(optimal_situation_values)

    def _calculate_angle_threat_topsis(self, agent, enemy):
        """计算角度优势 (TOPSIS)"""
        vec_agent_to_enemy = np.array([enemy.x - agent.x, enemy.y - agent.y, enemy.z - agent.z])
        vec_agent_velocity = np.array([agent.velocity * np.cos(agent.gamma) * np.sin(agent.fai_v),
                                       agent.velocity * np.cos(agent.gamma) * np.cos(agent.fai_v),
                                       agent.velocity * np.sin(agent.gamma)])
        norm_agent_to_enemy = np.linalg.norm(vec_agent_to_enemy)
        norm_agent_velocity = np.linalg.norm(vec_agent_velocity)

        if norm_agent_to_enemy == 0 or norm_agent_velocity == 0:
            qR_rad = 0
        else:
            cos_qR = np.dot(vec_agent_to_enemy, vec_agent_velocity) / (norm_agent_to_enemy * norm_agent_velocity)
            qR_rad = np.arccos(np.clip(cos_qR, -1.0, 1.0))

        qR_deg = np.degrees(qR_rad)

        vec_enemy_velocity = np.array([enemy.velocity * np.cos(enemy.gamma) * np.sin(enemy.fai_v),
                                       enemy.velocity * np.cos(enemy.gamma) * np.cos(enemy.fai_v),
                                       enemy.velocity * np.sin(enemy.gamma)])
        norm_enemy_velocity = np.linalg.norm(vec_enemy_velocity)

        if norm_agent_to_enemy == 0 or norm_enemy_velocity == 0:
            qB_rad = 0
        else:
            cos_qB = np.dot(vec_agent_to_enemy, vec_enemy_velocity) / (norm_agent_to_enemy * norm_enemy_velocity)
            qB_rad = np.arccos(np.clip(cos_qB, -1.0, 1.0))

        qB_deg = np.degrees(qB_rad)

        Ta = (abs(qR_deg) + abs(qB_deg)) / 360.0
        return np.clip(Ta, 0, 1)

    def _calculate_distance_threat_topsis(self, agent, enemy):
        """计算距离优势 (TOPSIS)"""
        r = agent.distance(enemy)
        rR = 12000  # 红机雷达
        rB = enemy.CAPTURE_DIST  # 蓝机攻击距离

        if r <= rB:
            Tr = 1.0
        elif rB < r <= rR:
            Tr = 0.5 - 0.2 * ((r - rB) / (rR - rB))
        else:
            Tr = 0.1
        return np.clip(Tr, 0, 1)

    def _calculate_velocity_threat_topsis(self, agent, enemy):
        """计算速度优势 (TOPSIS)"""
        VR = agent.velocity
        VB = enemy.velocity

        if VB <= 0.6 * VR:
            Tv = 0.1
        elif 0.6 * VR < VB <= 1.5 * VR:
            Tv = -0.5 + VB / VR
        else:
            Tv = 1.0
        return np.clip(Tv, 0, 1)

    def _max_membership_evaluation(self, agent_team, enemy_team):
        """最大隶属度方法实现"""
        num_agents = len(agent_team)
        num_enemies = len(enemy_team)

        if num_enemies == 0:
            return 1.0
        if num_agents == 0:
            return 0.0

        situation_matrix = np.zeros((num_agents, num_enemies))

        for i, agent in enumerate(agent_team):
            if not agent.alive:
                continue

            for j, enemy in enumerate(enemy_team):
                if not enemy.alive:
                    continue

                # 计算优势因素
                C = enemy.calculate_threat_value()  # 空战能力指数
                Ta = self._calculate_angle_threat_max_membership(agent, enemy)
                Tr = self._calculate_distance_threat_max_membership(agent, enemy)
                Tv = self._calculate_velocity_threat_max_membership(agent, enemy)
                Th = self._calculate_height_threat_max_membership(agent, enemy)

                # 因素向量
                threat_factor_vector = np.array([C, Ta, Tr, Tv, Th])

                # 向量规范化
                norm = np.linalg.norm(threat_factor_vector)
                if norm > 0:
                    normalized_vector = threat_factor_vector / norm
                else:
                    normalized_vector = np.zeros(5)

                # 权重
                weights = np.array([0.5, 0.125, 0.125, 0.125, 0.125])
                weighted_normalized_vector = normalized_vector * weights

                # 计算隶属度
                membership_degree = np.sum(weighted_normalized_vector)
                situation_matrix[i, j] = 1.0 - membership_degree

        # 最优匹配
        optimal_situation_values = []
        for j in range(num_enemies):
            if enemy_team[j].alive:
                agent_values = [situation_matrix[i, j] for i in range(num_agents) if agent_team[i].alive]
                if agent_values:
                    optimal_situation_values.append(max(agent_values))

        if not optimal_situation_values:
            return 0.5
        return np.mean(optimal_situation_values)

    def _calculate_angle_threat_max_membership(self, agent, enemy):
        """计算角度优势指数 (最大隶属度方法)"""
        beta_deg = np.degrees(agent.target_angle(enemy))
        gamma_deg = np.degrees(enemy.target_angle(agent))
        Ta = (abs(beta_deg) + abs(gamma_deg)) / 360.0
        return np.clip(Ta, 0, 1)

    def _calculate_distance_threat_max_membership(self, agent, enemy):
        """计算距离优势指数 (最大隶属度方法)"""
        Dji = agent.distance(enemy)
        Inj = enemy.CAPTURE_DIST  # 敌机导弹射程
        Lij = 2500  # 导弹射程阈值
        Tij = 10000  # 雷达探测距离阈值

        if Dji <= Lij:
            Tr = 0.5
        elif Lij < Dji <= Tij:
            Tr = 0.5 + 0.2 * (1 - (Dji - Lij) / (Tij - Lij))
        else:  # Dji > Tij
            Tr = 0.5 + 0.1 * (1 - (Dji - Tij) / Tij)
        return np.clip(Tr, 0, 1)

    def _calculate_velocity_threat_max_membership(self, agent, enemy):
        """计算速度优势指数 (最大隶属度方法)"""
        Vj = enemy.velocity
        Vi = agent.velocity

        if Vj <= 0.6 * Vi:
            Tv = 0.1
        elif 0.6 * Vi < Vj <= 1.5 * Vi:
            Tv = -0.5 + (Vj / Vi)
        else:  # Vj > 1.5 * Vi:
            Tv = 1.0
        return np.clip(Tv, 0, 1)

    def _calculate_height_threat_max_membership(self, agent, enemy):
        """计算高度优势指数 (最大隶属度方法)"""
        hji = agent.z - enemy.z
        Th_upper = 5000  # 高度差
        Th_lower = -5000

        if hji <= Th_lower:
            Th = 1.0
        elif Th_lower < hji <= Th_upper:
            Th = 0.5 - 0.1 * (hji - Th_lower) / (Th_upper - Th_lower)
        else:  # hji > Th_upper:
            Th = 0.1
        return np.clip(Th, 0, 1)


# =========================== 增强奖励函数 ===========================#
class EnhancedMultiAgentRewardFunction:
    def __init__(self, situation_evaluation_method='weighted_average'):
        self.evaluation_method = situation_evaluation_method
        self.evaluator = MultiAgentSituationEvaluator(situation_evaluation_method)

        # 奖励权重配置
        self.weights = {
            'situation': 0.4,  # 态势评估
            'combat': 0.3,  # 战斗结果
            'cooperation': 0.15,  # 协作配
            'safety': 0.1,  # 安全约束
            'tactical': 0.05  # 战术导向
        }

        self.prev_situation_value = None

    def calculate_reward(self, red_agents, blue_agents, original_reward):
        """
        计算增强奖励（原有奖励 + 态势评估增强）
        """
        # 态势评估奖励
        situation_reward = self.situation_reward(red_agents, blue_agents)

        # 战斗协作奖励
        cooperation_reward = self.cooperation_reward(red_agents, blue_agents)

        # 安全约束奖励
        safety_reward = self.safety_constraint_reward(red_agents)

        # 战术目标奖励
        tactical_reward = self.tactical_objective_reward(red_agents, blue_agents)

        # 综合奖励
        enhanced_components = {
            'situation': situation_reward,
            'cooperation': cooperation_reward,
            'safety': safety_reward,
            'tactical': tactical_reward
        }

        # 增强奖励部分
        enhanced_reward = sum(self.weights[key] * reward for key, reward in enhanced_components.items()
                              if key != 'combat')

        # 原有战斗奖励 * 权重 + 增强奖励
        total_reward = self.weights['combat'] * original_reward + enhanced_reward

        reward_details = {
            'original': original_reward,
            'enhanced_total': total_reward,
            **enhanced_components
        }

        return total_reward, reward_details

    def situation_reward(self, red_agents, blue_agents):
        """态势评估奖励"""
        situation_value = self.evaluator.evaluate(red_agents, blue_agents)

        # 态势改善奖励
        if self.prev_situation_value is not None:
            situation_improvement = situation_value - self.prev_situation_value
            improvement_reward = situation_improvement * 10.0
        else:
            improvement_reward = 0.0

        self.prev_situation_value = situation_value

        # 态势优势奖励
        advantage_reward = (situation_value - 0.5) * 5.0

        return improvement_reward + advantage_reward

    def cooperation_reward(self, red_agents, blue_agents):
        """协作配合奖励"""
        reward = 0.0
        alive_reds = [agent for agent in red_agents if agent.alive]

        if len(alive_reds) < 2:
            return reward

        # 编队保持奖励
        distance = alive_reds[0].distance(alive_reds[1])
        if 1000 <= distance <= 3000:
            reward += 2.0
        elif distance > 5000:
            reward -= 1.0

        # 目标分配多样性奖励
        alive_blues = [agent for agent in blue_agents if agent.alive]
        if len(alive_blues) >= 2:
            # 检查是否攻击不同目标
            agent1_closest = min(alive_blues, key=lambda e: alive_reds[0].distance(e))
            agent2_closest = min(alive_blues, key=lambda e: alive_reds[1].distance(e))

            if agent1_closest != agent2_closest:
                reward += 3.0  # 分散攻击奖励

        return reward

    def safety_constraint_reward(self, agents):
        """安全约束奖励"""
        reward = 0.0

        for agent in agents:
            if not agent.alive:
                continue

            # 高度安全
            if agent.z < 500:
                reward -= 10.0
            elif agent.z < 1000:
                reward -= 2.0
            else:
                reward += 0.5

            # 速度合理性
            if agent.velocity < VELOCITY_MIN * 1.1:
                reward -= 5.0
            elif agent.velocity > VELOCITY_MAX * 0.9:
                reward -= 2.0
            else:
                reward += 0.2

        return reward

    def tactical_objective_reward(self, red_agents, blue_agents):
        """战术目标奖励"""
        reward = 0.0

        for agent in red_agents:
            if not agent.alive:
                continue

            for enemy in blue_agents:
                if not enemy.alive:
                    continue

                # 攻击位置奖励
                if agent.is_able_to_fire(enemy):
                    reward += 5.0
                elif agent.is_within_capture_dist(enemy):
                    reward += 1.0

                # 角度优势
                if agent.target_angle(enemy) < enemy.target_angle(agent):
                    reward += 0.5

        return reward


# =========================== 多机空战环境主类 ===========================#
class MultiAgentAirCombatEnv2v2:
    """
    2v2多机空战环境 - 使用表格初始化参数
    红方：2架智能机（PER-DDQN训练）
    蓝方：2架专家飞机（专家算法）
    """

    def __init__(self,
                 situation_evaluation_method='weighted_average',
                 max_steps=3500,
                 capture_angle=0.3665):

        # 环境参数
        self.situation_evaluation_method = situation_evaluation_method
        self.max_steps = max_steps
        self.capture_angle = capture_angle

        # 初始化增强奖励函数
        self.reward_function = EnhancedMultiAgentRewardFunction(situation_evaluation_method)

        # 智能体
        self.red_agents = []  # 红方2架智能机
        self.blue_agents = []  # 蓝方2架专家飞机

        # 环境状态
        self.episode_step = 0
        self.done = False
        self.position = []

        # 轨迹记录
        self.fig = None
        self.ax = None

        # 动作和观测空间
        self.action_dim = 27  # 离散动作空间
        self.state_dim = 8  # 每个智能体8维观测

        # 用于原始奖励计算的历史信息
        self.previous_distances = [None, None]  # 两个智能体的历史距离
        self.previous_angle_differences = [None, None]  # 两个智能体的历史角度差

        print("✅ MultiAgentAirCombatEnv2v2 初始化完成 (使用表格初始化参数)")

    def reset(self):
        """重置环境 - 使用表格初始化参数"""
        # 重置环境状态
        self.episode_step = 0
        self.done = False
        self.position = []

        # 重置奖励函数
        self.reward_function.prev_situation_value = None
        self.previous_distances = [None, None]
        self.previous_angle_differences = [None, None]

        # 初始化红方智能体
        self.red_agents = []
        for i in range(2):
            agent = AirCombat(
                is_agent=True,
                capture_angle=self.capture_angle,
                max_steps=self.max_steps,
                team="Red",
                agent_id=f"red_agent_{i}"
            )
            # 按照表格参数设置红方初始位置
            agent.x = np.random.randint(-1000, 1500)        # X坐标: -1000 到 1500
            agent.y = np.random.randint(3500, 4500)         # Y坐标: 3500 到 4500 (北侧)
            agent.z = np.random.randint(7000, 10000)        # Z坐标: 7000 到 10000
            agent.fai_v = np.random.uniform(0, 2*np.pi)     # 航向角: 0 到 2π
            agent.velocity = np.random.uniform(200, 350)    # 速度: 200 到 350 m/s
            agent.gamma = np.random.uniform(-np.pi/4, np.pi/4)  # 俯仰角: -π/4 到 π/4
            agent.update_capture_dist()
            self.red_agents.append(agent)

        # 初始化蓝方智能体（按照表格参数 - 南侧）
        self.blue_agents = []
        for i in range(2):
            agent = AirCombat(
                is_agent=False,
                capture_angle=self.capture_angle,
                max_steps=self.max_steps,
                team="Blue",
                agent_id=f"blue_agent_{i}"
            )
            # 按照表格参数设置蓝方初始位置
            agent.x = np.random.randint(-1000, 1500)        # X坐标: -1000 到 1500
            agent.y = np.random.randint(0, 1000)            # Y坐标: 0 到 1000 (南侧)
            agent.z = np.random.randint(7000, 10000)        # Z坐标: 7000 到 10000
            agent.fai_v = np.random.uniform(0, 2*np.pi)     # 航向角: 0 到 2π
            agent.velocity = np.random.uniform(200, 350)    # 速度: 200 到 350 m/s
            agent.gamma = np.random.uniform(-np.pi/4, np.pi/4)  # 俯仰角: -π/4 到 π/4
            agent.update_capture_dist()
            self.blue_agents.append(agent)

        # 确保良好的起始条件
        good_start = True
        for red in self.red_agents:
            for blue in self.blue_agents:
                distance = red.distance(blue)
                if distance < 2000 or red.check_both_can_fire(blue):  # 距离太近或能开火
                    good_start = False
                    break
            if not good_start:
                break

        # 如果起始条件不好，微调位置
        if not good_start:
            print("Warning: 调整初始位置以满足安全距离")
            for red in self.red_agents:
                red.y += 500  # 红方向北移动
            for blue in self.blue_agents:
                blue.y -= 500  # 蓝方向南移动

        # 重置轨迹数据
        for agent in self.red_agents + self.blue_agents:
            agent.trc_x = [agent.x]
            agent.trc_y = [agent.y]
            agent.trc_z = [agent.z]

        # 记录初始位置
        initial_position = []
        for agent in self.red_agents + self.blue_agents:
            initial_position.extend([agent.x, agent.y, agent.z])
        self.position.append(initial_position)

        # 初始化历史信息
        for i, red_agent in enumerate(self.red_agents):
            self.previous_distances[i] = red_agent.distance(self.blue_agents[0])
            initial_angle_diff = red_agent.target_angle(self.blue_agents[0]) - self.blue_agents[0].target_angle(
                red_agent)
            self.previous_angle_differences[i] = np.arctan2(np.sin(initial_angle_diff), np.cos(initial_angle_diff))

        # 打印初始位置信息（便于验证）
        print(f"🔴 红方初始位置: Red1({self.red_agents[0].x:.0f},{self.red_agents[0].y:.0f},{self.red_agents[0].z:.0f}) "
              f"Red2({self.red_agents[1].x:.0f},{self.red_agents[1].y:.0f},{self.red_agents[1].z:.0f})")
        print(f"🔵 蓝方初始位置: Blue1({self.blue_agents[0].x:.0f},{self.blue_agents[0].y:.0f},{self.blue_agents[0].z:.0f}) "
              f"Blue2({self.blue_agents[1].x:.0f},{self.blue_agents[1].y:.0f},{self.blue_agents[1].z:.0f})")

        # 返回观测值
        return self.get_observations()

    def get_observations(self):
        """
        获取红方2个智能体的8维观测
        每个智能体观测：[高度, 速度, 攻击角, 队友距离, 敌1距离, 敌1攻击角, 敌2距离, 敌2攻击角]
        """
        observations = []

        for i, agent in enumerate(self.red_agents):
            if not agent.alive:
                # 死亡智能体返回零观测
                observations.append(np.zeros(8))
                continue

            teammate = self.red_agents[1 - i]  # 队友

            observation = []

            # 1. 自身状态 (3维)
            normalized_altitude = agent.z / 10000.0
            normalized_velocity = agent.velocity / 600.0
            # 攻击角度 - 与最近敌人的攻击角度
            closest_enemy = min([e for e in self.blue_agents if e.alive],
                                key=lambda e: agent.distance(e), default=self.blue_agents[0])
            attack_angle = agent.target_angle(closest_enemy) / np.pi

            observation.extend([
                normalized_altitude,
                normalized_velocity,
                attack_angle
            ])

            # 2. 队友相对信息 (1维)
            if teammate.alive:
                teammate_distance = agent.distance(teammate) / 10000.0
            else:
                teammate_distance = 1.0  # 最大距离表示队友死亡
            observation.append(teammate_distance)

            # 3. 敌方1相对信息 (2维)
            if self.blue_agents[0].alive:
                enemy1_distance = agent.distance(self.blue_agents[0]) / 10000.0
                enemy1_attack_angle = agent.target_angle(self.blue_agents[0]) / np.pi
            else:
                enemy1_distance = 1.0
                enemy1_attack_angle = 1.0
            observation.extend([enemy1_distance, enemy1_attack_angle])

            # 4. 敌方2相对信息 (2维)
            if self.blue_agents[1].alive:
                enemy2_distance = agent.distance(self.blue_agents[1]) / 10000.0
                enemy2_attack_angle = agent.target_angle(self.blue_agents[1]) / np.pi
            else:
                enemy2_distance = 1.0
                enemy2_attack_angle = 1.0
            observation.extend([enemy2_distance, enemy2_attack_angle])

            # 确保观测维度正确
            assert len(observation) == 8, f"Agent {i} observation dimension mismatch: {len(observation)} != 8"

            observations.append(np.array(observation, dtype=np.float32))

        return observations

    def step(self, actions):
        """
        环境步进
        actions: [action0, action1] - 两个红方智能体的动作（0-26）
        """
        self.episode_step += 1
        time_expired = self.episode_step >= self.max_steps

        # 深复制飞机信息，用于敌方策略计算
        red_agents_copy = [copy.deepcopy(agent) for agent in self.red_agents]
        blue_agents_copy = [copy.deepcopy(agent) for agent in self.blue_agents]

        # 红方智能体执行动作
        for i, action in enumerate(actions):
            if i < len(self.red_agents) and self.red_agents[i].alive:
                self.red_agents[i].action(action)

        # 蓝方执行专家策略
        self.enemy_multi_agent_strategy(red_agents_copy, blue_agents_copy)

        # 更新轨迹
        self.update_trajectories()

        # 记录新的位置
        new_position = []
        for agent in self.red_agents + self.blue_agents:
            new_position.extend([agent.x, agent.y, agent.z])
        self.position.append(new_position)

        # 检查开火条件
        self.check_fire_conditions()

        # 检查安全约束
        self.check_safety_constraints()

        # 计算原始奖励
        original_rewards = self.compute_original_rewards()

        # 计算增强奖励
        enhanced_rewards = []
        reward_details_list = []

        for i, original_reward in enumerate(original_rewards):
            enhanced_reward, reward_details = self.reward_function.calculate_reward(
                self.red_agents, self.blue_agents, original_reward
            )
            enhanced_rewards.append(enhanced_reward)
            reward_details_list.append(reward_details)

        # 获取新观测
        observations = self.get_observations()

        # 判断是否结束
        done = self.is_episode_done(time_expired)

        # 构建info
        info = {
            'red_alive': sum(1 for agent in self.red_agents if agent.alive),
            'blue_alive': sum(1 for agent in self.blue_agents if agent.alive),
            'reward_details': reward_details_list,
            'situation_value': self.reward_function.evaluator.evaluate(self.red_agents, self.blue_agents),
            'episode_step': self.episode_step
        }

        if done:
            info['winner'] = self.get_winner()

        return observations, enhanced_rewards, done, info

    def compute_original_rewards(self):
        """计算原始奖励（基于距离、角度等）"""
        rewards = []

        for i, agent in enumerate(self.red_agents):
            reward = 0

            if not agent.alive:
                rewards.append(-100.0)  # 死亡大惩罚
                continue

            # 选择最近的敌人作为参考
            alive_enemies = [e for e in self.blue_agents if e.alive]
            if not alive_enemies:
                rewards.append(100.0)  # 敌方全灭大奖励
                continue

            closest_enemy = min(alive_enemies, key=lambda e: agent.distance(e))
            current_distance = agent.distance(closest_enemy)
            current_attack_angle = agent.target_angle(closest_enemy) - closest_enemy.target_angle(agent)
            current_attack_angle = np.arctan2(np.sin(current_attack_angle), np.cos(current_attack_angle))

            # 1. 距离准则
            if self.previous_distances[i] is not None:
                if current_distance < self.previous_distances[i]:
                    reward += 0.5
                elif current_distance > self.previous_distances[i]:
                    reward -= 0.25

            if current_distance < agent.CAPTURE_DIST:
                reward += 1

            # 2. 攻击角度准则
            if self.previous_angle_differences[i] is not None:
                if current_attack_angle < self.previous_angle_differences[i]:
                    reward += 0.5
                else:
                    reward -= 0.25

            if current_attack_angle < -np.pi / 2:
                reward += 1

            # 3. 生存准则
            reward -= 0.5

            # 4. 击中奖励
            for enemy in self.blue_agents:
                if agent.is_able_to_fire(enemy):
                    reward += 500
                    break

            # 5. 胜负判断
            winner = self.get_winner()
            if winner == 'Red':
                reward += 1500
            elif winner == 'Blue':
                reward -= 500

            # 更新历史信息
            self.previous_distances[i] = current_distance
            self.previous_angle_differences[i] = current_attack_angle

            # 奖励裁剪
            reward = np.clip(reward, -1000, 2000)
            rewards.append(reward)

        return rewards

    def enemy_multi_agent_strategy(self, agent_copy, enemies_copy):
        """蓝方多机空战专家算法"""
        # 将敌方飞机和智能体添加到各自的队伍中
        blue_team = enemies_copy
        red_team = agent_copy

        # 1. 计算每个飞机的优势值
        for aircraft in blue_team + red_team:
            aircraft.threat_value = aircraft.calculate_threat_value()

        # 2. 目标分配 - 为敌方飞机分配目标
        targets_assignments = self.assign_targets(blue_team, red_team)

        # 3. 为每个敌方飞机执行专家策略
        for i, enemy in enumerate(self.blue_agents):
            if not enemy.alive:
                continue

            enemy_copy = enemies_copy[i]
            target = targets_assignments.get(enemy_copy)

            if target:
                # 海拔优先 - 如果高度太低，最优先爬升
                if enemy.z <= 1000:
                    enemy.move(2, 9, 0)  # 最大拉升，防止坠机
                else:
                    # 攻击角度差判断 - 确定是优势还是劣势状态
                    attack_difference = enemy_copy.target_angle(target) - target.target_angle(enemy_copy)

                    # 基于攻击角度差选择策略
                    if attack_difference <= 0.175:  # 攻击角度差小于10度，优势
                        self.advantageous_strategy(enemy, target)
                    else:  # 劣势
                        self.disadvantageous_strategy(enemy, target)

    def assign_targets(self, attackers, targets):
        """为攻击方分配目标"""
        assignments = {}
        for attacker in attackers:
            if not attacker.alive:
                continue

            # 找出距离最近且存活的目标
            min_distance = float('inf')
            closest_target = None
            for target in targets:
                if not target.alive:
                    continue

                distance = attacker.distance(target)
                if distance < min_distance:
                    min_distance = distance
                    closest_target = target

            if closest_target:
                assignments[attacker] = closest_target

        return assignments

    def advantageous_strategy(self, agent, target):
        """优势策略"""
        # 计算相对方位
        pitch_gamma, heading_fai_v = agent.calculate_relative_direction(
            (agent.x, agent.y, agent.z),
            (target.x, target.y, target.z),
            agent.gamma,
            agent.fai_v
        )

        # 根据距离和方位选择动作
        if agent.distance(target) >= target.CAPTURE_DIST + pow(target.velocity, 2) / (10 * g):
            # 距离较远，加速接近
            if pitch_gamma < -np.pi / 10:
                if heading_fai_v < -np.pi / 10:
                    agent.move(2, 8, -3 * np.pi / 4)  # 加速左俯冲
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(2, -8, 0)  # 加速俯冲
                else:
                    agent.move(2, 8, 3 * np.pi / 4)  # 加速右俯冲
            elif -np.pi / 10 <= pitch_gamma <= np.pi / 10:
                if heading_fai_v < -np.pi / 10:
                    agent.move(2, 2, -np.pi / 3)  # 加速前飞左转
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(2, 1, 0)  # 加速前飞
                else:
                    agent.move(2, 2, np.pi / 3)  # 加速前飞右转
            else:
                if heading_fai_v < -np.pi / 10:
                    agent.move(2, 5, -np.pi / 4)  # 加速左爬升
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(2, 5, 0)  # 加速爬升
                else:
                    agent.move(2, 5, np.pi / 4)  # 加速右爬升
        else:
            # 距离较近，匀速接近/保持
            if pitch_gamma < -np.pi / 10:
                if heading_fai_v < -np.pi / 10:
                    agent.move(0, 8, -3 * np.pi / 4)  # 匀速左俯冲
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(0, -8, 0)  # 匀速俯冲
                else:
                    agent.move(0, 8, 3 * np.pi / 4)  # 匀速右俯冲
            elif -np.pi / 10 <= pitch_gamma <= np.pi / 10:
                if heading_fai_v < -np.pi / 8:
                    agent.move(0, 2, -np.pi / 3)  # 匀速前飞左转
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(0, 1, 0)  # 匀速前飞
                else:
                    agent.move(0, 2, np.pi / 3)  # 匀速前飞右转
            else:
                if heading_fai_v < -np.pi / 10:
                    agent.move(0, 5, -np.pi / 4)  # 匀速左爬升
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(0, 5, 0)  # 匀速爬升
                else:
                    agent.move(0, 5, np.pi / 4)  # 匀速右爬升

    def disadvantageous_strategy(self, agent, target):
        """劣势策略"""
        # 计算相对方位
        pitch_gamma, heading_fai_v = agent.calculate_relative_direction(
            (agent.x, agent.y, agent.z),
            (target.x, target.y, target.z),
            agent.gamma,
            agent.fai_v
        )

        # 根据距离和方位选择动作
        if agent.distance(target) >= target.CAPTURE_DIST:
            # 距离较远，尝试摆脱
            if pitch_gamma < -np.pi / 10:
                if heading_fai_v < -np.pi / 10:
                    agent.move(0, 9, -3 * np.pi / 4)  # 匀速左俯冲，加大机动性
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(0, -9, 0)  # 匀速俯冲，加大机动性
                else:
                    agent.move(0, 9, 3 * np.pi / 4)  # 匀速右俯冲，加大机动性
            elif -np.pi / 10 <= pitch_gamma <= np.pi / 10:
                if heading_fai_v < -np.pi / 8:
                    agent.move(0, 2, -np.pi / 3)  # 匀速前飞左转
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(0, 1, 0)  # 匀速前飞
                else:
                    agent.move(0, 2, np.pi / 3)  # 匀速前飞右转
            else:
                if heading_fai_v < -np.pi / 10:
                    agent.move(0, 8, -np.pi / 4)  # 匀速左爬升，加大机动性
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(0, 8, 0)  # 匀速爬升，加大机动性
                else:
                    agent.move(0, 8, np.pi / 4)  # 匀速右爬升，加大机动性
        else:
            # 距离较近，加速逃离
            if pitch_gamma < -np.pi / 10:
                if heading_fai_v < -np.pi / 10:
                    agent.move(2, 5, np.pi / 4)  # 加速右上爬升
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(2, 5, 0)  # 加速向上爬升
                else:
                    agent.move(2, 5, -np.pi / 4)  # 加速左上爬升
            elif -np.pi / 10 <= pitch_gamma <= np.pi / 10:
                if heading_fai_v < -np.pi / 10:
                    agent.move(2, 2, np.pi / 3)  # 加速前飞右转
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(2, 2, np.pi / 3)  # 加速前飞右转
                else:
                    agent.move(2, 2, -np.pi / 3)  # 加速前飞左转
            else:
                if heading_fai_v < -np.pi / 10:
                    agent.move(2, 8, 3 * np.pi / 4)  # 加速右俯冲
                elif -np.pi / 10 <= heading_fai_v <= np.pi / 10:
                    agent.move(2, -8, 0)  # 加速俯冲
                else:
                    agent.move(2, 8, -3 * np.pi / 4)  # 加速左俯冲

    def check_fire_conditions(self):
        """检查开火条件"""
        # 红方攻击蓝方
        for red_agent in self.red_agents:
            if not red_agent.alive:
                continue
            for blue_agent in self.blue_agents:
                if blue_agent.alive and red_agent.is_able_to_fire(blue_agent):
                    blue_agent.alive = False
                    red_agent.recent_kills = getattr(red_agent, 'recent_kills', 0) + 1
                    print(f"Red {red_agent.agent_id} killed Blue {blue_agent.agent_id}")
                    break

        # 蓝方攻击红方
        for blue_agent in self.blue_agents:
            if not blue_agent.alive:
                continue
            for red_agent in self.red_agents:
                if red_agent.alive and blue_agent.is_able_to_fire(red_agent):
                    red_agent.alive = False
                    blue_agent.recent_kills = getattr(blue_agent, 'recent_kills', 0) + 1
                    print(f"Blue {blue_agent.agent_id} killed Red {red_agent.agent_id}")
                    break

    def check_safety_constraints(self):
        """检查安全约束"""
        for agent in self.red_agents + self.blue_agents:
            if agent.alive and not agent.is_within_safe_altitude():
                agent.alive = False
                print(f"{agent.team} {agent.agent_id} crashed (altitude: {agent.z:.1f}m)")

    def update_trajectories(self):
        """更新飞机轨迹记录"""
        for agent in self.red_agents + self.blue_agents:
            agent.trc_x.append(agent.x)
            agent.trc_y.append(agent.y)
            agent.trc_z.append(agent.z)

    def is_episode_done(self, time_expired):
        """判断回合是否结束"""
        red_alive = sum(1 for agent in self.red_agents if agent.alive)
        blue_alive = sum(1 for agent in self.blue_agents if agent.alive)

        # 任一方全灭或时间到
        return red_alive == 0 or blue_alive == 0 or time_expired

    def get_winner(self):
        """获取胜负结果"""
        red_alive = sum(1 for agent in self.red_agents if agent.alive)
        blue_alive = sum(1 for agent in self.blue_agents if agent.alive)

        if red_alive > blue_alive:
            return "Red"
        elif blue_alive > red_alive:
            return "Blue"
        else:
            return "Draw"

    def render(self, epoch_num):
        """渲染3D轨迹图"""
        if self.fig is None or self.ax is None:
            self.fig = plt.figure(figsize=(12, 10))
            self.ax = self.fig.add_subplot(111, projection='3d')
        else:
            self.ax.clear()

        # 设置图表标题和轴标签
        self.ax.set_title(f"2v2 Air Combat 3D Trajectory - Epoch {epoch_num} (Table Init)")
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')

        # 绘制红方轨迹
        colors_red = ['red', 'darkred']
        for i, agent in enumerate(self.red_agents):
            self.ax.plot(agent.trc_x, agent.trc_y, agent.trc_z,
                         c=colors_red[i], label=f'Red Agent {i + 1}', linewidth=2)

        # 绘制蓝方轨迹
        colors_blue = ['blue', 'darkblue']
        for i, agent in enumerate(self.blue_agents):
            self.ax.plot(agent.trc_x, agent.trc_y, agent.trc_z,
                         c=colors_blue[i], label=f'Blue Agent {i + 1}', linewidth=2)

        # 标记起始点和终点
        for i, agent in enumerate(self.red_agents):
            if len(agent.trc_x) > 0:
                self.ax.scatter(agent.trc_x[0], agent.trc_y[0], agent.trc_z[0],
                                c=colors_red[i], s=100, marker='^')
                self.ax.scatter(agent.trc_x[-1], agent.trc_y[-1], agent.trc_z[-1],
                                c=colors_red[i], s=100, marker='o')

        for i, agent in enumerate(self.blue_agents):
            if len(agent.trc_x) > 0:
                self.ax.scatter(agent.trc_x[0], agent.trc_y[0], agent.trc_z[0],
                                c=colors_blue[i], s=100, marker='^')
                self.ax.scatter(agent.trc_x[-1], agent.trc_y[-1], agent.trc_z[-1],
                                c=colors_blue[i], s=100, marker='o')

        # 计算坐标轴范围
        all_coords = []
        for agent in self.red_agents + self.blue_agents:
            all_coords.extend(agent.trc_x + agent.trc_y + agent.trc_z)

        if len(all_coords) > 0:
            coord_min, coord_max = np.min(all_coords), np.max(all_coords)
            margin = 0.1 * (coord_max - coord_min)
            self.ax.set_xlim(coord_min - margin, coord_max + margin)
            self.ax.set_ylim(coord_min - margin, coord_max + margin)
            self.ax.set_zlim(coord_min - margin, coord_max + margin)

        # 添加图例和网格线
        self.ax.legend()
        self.ax.grid(True)

        # 保存图片
        figure_save_path = "combat_trajectory_2v2_table_init"
        os.makedirs(figure_save_path, exist_ok=True)
        filename = f'trajectory_epoch_{epoch_num}.png'
        plt.savefig(os.path.join(figure_save_path, filename), dpi=300, bbox_inches='tight')

        # 清理内存
        self.ax.figure.canvas.draw()

    def close(self):
        """关闭渲染环境"""
        if self.fig:
            plt.close(self.fig)
            self.fig = None
            self.ax = None

    def get_situation_value(self):
        """获取当前态势值"""
        return self.reward_function.evaluator.evaluate(self.red_agents, self.blue_agents)


# =========================== 使用示例 ===========================#
if __name__ == "__main__":
    # 测试三种态势评估方法
    methods = ['weighted_average', 'topsis', 'max_membership']

    for method in methods:
        print(f"\n测试态势评估方法: {method}")
        print("-" * 50)

        # 创建环境
        env = MultiAgentAirCombatEnv2v2(
            situation_evaluation_method=method,
            max_steps=1000
        )

        # 重置环境
        observations = env.reset()
        print(f"观测数量: {len(observations)}")
        print(f"每个观测维度: {observations[0].shape}")
        print(f"动作空间: 0-{env.action_dim - 1} (离散)")

        # 运行几步
        for step in range(5):
            # 随机动作（两个智能体）
            actions = [np.random.randint(0, env.action_dim), np.random.randint(0, env.action_dim)]

            observations, rewards, done, info = env.step(actions)

            print(f"Step {step + 1}:")
            print(f"  红方动作: {actions}")
            print(f"  红方奖励: {[f'{r:.3f}' for r in rewards]}")
            print(f"  红方存活: {info['red_alive']}")
            print(f"  蓝方存活: {info['blue_alive']}")
            print(f"  态势值: {info['situation_value']:.3f}")

            if done:
                print(f"  战斗结束: {info['winner']}")
                break

        env.close()
        print(f"{method} 方法测试完成")

    print("\n2v2环境测试完成！(使用表格初始化参数)")