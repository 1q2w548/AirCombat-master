# model_ddqn_2v2.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import os
import warnings
from torch.cuda.amp import GradScaler, autocast

warnings.filterwarnings("ignore", category=DeprecationWarning)

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)


# 优先经验回放缓冲区
class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha_start=0.6, alpha_end=1.0, alpha_decay=1e-5):
        self.capacity = capacity
        self.alpha = alpha_start
        self.alpha_end = alpha_end
        self.alpha_decay = alpha_decay
        self.buffer = []
        self.pos = 0
        self.priorities = np.zeros((capacity,), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        max_priority = self.priorities.max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.pos] = (state, action, reward, next_state, done)
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size, beta):
        if len(self.buffer) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:self.pos]

        if not np.all(np.isfinite(priorities)):
            raise ValueError("Priorities contain non-finite values (NaN or Inf).")

        probabilities = priorities ** self.alpha
        sum_prob = probabilities.sum()

        if sum_prob == 0:
            probabilities = np.ones_like(probabilities) / len(probabilities)
        else:
            probabilities /= sum_prob

        if not np.all(np.isfinite(probabilities)):
            raise ValueError(f"Probabilities contain non-finite values after normalization: {probabilities}")

        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        samples = [self.buffer[idx] for idx in indices]
        total = len(self.buffer)
        weights = (total * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        return samples, indices, weights

    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority

    def update_alpha(self):
        self.alpha = min(self.alpha_end, self.alpha + self.alpha_decay)


class ResidualBlock(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.layer_norm(out)
        out = self.leaky_relu(out)
        out = self.fc2(out)
        out = self.leaky_relu(out)
        out += residual
        return out


class MultiAgentDuelingNetwork(nn.Module):
    """8维观测空间的多智能体决斗网络"""

    def __init__(self, state_size=8, action_size=27):
        super(MultiAgentDuelingNetwork, self).__init__()

        # 特征提取层 - 针对8维输入优化
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_size, 128),  # 8 -> 128
            nn.LayerNorm(128),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.1),

            nn.Linear(128, 256),  # 128 -> 256
            nn.LayerNorm(256),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.1),

            ResidualBlock(256, 256),
            ResidualBlock(256, 256),

            nn.Linear(256, 128),  # 256 -> 128
            nn.LayerNorm(128),
            nn.LeakyReLU(0.01),
        )

        # Dueling架构
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, 1)
        )

        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, action_size)
        )

    def forward(self, state):
        # 特征提取
        features = self.feature_extractor(state)

        # Dueling架构
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Q值计算
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values


class MultiAgentDDQN_2v2:
    def __init__(self, action_size=27, is_training=True):
        """
        2v2场景的多智能体DDQN
        观测空间：8维
        1. 自身状态：高度，速度，攻击角度 (3维)
        2. 队友相对信息：相对距离 (1维)
        3. 敌方1相对信息：相对距离，相对攻击角度 (2维)
        4. 敌方2相对信息：相对距离，相对攻击角度 (2维)
        """
        self.obs_size = 8  # 固定为8维
        self.action_size = action_size
        self.is_training = is_training

        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 共享经验回放缓冲区
        self.memory = PrioritizedReplayBuffer(capacity=200000)

        # 训练参数
        self.batch_size = 256
        self.gamma = 0.99
        self.learning_rate = 0.0001
        self.tau = 0.005  # 软更新参数

        # 探索参数 - 每个智能体独立的epsilon
        self.epsilon_start = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay_episodes = 8000
        self.warmup_episodes = 1000
        self.episode_count = 0
        self.agent_epsilons = [self.epsilon_start, self.epsilon_start]  # 2个智能体

        # PER参数
        self.beta = 0.4
        self.beta_increment = 1e-4

        # 共享网络 - 参数共享架构
        self.policy_net = MultiAgentDuelingNetwork(self.obs_size, self.action_size).to(self.device)
        self.target_net = MultiAgentDuelingNetwork(self.obs_size, self.action_size).to(self.device)
        self.update_target_network()
        self.target_net.eval()

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.loss_fn = nn.SmoothL1Loss(reduction='none')  # 用于PER权重

        # 混合精度训练
        self.scaler = GradScaler()

        print(f"MultiAgent DDQN initialized with {self.obs_size}D observation space")

    def get_agent_observation(self, agent_id, agents, enemies):
        """
        为指定智能体构建8维观测

        Args:
            agent_id: 当前智能体ID (0 or 1)
            agents: 红方智能体列表 [agent0, agent1]
            enemies: 蓝方智能体列表 [enemy0, enemy1]

        Returns:
            8维观测向量
        """
        current_agent = agents[agent_id]
        teammate = agents[1 - agent_id]  # 队友

        observation = []

        # 1. 自身状态 (3维)
        # 高度归一化到[0, 1] (假设最大高度10000m)
        normalized_altitude = current_agent.z / 10000.0
        # 速度归一化到[0, 1] (假设最大速度600m/s)
        normalized_velocity = current_agent.velocity / 600.0
        # 攻击角度 - 取与最近敌人的攻击角度，归一化到[0, 1]
        closest_enemy = min(enemies, key=lambda e: current_agent.distance(e))
        attack_angle = current_agent.target_angle(closest_enemy) / np.pi

        observation.extend([
            normalized_altitude,
            normalized_velocity,
            attack_angle
        ])

        # 2. 队友相对信息 (1维)
        # 相对距离归一化到[0, 1] (假设最大距离10000m)
        teammate_distance = current_agent.distance(teammate) / 10000.0
        observation.append(teammate_distance)

        # 3. 敌方1相对信息 (2维)
        enemy1 = enemies[0]
        enemy1_distance = current_agent.distance(enemy1) / 10000.0
        enemy1_attack_angle = current_agent.target_angle(enemy1) / np.pi

        observation.extend([
            enemy1_distance,
            enemy1_attack_angle
        ])

        # 4. 敌方2相对信息 (2维)
        enemy2 = enemies[1]
        enemy2_distance = current_agent.distance(enemy2) / 10000.0
        enemy2_attack_angle = current_agent.target_angle(enemy2) / np.pi

        observation.extend([
            enemy2_distance,
            enemy2_attack_angle
        ])

        # 确保观测维度正确
        assert len(observation) == 8, f"Observation dimension mismatch: {len(observation)} != 8"

        return np.array(observation, dtype=np.float32)

    def remember(self, agent_id, state, action, reward, next_state, done):
        """存储单个智能体的经验"""
        clipped_reward = np.clip(reward, -1000, 2000)
        self.memory.add(np.array(state), action, clipped_reward, np.array(next_state), done)

    def remember_batch(self, states, actions, rewards, next_states, dones):
        """批量存储多个智能体的经验"""
        for i in range(len(states)):
            self.remember(i, states[i], actions[i], rewards[i], next_states[i], dones[i])

    def act(self, states, training=True):
        """为所有智能体选择动作"""
        actions = []
        for i, state in enumerate(states):
            if training and (random.random() < self.agent_epsilons[i] or self.episode_count < self.warmup_episodes):
                action = random.randrange(self.action_size)
            else:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    action_values = self.policy_net(state_tensor)
                action = action_values.argmax().item()
            actions.append(action)
        return actions

    def update_epsilon(self):
        """更新探索率"""
        self.episode_count += 1

        for i in range(len(self.agent_epsilons)):
            if self.episode_count < self.warmup_episodes:
                self.agent_epsilons[i] = self.epsilon_start
            elif self.episode_count < self.warmup_episodes + self.epsilon_decay_episodes:
                decay_progress = (self.episode_count - self.warmup_episodes) / self.epsilon_decay_episodes
                self.agent_epsilons[i] = max(
                    self.epsilon_min,
                    self.epsilon_start - (self.epsilon_start - self.epsilon_min) * decay_progress
                )
            else:
                self.agent_epsilons[i] = self.epsilon_min

    def replay(self):
        """经验回放训练"""
        if not self.is_training or len(self.memory.buffer) < self.batch_size:
            return None

        try:
            batch, indices, weights = self.memory.sample(self.batch_size, beta=self.beta)
        except ValueError as e:
            print(f"Error during sampling: {e}")
            return None

        # 动态调整参数
        self.beta = min(1.0, self.beta + self.beta_increment)
        self.memory.update_alpha()

        # 准备批量数据
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        weights = torch.FloatTensor(weights).unsqueeze(1).to(self.device)

        # Double DQN训练
        with autocast():
            current_q_values = self.policy_net(states).gather(1, actions)

            with torch.no_grad():
                next_actions = self.policy_net(next_states).argmax(1).unsqueeze(1)
                next_q_values = self.target_net(next_states).gather(1, next_actions)
                target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

            td_errors = target_q_values - current_q_values

            # 检查数值稳定性
            if torch.isnan(td_errors).any() or torch.isinf(td_errors).any():
                print("Warning: TD errors contain NaN or Inf")
                return None

            # 加权损失
            loss = (self.loss_fn(current_q_values, target_q_values) * weights).mean()

        # 反向传播
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # 更新优先级
        new_priorities = td_errors.abs().detach().cpu().numpy() + 1e-6
        if np.all(np.isfinite(new_priorities)):
            self.memory.update_priorities(indices, new_priorities)

        # 软更新目标网络
        self.soft_update_target_network()

        return loss.item()

    def soft_update_target_network(self):
        """软更新目标网络"""
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

    def update_target_network(self):
        """硬更新目标网络"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def load_checkpoint(self, filename):
        """加载检查点"""
        start_episode = 0
        training_rewards = []

        if not os.path.exists(filename):
            print(f"No checkpoint found at {filename}")
            print("Starting new training session")
            return start_episode, training_rewards

        try:
            checkpoint = torch.load(filename, map_location=self.device)

            # 加载模型参数
            self.policy_net.load_state_dict(checkpoint['model_state_dict'])
            self.target_net.load_state_dict(checkpoint['model_state_dict'])

            # 加载优化器状态
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 加载训练状态
            start_episode = checkpoint['episode']
            self.agent_epsilons = checkpoint.get('agent_epsilons', [self.epsilon_start, self.epsilon_start])
            self.episode_count = start_episode
            training_rewards = checkpoint.get('training_rewards', [])

            print(f"Successfully loaded checkpoint from {filename}")
            print(f"Resuming from episode {start_episode}")
            print(f"Current epsilon values: {self.agent_epsilons}")

        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            print("Starting new training session")

        return start_episode, training_rewards

    def save_checkpoint(self, episode, training_rewards, filename):
        """保存检查点"""
        checkpoint = {
            'episode': episode,
            'model_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'agent_epsilons': self.agent_epsilons,
            'training_rewards': training_rewards
        }
        torch.save(checkpoint, filename)
        print(f"Checkpoint saved at episode {episode}")

    @property
    def epsilon(self):
        """返回平均epsilon值（兼容性）"""
        return sum(self.agent_epsilons) / len(self.agent_epsilons)


# 使用示例
if __name__ == "__main__":
    # 创建2v2多智能体DDQN
    agent = MultiAgentDDQN_2v2(action_size=27, is_training=True)

    # 模拟观测数据
    agents = [None, None]  # 模拟智能体对象
    enemies = [None, None]  # 模拟敌方对象

    print("MultiAgent DDQN 2v2 initialized successfully!")
    print(f"Observation space: {agent.obs_size} dimensions")
    print(f"Action space: {agent.action_size} actions")
    print(f"Network architecture: {agent.policy_net}")