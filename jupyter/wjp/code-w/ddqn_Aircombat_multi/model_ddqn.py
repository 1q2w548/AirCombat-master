# model_ddqn.py
import glob
import gym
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

        # 检查优先级是否包含 NaN 或 Inf
        if not np.all(np.isfinite(priorities)):
            raise ValueError("Priorities contain non-finite values (NaN or Inf).")

        probabilities = priorities ** self.alpha
        sum_prob = probabilities.sum()

        if sum_prob == 0:
            # 如果所有优先级为零，重新初始化为均匀分布
            probabilities = np.ones_like(probabilities) / len(probabilities)
        else:
            probabilities /= sum_prob

        # 再次检查概率是否包含 NaN 或 Inf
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


class DuelingDeepQNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(DuelingDeepQNetwork, self).__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_size, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(negative_slope=0.01),
            ResidualBlock(512, 512),
            ResidualBlock(512, 512),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(negative_slope=0.01),
            ResidualBlock(256, 256),
            ResidualBlock(256, 256)
        )
        self.value_stream = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(256, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(256, action_size)
        )

    def forward(self, state):
        features = self.feature(state)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        q_values = value + (advantage - advantage.mean())
        return q_values


# 定义 DDQN 智能体
class DDQNAgent:
    def __init__(self, state_size, action_size, is_training=True):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = PrioritizedReplayBuffer(capacity=100000)
        self.beta = 0.4  # 初始 beta 值
        self.beta_increment = 1e-4  # beta 的递增步长
        self.batch_size = 128
        self.gamma = 0.99
        self.learning_rate = 0.0001  # 修正为 1e-4
        self.is_training = is_training

        # Epsilon 参数
        self.epsilon_min = 0.1  # 最小探索率
        self.epsilon_start = 1.0  # 初始探索率
        self.epsilon_decay_episodes = 7000  # 衰减7000个回合
        self.warmup_episodes = 800  # 热身800个回合
        self.episode_count = 0
        self.epsilon = self.epsilon_start

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 网络
        self.policy_net = DuelingDeepQNetwork(state_size, action_size).to(self.device)
        self.target_net = DuelingDeepQNetwork(state_size, action_size).to(self.device)
        self.update_target_network()
        self.target_net.eval()

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)  # 使用 self.learning_rate

        # 损失函数
        self.loss_fn = nn.SmoothL1Loss()

        # 混合精度训练
        self.scaler = GradScaler()

    def remember(self, state, action, reward, next_state, done):
        clipped_reward = np.clip(reward, -1000, 1500)  # 根据环境调整裁剪范围
        self.memory.add(np.array(state), action, clipped_reward, np.array(next_state), done)

    def act(self, state):
        if random.random() < self.epsilon or self.episode_count < self.warmup_episodes:
            return random.randrange(self.action_size)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_values = self.policy_net(state)
        return action_values.argmax().item()

    def update_epsilon(self):
        self.episode_count += 1
        if self.episode_count < self.warmup_episodes:
            # 热身阶段保持高探索率
            self.epsilon = self.epsilon_start
        elif self.episode_count < self.warmup_episodes + self.epsilon_decay_episodes:
            # 衰减阶段线性衰减
            decay_progress = (self.episode_count - self.warmup_episodes) / self.epsilon_decay_episodes
            self.epsilon = max(self.epsilon_min, self.epsilon_start - (self.epsilon_start - self.epsilon_min) * decay_progress)
        else:
            # 稳定阶段保持最低探索率
            self.epsilon = self.epsilon_min

    def replay(self):
        if not self.is_training:
            return None
        if len(self.memory.buffer) < self.batch_size:
            return None

        try:
            batch, indices, weights = self.memory.sample(self.batch_size, beta=self.beta)
        except ValueError as e:
            print(f"Error during sampling: {e}")
            return None

        # 动态调整 beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        # 动态调整 alpha
        self.memory.update_alpha()

        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        weights = torch.FloatTensor(weights).unsqueeze(1).to(self.device)

        with autocast():
            # 当前 Q 值 (保留梯度追踪)
            current_q_values = self.policy_net(states).gather(1, actions)

            # 计算目标 Q 值 (禁用梯度追踪)
            with torch.no_grad():
                next_actions = self.policy_net(next_states).argmax(1).unsqueeze(1)
                next_q_values = self.target_net(next_states).gather(1, next_actions)
                target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

            # 计算 TD 误差
            td_errors = target_q_values - current_q_values

            # 检查 TD 误差是否包含 NaN 或 Inf
            if torch.isnan(td_errors).any() or torch.isinf(td_errors).any():
                raise ValueError("TD errors contain NaN or Inf.")

            # 计算损失
            loss = (self.loss_fn(current_q_values, target_q_values) * weights).mean()

        # 优化模型
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # 更新优先级
        new_priorities = td_errors.abs().detach().cpu().numpy() + 1e-6

        # 检查新优先级是否包含 NaN 或 Inf
        if not np.all(np.isfinite(new_priorities)):
            raise ValueError("New priorities contain non-finite values (NaN or Inf).")

        self.memory.update_priorities(indices, new_priorities)

        return loss.item()

    def update_target_network(self):
        """将策略网络的参数复制到目标网络"""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def soft_update_target_network(self):
        """软更新目标网络参数（若需要使用）"""
        tau = 1e-3  # 软更新参数
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(tau * policy_param.data + (1.0 - tau) * target_param.data)

    def load_checkpoint(self, filename):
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
            self.target_net.load_state_dict(checkpoint['model_state_dict'])  # 同步 target_net

            # 加载优化器状态
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            # 加载训练状态
            start_episode = checkpoint['episode']
            self.epsilon = checkpoint['epsilon']
            self.episode_count = start_episode  # 更新 episode_count
            training_rewards = checkpoint.get('training_rewards', [])

            print(f"Successfully loaded checkpoint from {filename}")
            print(f"Resuming from episode {start_episode}")
            print(f"Current epsilon value: {self.epsilon}")
            print(f"Loaded {len(training_rewards)} previous reward records")

        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            print("Starting new training session")

        return start_episode, training_rewards

