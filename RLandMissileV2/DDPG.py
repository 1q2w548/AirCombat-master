import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
import os
import random
from collections import deque

class Actor(nn.Module):
    """Actor网络：输出连续动作"""
    def __init__(self, state_dim, action_dim, action_bound):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, action_dim)
        self.action_bound = torch.tensor(action_bound, dtype=torch.float32, requires_grad=False)
    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        a = torch.tanh(self.fc3(x)) * self.action_bound.detach()  # 限制动作范围
        return a

class Critic(nn.Module):
    """Critic网络：输出动作价值Q(s,a)"""
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # 状态分支
        self.fc1_s = nn.Linear(state_dim, 128)
        # 动作分支
        self.fc1_a = nn.Linear(action_dim, 128)
        # 合并分支
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, s, a):
        x_s = F.relu(self.fc1_s(s))
        x_a = F.relu(self.fc1_a(a))
        x = torch.cat([x_s, x_a], dim=1)
        x = F.relu(self.fc2(x))
        q = self.fc3(x)
        return q

class DDPG:
    """DDPG算法类"""
    def __init__(self, state_dim, action_dim, action_bound):
        # 网络初始化
        self.actor = Actor(state_dim, action_dim, action_bound)
        self.critic1 = Critic(state_dim, action_dim)
        self.critic2 = Critic(state_dim, action_dim)
        self.target_actor = Actor(state_dim, action_dim, action_bound)
        self.target_critic1 = Critic(state_dim, action_dim)
        self.target_critic2 = Critic(state_dim, action_dim)

        # 复制参数到目标网络
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        # 优化器
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_optim = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=1e-4
        )

        # 经验回放池
        self.replay_buffer = deque(maxlen=int(1e5))
        self.batch_size = 32
        self.gamma = 0.9  # 折扣因子
        self.tau = 0.005  # 目标网络软更新系数
        self.action_dim = action_dim

    def select_action(self, s, explore_noise=0.1):
        """选择动作（带探索噪声）"""
        s_tensor = torch.FloatTensor(s).unsqueeze(0)
        a = self.actor(s_tensor).detach().numpy()[0]
        # 添加探索噪声
        a += explore_noise * np.random.randn(self.action_dim)
        return a

    def store_experience(self, s, a, r, s_next, done):
        """存储经验到回放池"""
        self.replay_buffer.append((s, a, r, s_next, done))

    def update(self):
        """更新网络参数"""
        if len(self.replay_buffer) < self.batch_size:
            return  # 回放池样本不足，不更新

        # 采样batch
        batch = random.sample(self.replay_buffer, self.batch_size)
        s_batch = torch.FloatTensor([x[0] for x in batch])
        a_batch = torch.FloatTensor([x[1] for x in batch])
        r_batch = torch.FloatTensor([x[2] for x in batch]).unsqueeze(1)
        s_next_batch = torch.FloatTensor([x[3] for x in batch])
        done_batch = torch.FloatTensor([x[4] for x in batch]).unsqueeze(1)

        # ---------------------- 更新Critic网络 ----------------------
        with torch.no_grad():
            # 目标动作
            a_next_batch = self.target_actor(s_next_batch)
            # 目标Q值（双Critic取最小，缓解过估计）
            q1_next = self.target_critic1(s_next_batch, a_next_batch)
            q2_next = self.target_critic2(s_next_batch, a_next_batch)
            q_next = torch.min(q1_next, q2_next)
            q_target = r_batch + self.gamma * q_next * (1 - done_batch)

        # 计算Critic损失
        q1 = self.critic1(s_batch, a_batch)
        q2 = self.critic2(s_batch, a_batch)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        # 反向传播优化Critic
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # ---------------------- 更新Actor网络 ----------------------
        # 冻结Critic网络
        for param in self.critic1.parameters():
            param.requires_grad = False
        for param in self.critic2.parameters():
            param.requires_grad = False

        # 计算Actor损失（最大化Q值，即最小化-Q值）
        a_pred = self.actor(s_batch)
        actor_loss = -torch.mean(self.critic1(s_batch, a_pred))

        # 反向传播优化Actor
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # 解冻Critic网络
        for param in self.critic1.parameters():
            param.requires_grad = True
        for param in self.critic2.parameters():
            param.requires_grad = True

        # ---------------------- 软更新目标网络 ----------------------
        self.soft_update(self.actor, self.target_actor)
        self.soft_update(self.critic1, self.target_critic1)
        self.soft_update(self.critic2, self.target_critic2)

        return actor_loss.item(), critic_loss.item()

    def soft_update(self, source, target):
        """软更新目标网络"""
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * source_param.data + (1 - self.tau) * target_param.data)

    def save_model(self, path):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'actor': self.actor.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict()
        }, path)

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.target_actor.load_state_dict(checkpoint['actor'])
        self.target_critic1.load_state_dict(checkpoint['critic1'])
        self.target_critic2.load_state_dict(checkpoint['critic2'])