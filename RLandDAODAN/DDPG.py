import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import random
import heapq  # 用于优先经验回放的堆结构


class Actor(nn.Module):
    """Actor网络：添加BatchNorm加速收敛"""
    def __init__(self, state_dim, action_dim, action_bound):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)  # 输入层BatchNorm
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)  # 隐藏层BatchNorm
        self.fc3 = nn.Linear(128, action_dim)
        self.action_bound = torch.tensor(action_bound, dtype=torch.float32, requires_grad=False)

    def forward(self, s):
        x = F.relu(self.bn1(self.fc1(s)))  # 先BN再激活
        x = F.relu(self.bn2(self.fc2(x)))
        a = torch.tanh(self.fc3(x)) * self.action_bound.detach()  # 限制动作范围
        return a


class Critic(nn.Module):
    """Critic网络：添加BatchNorm和梯度稳定性优化"""
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()
        # 状态分支
        self.fc1_s = nn.Linear(state_dim, 128)
        self.bn1_s = nn.BatchNorm1d(128)  # 状态分支BatchNorm
        # 动作分支
        self.fc1_a = nn.Linear(action_dim, 128)
        self.bn1_a = nn.BatchNorm1d(128)  # 动作分支BatchNorm
        # 合并分支
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)  # 合并层BatchNorm
        self.fc3 = nn.Linear(128, 1)

    def forward(self, s, a):
        x_s = F.relu(self.bn1_s(self.fc1_s(s)))  # 状态分支：BN+激活
        x_a = F.relu(self.bn1_a(self.fc1_a(a)))  # 动作分支：BN+激活
        x = torch.cat([x_s, x_a], dim=1)
        x = F.relu(self.bn2(self.fc2(x)))  # 合并层：BN+激活
        q = self.fc3(x)
        return q


class DDPG:
    """优化后的DDPG算法：集成PER、梯度裁剪等"""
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

        # 优化器（调整学习率，Critic学习率略高于Actor）
        self.actor_optim = optim.Adam(self.actor.parameters(), lr=5e-5)
        self.critic_optim = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=1e-4,
            weight_decay=1e-5  # 加L2正则防止过拟合
        )

        # 优先经验回放池（PER）配置
        self.memory = []  # 存储格式：(优先级, 经验索引, s, a, r, s_next, done)
        self.memory_capacity = int(1e5)  # 经验池容量
        self.alpha = 0.6  # 优先级权重（0=纯随机，1=纯优先级）
        self.beta = 0.4   # 重要性采样权重（初始值）
        self.beta_increment = 1e-4  # beta随训练递增到1
        self.epsilon = 1e-6  # 防止优先级为0
        self.current_idx = 0  # 经验索引计数器

        # 训练参数（优化版）
        self.batch_size = 128  # 增大batch_size提升稳定性
        self.gamma = 0.95  # 提高折扣因子，增强长期奖励影响
        self.tau = 0.005  # 目标网络软更新系数（小值更稳定）
        self.action_dim = action_dim
        self.grad_clip = 1.0  # 梯度裁剪阈值

    def select_action(self, s, explore_noise=0.1):
        """选择动作（带探索噪声，兼容噪声衰减策略）"""
        self.actor.eval()  # 推理时关闭BN层的训练模式
        with torch.no_grad():
            s_tensor = torch.FloatTensor(s).unsqueeze(0)
            a = self.actor(s_tensor).detach().numpy()[0]
        self.actor.train()  # 恢复训练模式
        # 添加探索噪声（高斯噪声）
        a += explore_noise * np.random.randn(self.action_dim)
        return a

    def store_experience(self, s, a, r, s_next, done):
        """存储经验到优先回放池（自动分配初始优先级）"""
        # 初始优先级设为当前最大优先级（无经验时设为1.0）
        max_prio = max([exp[0] for exp in self.memory]) if self.memory else 1.0
        # 存储格式：(优先级, 索引, s, a, r, s_next, done)
        heapq.heappush(self.memory, (max_prio, self.current_idx, s, a, r, s_next, done))
        self.current_idx += 1
        # 超出容量时删除优先级最低的经验
        if len(self.memory) > self.memory_capacity:
            heapq.heappop(self.memory)

    def sample_batch(self):
        """从优先回放池采样batch，返回经验、索引和重要性权重"""
        # 提取所有经验的优先级
        prios = np.array([exp[0] for exp in self.memory])
        # 计算采样概率（优先级^alpha）
        probs = prios ** self.alpha
        probs /= probs.sum()
        # 按概率采样batch_size个经验
        indices = np.random.choice(len(self.memory), self.batch_size, p=probs)
        batch = [self.memory[i] for i in indices]
        # 计算重要性采样权重（修正偏差）
        total = len(self.memory)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()  # 归一化权重
        # 提取经验数据
        s_batch = torch.FloatTensor([exp[2] for exp in batch])
        a_batch = torch.FloatTensor([exp[3] for exp in batch])
        r_batch = torch.FloatTensor([exp[4] for exp in batch]).unsqueeze(1)
        s_next_batch = torch.FloatTensor([exp[5] for exp in batch])
        done_batch = torch.FloatTensor([exp[6] for exp in batch]).unsqueeze(1)
        # 更新beta（逐步递增到1）
        self.beta = min(self.beta + self.beta_increment, 1.0)
        return (s_batch, a_batch, r_batch, s_next_batch, done_batch,
                [exp[1] for exp in batch], torch.FloatTensor(weights).unsqueeze(1))

    def update(self):
        """更新网络（集成PER和梯度裁剪）"""
        if len(self.memory) < self.batch_size:
            return None  # 样本不足时不更新

        # 从优先回放池采样
        (s_batch, a_batch, r_batch, s_next_batch, done_batch,
         indices, weights) = self.sample_batch()

        # ---------------------- 更新Critic网络 ----------------------
        with torch.no_grad():
            # 目标动作
            a_next_batch = self.target_actor(s_next_batch)
            # 双Critic取最小Q值，缓解过估计
            q1_next = self.target_critic1(s_next_batch, a_next_batch)
            q2_next = self.target_critic2(s_next_batch, a_next_batch)
            q_next = torch.min(q1_next, q2_next)
            q_target = r_batch + self.gamma * q_next * (1 - done_batch)

        # 计算当前Q值
        q1 = self.critic1(s_batch, a_batch)
        q2 = self.critic2(s_batch, a_batch)
        # 带重要性权重的Critic损失（PER核心）
        critic_loss = (F.mse_loss(q1, q_target, reduction='none') * weights).mean() + \
                      (F.mse_loss(q2, q_target, reduction='none') * weights).mean()

        # 反向传播+梯度裁剪（防止梯度爆炸）
        self.critic_optim.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), self.grad_clip)
        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), self.grad_clip)
        self.critic_optim.step()

        # ---------------------- 更新Actor网络 ----------------------
        # 冻结Critic参数
        for param in self.critic1.parameters():
            param.requires_grad = False
        for param in self.critic2.parameters():
            param.requires_grad = False

        # 计算Actor损失（最大化Q值）
        a_pred = self.actor(s_batch)
        actor_loss = -torch.mean(self.critic1(s_batch, a_pred))

        # 反向传播+梯度裁剪
        self.actor_optim.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.actor_optim.step()

        # 解冻Critic参数
        for param in self.critic1.parameters():
            param.requires_grad = True
        for param in self.critic2.parameters():
            param.requires_grad = True

        # ---------------------- 更新经验优先级（PER核心） ----------------------
        with torch.no_grad():
            # 用当前Q值与目标Q值的误差作为新优先级
            td_errors = torch.abs(q1 - q_target).cpu().numpy().flatten()
        for i, idx in enumerate(indices):
            # 找到对应索引的经验并更新优先级（添加epsilon防止为0）
            for j in range(len(self.memory)):
                if self.memory[j][1] == idx:
                    self.memory[j] = (td_errors[i] + self.epsilon, idx,
                                     self.memory[j][2], self.memory[j][3],
                                     self.memory[j][4], self.memory[j][5],
                                     self.memory[j][6])
                    break  # 找到后退出循环

        # ---------------------- 软更新目标网络 ----------------------
        self.soft_update(self.actor, self.target_actor)
        self.soft_update(self.critic1, self.target_critic1)
        self.soft_update(self.critic2, self.target_critic2)

        return actor_loss.item(), critic_loss.item()

    def soft_update(self, source, target):
        """软更新目标网络（维持稳定性）"""
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.tau * source_param.data +
                                   (1 - self.tau) * target_param.data)

    def save_model(self, path):
        """保存模型（兼容原有逻辑）"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'actor': self.actor.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict()
        }, path)

    def load_model(self, path):
        """加载模型（兼容原有逻辑）"""
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.target_actor.load_state_dict(checkpoint['actor'])
        self.target_critic1.load_state_dict(checkpoint['critic1'])
        self.target_critic2.load_state_dict(checkpoint['critic2'])