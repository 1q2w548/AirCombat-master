"""
WAMSA vs 最大隶属度态势评估方法对战测试
红方：WAMSA方法训练的智能体（2架）
蓝方：最大隶属度方法训练的智能体（2架）
"""
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
import os
import pandas as pd
import time
from datetime import datetime
import csv
import json

# 导入自定义模块
from per_ddqn_model01 import MultiAgentDDQN_2v2
from multi_aircombat01 import MultiAgentAirCombatEnv2v2


def set_seed(seed=42):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class WAMSAvsMaxMembershipBattleTest:
    def __init__(self, train_episode=5000):
        # 测试配置
        self.num_episodes = 10  # 对战回合数
        self.episode_timeout = 1000  # 每回合最大步数
        self.train_episode = train_episode  # 训练回合数

        # 模型路径
        self.wamsa_model_path = f"trained_models/WAMSA/checkpoint_episode_{train_episode}.pth"
        self.max_membership_model_path = f"trained_models/MaxMembership/checkpoint_episode_{train_episode}.pth"

        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 使用设备: {self.device}")

        # 创建保存目录
        self.save_dir = f"battle_test_results_episode_{train_episode}/WAMSA_vs_MaxMembership"
        os.makedirs(self.save_dir, exist_ok=True)

        # 创建轨迹保存目录
        self.trajectory_dir = os.path.join(self.save_dir, "trajectories")
        os.makedirs(self.trajectory_dir, exist_ok=True)

        # 测试记录
        self.battle_results = []
        self.detailed_logs = []

        # 初始化战斗记录CSV文件
        self.battle_csv_path = os.path.join(self.save_dir, 'WAMSA_vs_MaxMembership_battle_records.csv')
        self.init_battle_csv()

        print("✅ 对战测试器初始化完成")
        print(f"🥊 WAMSA vs 最大隶属度 (训练{train_episode}回合)")
        print(f"🎯 对战回合数: {self.num_episodes}")
        print(f"📁 轨迹保存目录: {self.trajectory_dir}")

    def init_battle_csv(self):
        """初始化战斗记录CSV文件"""
        with open(self.battle_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Episode_ID', 'Agent_Strategy', 'Enemy_Strategy', 'Battle_Result'])
        print(f"📝 战斗记录CSV文件初始化: {self.battle_csv_path}")

    def init_trajectory_csv(self, episode_num):
        """初始化单回合轨迹CSV文件"""
        trajectory_filename = f'episode_{episode_num + 1}_trajectory.csv'
        trajectory_path = os.path.join(self.trajectory_dir, trajectory_filename)

        with open(trajectory_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Step', 'AgentID', 'Team', 'X', 'Y', 'Z', 'Gamma', 'Fai_v', 'Velocity', 'Alive'])

        return trajectory_path

    def save_trajectory_step(self, trajectory_writer, step, agents, team_name):
        """保存单步轨迹数据"""
        for i, agent in enumerate(agents):
            agent_id = f"exp{self.train_episode}_{team_name.lower()}{i + 1}"

            # 获取智能体状态
            if hasattr(agent, 'x') and hasattr(agent, 'y') and hasattr(agent, 'z'):
                x, y, z = agent.x, agent.y, agent.z
                gamma = getattr(agent, 'gamma', 0.0)
                fai_v = getattr(agent, 'fai_v', 0.0)
                velocity = getattr(agent, 'velocity', 300.0)
                alive = getattr(agent, 'alive', True)
            else:
                # 如果智能体没有直接的位置属性，尝试其他方式获取
                x, y, z = 0.0, 0.0, 0.0  # 默认值
                gamma, fai_v, velocity = 0.0, 0.0, 300.0
                alive = True

            trajectory_writer.writerow([
                step, agent_id, team_name, x, y, z, gamma, fai_v, velocity, alive
            ])

    def save_battle_record_to_csv(self, episode_id, winner):
        """保存单场战斗记录到CSV"""
        # 转换Battle_Result为数值
        if winner == 'Red':
            battle_result = 1
        elif winner == 'Blue':
            battle_result = 0
        else:  # Draw
            battle_result = 0.5

        # 准备记录数据
        record = [
            episode_id,  # Episode_ID
            'WAMSA',  # Agent_Strategy (红方)
            'MaxMembership',  # Enemy_Strategy (蓝方)
            battle_result  # Battle_Result
        ]

        # 写入CSV文件
        with open(self.battle_csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(record)

    def load_agents(self):
        """加载训练好的智能体"""
        print(f"\n📁 加载训练{self.train_episode}回合的模型...")

        # 加载WAMSA智能体（红方）
        print(f"🔴 加载红方WAMSA模型: {self.wamsa_model_path}")
        self.red_agent = MultiAgentDDQN_2v2(action_size=27, is_training=False)
        red_episode, _ = self.red_agent.load_checkpoint(self.wamsa_model_path)

        # 禁用探索
        self.red_agent.agent_epsilons = [0.0, 0.0]
        self.red_agent.episode_count = self.red_agent.warmup_episodes

        print(f"✅ 红方WAMSA模型加载完成 (训练回合: {red_episode})")

        # 加载最大隶属度智能体（蓝方）
        print(f"🔵 加载蓝方最大隶属度模型: {self.max_membership_model_path}")
        self.blue_agent = MultiAgentDDQN_2v2(action_size=27, is_training=False)
        blue_episode, _ = self.blue_agent.load_checkpoint(self.max_membership_model_path)

        # 禁用探索
        self.blue_agent.agent_epsilons = [0.0, 0.0]
        self.blue_agent.episode_count = self.blue_agent.warmup_episodes

        print(f"✅ 蓝方最大隶属度模型加载完成 (训练回合: {blue_episode})")

    def create_battle_environment(self):
        """创建对战环境"""
        # 使用WAMSA作为基础环境（也可以使用中性环境）
        self.env = MultiAgentAirCombatEnv2v2(
            situation_evaluation_method='weighted_average',  # 使用WAMSA作为环境基础
            max_steps=self.episode_timeout
        )
        print("🏟️  对战环境创建完成 (基于WAMSA环境)")

    def modify_environment_for_battle(self):
        """修改环境以支持双方智能体对战"""
        # 重写环境的step方法来支持双方智能体对战
        self.original_step = self.env.step
        self.original_enemy_strategy = self.env.enemy_multi_agent_strategy

        def battle_step(red_actions):
            """修改后的step方法：红方动作 + 蓝方智能体动作"""

            # 获取当前观测（需要为蓝方构造观测）
            blue_observations = self.get_blue_observations()

            # 蓝方智能体选择动作
            blue_actions = self.blue_agent.act(blue_observations, training=False)

            # 替换蓝方的专家策略为智能体策略
            def intelligent_blue_strategy(agent_copy, enemies_copy):
                """用智能体动作替换蓝方专家策略"""
                for i, blue_agent_env in enumerate(self.env.blue_agents):
                    if blue_agent_env.alive and i < len(blue_actions):
                        blue_agent_env.action(blue_actions[i])

            # 临时替换蓝方策略
            self.env.enemy_multi_agent_strategy = intelligent_blue_strategy

            # 执行环境步进（只传入红方动作）
            result = self.original_step(red_actions)

            # 恢复原始策略
            self.env.enemy_multi_agent_strategy = self.original_enemy_strategy

            return result

        # 替换环境的step方法
        self.env.step = battle_step

    def get_blue_observations(self):
        """为蓝方构造观测（蓝方视角）"""
        observations = []

        for i, agent in enumerate(self.env.blue_agents):
            if not agent.alive:
                observations.append(np.zeros(8))
                continue

            teammate = self.env.blue_agents[1 - i]

            observation = []

            # 1. 自身状态 (3维)
            normalized_altitude = agent.z / 10000.0
            normalized_velocity = agent.velocity / 600.0
            # 攻击角度 - 与最近红方的攻击角度
            closest_enemy = min([e for e in self.env.red_agents if e.alive],
                                key=lambda e: agent.distance(e), default=self.env.red_agents[0])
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
                teammate_distance = 1.0
            observation.append(teammate_distance)

            # 3. 敌方1相对信息 (2维) - 这里的敌方是红方
            if self.env.red_agents[0].alive:
                enemy1_distance = agent.distance(self.env.red_agents[0]) / 10000.0
                enemy1_attack_angle = agent.target_angle(self.env.red_agents[0]) / np.pi
            else:
                enemy1_distance = 1.0
                enemy1_attack_angle = 1.0
            observation.extend([enemy1_distance, enemy1_attack_angle])

            # 4. 敌方2相对信息 (2维)
            if self.env.red_agents[1].alive:
                enemy2_distance = agent.distance(self.env.red_agents[1]) / 10000.0
                enemy2_attack_angle = agent.target_angle(self.env.red_agents[1]) / np.pi
            else:
                enemy2_distance = 1.0
                enemy2_attack_angle = 1.0
            observation.extend([enemy2_distance, enemy2_attack_angle])

            assert len(observation) == 8, f"Blue agent {i} observation dimension mismatch: {len(observation)} != 8"
            observations.append(np.array(observation, dtype=np.float32))

        return observations

    def run_single_battle(self, episode_num):
        """运行单场对战"""
        print(f"\n🥊 第 {episode_num + 1} 场对战开始")

        # 初始化轨迹记录
        trajectory_path = self.init_trajectory_csv(episode_num)
        trajectory_file = open(trajectory_path, 'a', newline='', encoding='utf-8')
        trajectory_writer = csv.writer(trajectory_file)

        try:
            # 重置环境
            red_observations = self.env.reset()

            episode_steps = 0
            episode_start_time = time.time()

            # 记录详细信息
            episode_log = {
                'episode': episode_num + 1,
                'steps': [],
                'red_actions': [],
                'blue_actions': [],
                'red_rewards': [],
                'situation_values': [],
                'trajectory_file': trajectory_path
            }

            # 记录初始状态
            self.save_trajectory_step(trajectory_writer, episode_steps, self.env.red_agents, "Red")
            self.save_trajectory_step(trajectory_writer, episode_steps, self.env.blue_agents, "Blue")

            while True:
                # 红方选择动作
                red_actions = self.red_agent.act(red_observations, training=False)

                # 环境步进（内部会自动处理蓝方动作）
                next_red_observations, red_rewards, done, info = self.env.step(red_actions)

                episode_steps += 1

                # 记录轨迹数据
                self.save_trajectory_step(trajectory_writer, episode_steps, self.env.red_agents, "Red")
                self.save_trajectory_step(trajectory_writer, episode_steps, self.env.blue_agents, "Blue")

                # 记录步骤信息
                episode_log['steps'].append(episode_steps)
                episode_log['red_actions'].append(red_actions.copy())
                episode_log['red_rewards'].append(red_rewards.copy())
                episode_log['situation_values'].append(info.get('situation_value', 0.5))

                # 更新状态
                red_observations = next_red_observations

                # 检查结束条件
                if done or episode_steps >= self.episode_timeout:
                    break

        finally:
            # 确保文件被正确关闭
            trajectory_file.close()

        # 获取战斗结果
        winner = self.judge_winner(info)
        episode_duration = time.time() - episode_start_time

        # 记录战斗结果
        battle_result = {
            'episode': episode_num + 1,
            'winner': winner,
            'red_alive': info.get('red_alive', 0),
            'blue_alive': info.get('blue_alive', 0),
            'steps': episode_steps,
            'duration': episode_duration,
            'final_situation_value': info.get('situation_value', 0.5),
            'red_total_reward': sum(red_rewards) if red_rewards else 0
        }

        self.battle_results.append(battle_result)
        episode_log['result'] = battle_result
        self.detailed_logs.append(episode_log)

        # 保存战斗记录到CSV
        self.save_battle_record_to_csv(episode_num + 1, winner)

        print(f"✅ 第 {episode_num + 1} 场对战结束")
        print(f"   胜者: {winner}")
        print(f"   红方存活: {info.get('red_alive', 0)} | 蓝方存活: {info.get('blue_alive', 0)}")
        print(f"   回合步数: {episode_steps}")
        print(f"   对战时长: {episode_duration:.2f}s")
        print(f"   轨迹已保存: {trajectory_path}")

        return battle_result

    def judge_winner(self, info):
        """判断胜负"""
        red_alive = info.get('red_alive', 0)
        blue_alive = info.get('blue_alive', 0)

        if red_alive > blue_alive:
            return 'Red'
        elif blue_alive > red_alive:
            return 'Blue'
        else:
            return 'Draw'

    def run_battle_test(self):
        """运行完整的对战测试"""
        print(f"\n🚀 开始 WAMSA vs 最大隶属度 对战测试 (训练{self.train_episode}回合)")
        print("=" * 80)

        start_time = time.time()

        # 初始化统计
        red_wins = 0
        blue_wins = 0
        draws = 0

        # 运行所有对战
        for episode in range(self.num_episodes):
            battle_result = self.run_single_battle(episode)

            # 更新统计
            if battle_result['winner'] == 'Red':
                red_wins += 1
            elif battle_result['winner'] == 'Blue':
                blue_wins += 1
            else:
                draws += 1

            # 打印阶段性统计
            if (episode + 1) % 5 == 0:  # 改为每5场打印一次
                current_red_rate = red_wins / (episode + 1)
                print(f"\n📊 阶段性统计 (前{episode + 1}场):")
                print(f"   WAMSA胜率: {current_red_rate:.3f} ({red_wins}/{episode + 1})")
                print(f"   最大隶属度胜率: {blue_wins / (episode + 1):.3f} ({blue_wins}/{episode + 1})")
                print(f"   平局率: {draws / (episode + 1):.3f} ({draws}/{episode + 1})")

        # 最终统计
        total_time = time.time() - start_time
        final_red_rate = red_wins / self.num_episodes

        print(f"\n🏆 对战测试完成！")
        print("=" * 80)
        print(f"⏱️  总测试时间: {total_time / 60:.2f} 分钟")
        print(f"🎯 总对战场次: {self.num_episodes}")
        print(f"🔴 WAMSA 胜利: {red_wins} 场 (胜率: {final_red_rate:.3f})")
        print(f"🔵 最大隶属度 胜利: {blue_wins} 场 (胜率: {blue_wins / self.num_episodes:.3f})")
        print(f"⚪ 平局: {draws} 场 (平局率: {draws / self.num_episodes:.3f})")

        return final_red_rate

    def save_results(self):
        """保存测试结果"""
        print(f"\n💾 保存测试结果...")

        # 保存汇总结果
        summary_results = {
            'test_config': {
                'test_type': 'WAMSA vs MaxMembership',
                'num_episodes': self.num_episodes,
                'train_episode': self.train_episode,
                'wamsa_model': self.wamsa_model_path,
                'max_membership_model': self.max_membership_model_path,
                'episode_timeout': self.episode_timeout
            },
            'final_statistics': {
                'red_wins': sum(1 for r in self.battle_results if r['winner'] == 'Red'),
                'blue_wins': sum(1 for r in self.battle_results if r['winner'] == 'Blue'),
                'draws': sum(1 for r in self.battle_results if r['winner'] == 'Draw'),
                'red_win_rate': sum(1 for r in self.battle_results if r['winner'] == 'Red') / self.num_episodes,
                'avg_episode_steps': np.mean([r['steps'] for r in self.battle_results]),
                'avg_episode_duration': np.mean([r['duration'] for r in self.battle_results])
            },
            'trajectory_files': [log['trajectory_file'] for log in self.detailed_logs],
            'timestamp': datetime.now().isoformat()
        }

        # 保存JSON格式汇总
        summary_path = os.path.join(self.save_dir, 'battle_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary_results, f, indent=2)

        # 保存CSV格式详细结果
        results_df = pd.DataFrame(self.battle_results)
        csv_path = os.path.join(self.save_dir, 'battle_results.csv')
        results_df.to_csv(csv_path, index=False)

        print(f"📋 汇总结果已保存: {summary_path}")
        print(f"📊 详细结果已保存: {csv_path}")
        print(f"📝 战斗记录已保存: {self.battle_csv_path}")
        print(f"📁 轨迹文件保存在: {self.trajectory_dir}")

    def plot_results(self):
        """绘制结果可视化"""
        print(f"\n📈 生成结果可视化...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'WAMSA vs 最大隶属度 对战测试结果 (训练{self.train_episode}回合)', fontsize=16, fontweight='bold')

        # 1. 胜率统计饼图
        winners = [r['winner'] for r in self.battle_results]
        win_counts = {
            'WAMSA': winners.count('Red'),
            '最大隶属度': winners.count('Blue'),
            'Draw': winners.count('Draw')
        }

        colors = ['#ff6b6b', '#4ecdc4', '#95a5a6']
        axes[0, 0].pie(win_counts.values(), labels=win_counts.keys(), colors=colors, autopct='%1.1f%%')
        axes[0, 0].set_title('胜负分布')

        # 2. 累积胜率曲线
        episodes = range(1, len(self.battle_results) + 1)
        red_cumulative_wins = []
        cumulative_red_wins = 0

        for i, result in enumerate(self.battle_results):
            if result['winner'] == 'Red':
                cumulative_red_wins += 1
            red_cumulative_wins.append(cumulative_red_wins / (i + 1))

        axes[0, 1].plot(episodes, red_cumulative_wins, 'r-', linewidth=2, label='WAMSA累积胜率')
        axes[0, 1].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50%基准线')
        axes[0, 1].set_title('WAMSA累积胜率变化')
        axes[0, 1].set_xlabel('对战场次')
        axes[0, 1].set_ylabel('累积胜率')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 对战回合步数分布
        steps = [r['steps'] for r in self.battle_results]
        axes[1, 0].hist(steps, bins=20, color='skyblue', alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('对战回合步数分布')
        axes[1, 0].set_xlabel('步数')
        axes[1, 0].set_ylabel('频次')
        axes[1, 0].grid(True, alpha=0.3)

        # 4. 态势值分布
        situation_values = [r['final_situation_value'] for r in self.battle_results]
        axes[1, 1].hist(situation_values, bins=20, color='lightgreen', alpha=0.7, edgecolor='black')
        axes[1, 1].set_title('最终态势值分布')
        axes[1, 1].set_xlabel('态势值')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='中性态势')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图像
        plot_path = os.path.join(self.save_dir, 'battle_results.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')

        plt.show()
        print(f"📊 可视化结果已保存: {plot_path}")

    def plot_single_episode_trajectory(self, episode_num):
        """绘制单个回合的轨迹图"""
        trajectory_filename = f'episode_{episode_num}_trajectory.csv'
        trajectory_path = os.path.join(self.trajectory_dir, trajectory_filename)

        if not os.path.exists(trajectory_path):
            print(f"❌ 轨迹文件不存在: {trajectory_path}")
            return

        # 读取轨迹数据
        df_traj = pd.read_csv(trajectory_path)

        # 使用plot-trajectory_学术风格.py的绘图逻辑
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # 设置颜色和线型
        red_colors = ["firebrick", "darkred"]
        blue_colors = ["navy", "royalblue"]
        red_linestyles = ["solid", "dashed"]
        blue_linestyles = ["solid", "dashed"]
        markers = ['o', 's', '^', 'D']

        agent_ids = df_traj['AgentID'].unique()
        red_index = 0
        blue_index = 0

        for i, agent_id in enumerate(agent_ids):
            agent_data = df_traj[df_traj['AgentID'] == agent_id]
            if agent_data.empty:
                continue

            team = agent_data['Team'].iloc[0]
            if team == "Red":
                color = red_colors[red_index % 2]
                linestyle = red_linestyles[red_index % 2]
                red_index += 1
            elif team == "Blue":
                color = blue_colors[blue_index % 2]
                linestyle = blue_linestyles[blue_index % 2]
                blue_index += 1
            else:
                color = 'black'
                linestyle = 'solid'

            marker = markers[i % len(markers)]

            # 绘制轨迹
            ax.plot(agent_data['X'], agent_data['Y'], agent_data['Z'],
                    color=color, linestyle=linestyle, linewidth=2, alpha=0.7,
                    label=f"{agent_id}")

            # 绘制起点标记
            ax.scatter(agent_data['X'].iloc[0],
                       agent_data['Y'].iloc[0],
                       agent_data['Z'].iloc[0],
                       color=color, marker=marker, s=80)

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'Episode {episode_num} - 3D Flight Trajectories (WAMSA vs MaxMembership)')
        ax.legend(loc='upper right', frameon=False)
        ax.grid(True, alpha=0.3)

        # 保存图像
        plot_path = os.path.join(self.trajectory_dir, f'episode_{episode_num}_trajectory.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()

        print(f"📊 第{episode_num}回合轨迹图已保存: {plot_path}")


def main():
    """主函数"""
    print("🎮 多机态势评估方法对战测试")
    print("🥊 WAMSA vs 最大隶属度 (训练5000回合)")
    print("=" * 80)

    # 设置随机种子
    set_seed(42)

    # 创建测试器
    tester = WAMSAvsMaxMembershipBattleTest(train_episode=5000)

    try:
        # 加载智能体
        tester.load_agents()

        # 创建对战环境
        tester.create_battle_environment()

        # 修改环境以支持双方智能体对战
        tester.modify_environment_for_battle()

        # 运行对战测试
        final_wamsa_win_rate = tester.run_battle_test()

        # 保存结果
        tester.save_results()

        # 绘制结果
        tester.plot_results()

        # 绘制某个回合的轨迹图示例
        if len(tester.battle_results) > 0:
            print(f"\n🎨 绘制第1回合轨迹图示例...")
            tester.plot_single_episode_trajectory(1)

        # 最终结论
        print(f"\n🎯 测试结论:")
        if final_wamsa_win_rate > 0.6:
            print(f"🏆 WAMSA方法显著优于最大隶属度方法 (胜率: {final_wamsa_win_rate:.3f})")
        elif final_wamsa_win_rate < 0.4:
            print(f"🏆 最大隶属度方法显著优于WAMSA方法 (WAMSA胜率: {final_wamsa_win_rate:.3f})")
        else:
            print(f"⚖️  两种方法表现相当 (WAMSA胜率: {final_wamsa_win_rate:.3f})")

    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        raise

    finally:
        # 关闭环境
        if hasattr(tester, 'env'):
            tester.env.close()
        print("🔚 测试环境已关闭")


if __name__ == "__main__":
    main()