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
    def __init__(self):
        # 测试配置
        self.num_episodes = 500  # 快速验证，
        self.episode_timeout = 1000  # 每回合最大步数

        # 模型路径
        self.wamsa_model_path = "trained_models/WAMSA/checkpoint_episode_1000.pth"
        self.max_membership_model_path = "trained_models/MaxMembership/checkpoint_episode_1000.pth"

        # 设备配置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 使用设备: {self.device}")

        # 创建保存目录
        self.save_dir = "battle_test_results/WAMSA_vs_MaxMembership"
        os.makedirs(self.save_dir, exist_ok=True)

        # 测试记录
        self.battle_results = []
        self.detailed_logs = []

        # 初始化战斗记录CSV文件
        self.battle_csv_path = os.path.join(self.save_dir, 'WAMSA_vs_MaxMembership_battle_records.csv')
        self.init_battle_csv()

        print("✅ 对战测试器初始化完成")
        print(f"🥊 WAMSA vs 最大隶属度 (Max Membership)")
        print(f"🎯 快速测试回合数: {self.num_episodes}")

    def init_battle_csv(self):
        """初始化战斗记录CSV文件"""
        with open(self.battle_csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Episode_ID', 'Agent_Strategy', 'Enemy_Strategy', 'Battle_Result'])
        print(f"📝 战斗记录CSV文件初始化: {self.battle_csv_path}")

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
        print("\n📁 加载训练好的模型...")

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
            'situation_values': []
        }

        while True:
            # 红方选择动作
            red_actions = self.red_agent.act(red_observations, training=False)

            # 环境步进（内部会自动处理蓝方动作）
            next_red_observations, red_rewards, done, info = self.env.step(red_actions)

            # 记录步骤信息
            episode_log['steps'].append(episode_steps)
            episode_log['red_actions'].append(red_actions.copy())
            episode_log['red_rewards'].append(red_rewards.copy())
            episode_log['situation_values'].append(info.get('situation_value', 0.5))

            # 更新状态
            red_observations = next_red_observations
            episode_steps += 1

            # 检查结束条件
            if done or episode_steps >= self.episode_timeout:
                break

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

        return battle_result

    def judge_winner(self, info):
        """判断胜负"""
        red_alive = info.get('red_alive', 0)
        blue_alive = info.get('blue_alive', 0)

        if red_alive >= 1:
            return 'Red'
        elif red_alive == 0:
            return 'Blue'
        else:
            return 'Draw'

    def run_battle_test(self):
        """运行完整的对战测试"""
        print(f"\n🚀 开始 WAMSA vs 最大隶属度 快速对战测试")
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

            # 实时显示当前统计
            current_red_rate = red_wins / (episode + 1)
            print(f"   当前WAMSA胜率: {current_red_rate:.3f} ({red_wins}/{episode + 1})")

        # 最终统计
        total_time = time.time() - start_time
        final_red_rate = red_wins / self.num_episodes

        print(f"\n🏆 快速对战测试完成！")
        print("=" * 80)
        print(f"⏱️  总测试时间: {total_time:.2f} 秒")
        print(f"🎯 总对战场次: {self.num_episodes}")
        print(f"🔴 WAMSA 胜利: {red_wins} 场 (胜率: {final_red_rate:.3f})")
        print(f"🔵 最大隶属度 胜利: {blue_wins} 场 (胜率: {blue_wins / self.num_episodes:.3f})")
        print(f"⚪ 平局: {draws} 场 (平局率: {draws / self.num_episodes:.3f})")

        # 快速结论
        if final_red_rate >= 0.8:
            print(f"\n🎉 初步结论: WAMSA方法明显优于最大隶属度方法！")
        elif final_red_rate <= 0.2:
            print(f"\n🎉 初步结论: 最大隶属度方法明显优于WAMSA方法！")
        elif final_red_rate >= 0.6:
            print(f"\n📊 初步结论: WAMSA方法略优于最大隶属度方法")
        elif final_red_rate <= 0.4:
            print(f"\n📊 初步结论: 最大隶属度方法略优于WAMSA方法")
        else:
            print(f"\n⚖️  初步结论: 两种方法表现相当，建议增加测试回合数")

        return final_red_rate

    def save_results(self):
        """保存测试结果"""
        print(f"\n💾 保存测试结果...")

        # 保存汇总结果
        summary_results = {
            'test_config': {
                'test_type': 'WAMSA vs MaxMembership',
                'num_episodes': self.num_episodes,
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
            'detailed_results': self.battle_results,
            'timestamp': datetime.now().isoformat()
        }

        # 保存JSON格式汇总
        summary_path = os.path.join(self.save_dir, 'quick_battle_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary_results, f, indent=2)

        # 保存CSV格式详细结果
        results_df = pd.DataFrame(self.battle_results)
        csv_path = os.path.join(self.save_dir, 'quick_battle_results.csv')
        results_df.to_csv(csv_path, index=False)

        print(f"📋 汇总结果已保存: {summary_path}")
        print(f"📊 详细结果已保存: {csv_path}")
        print(f"📝 战斗记录已保存: {self.battle_csv_path}")

    def plot_quick_results(self):
        """绘制快速测试结果可视化"""
        print(f"\n📈 生成快速测试结果可视化...")

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('WAMSA vs 最大隶属度 - 快速对战测试结果', fontsize=16, fontweight='bold')

        # 1. 胜负统计条形图
        winners = [r['winner'] for r in self.battle_results]
        win_counts = {
            'WAMSA': winners.count('Red'),
            '最大隶属度': winners.count('Blue'),
            'Draw': winners.count('Draw')
        }

        colors = ['#ff6b6b', '#4ecdc4', '#95a5a6']
        bars = axes[0].bar(win_counts.keys(), win_counts.values(), color=colors)
        axes[0].set_title('胜负统计')
        axes[0].set_ylabel('胜利场次')

        # 在条形图上添加数值标签
        for bar, count in zip(bars, win_counts.values()):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2., height + 0.05,
                         f'{count}', ha='center', va='bottom', fontweight='bold')

        # 2. 逐场胜负结果
        episodes = range(1, len(self.battle_results) + 1)
        results = []
        for r in self.battle_results:
            if r['winner'] == 'Red':
                results.append(1)  # WAMSA胜
            elif r['winner'] == 'Blue':
                results.append(-1)  # 最大隶属度胜
            else:
                results.append(0)  # 平局

        colors_line = ['red' if r == 1 else 'blue' if r == -1 else 'gray' for r in results]
        axes[1].scatter(episodes, results, c=colors_line, s=100, alpha=0.7)
        axes[1].set_title('逐场对战结果')
        axes[1].set_xlabel('对战场次')
        axes[1].set_ylabel('胜负结果')
        axes[1].set_yticks([-1, 0, 1])
        axes[1].set_yticklabels(['最大隶属度胜', '平局', 'WAMSA胜'])
        axes[1].grid(True, alpha=0.3)
        axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)

        # 3. 累积胜率变化
        cumulative_wins = []
        red_wins = 0
        for i, result in enumerate(self.battle_results):
            if result['winner'] == 'Red':
                red_wins += 1
            cumulative_wins.append(red_wins / (i + 1))

        axes[2].plot(episodes, cumulative_wins, 'r-', linewidth=3, marker='o', markersize=8, label='WAMSA累积胜率')
        axes[2].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='50%基准线')
        axes[2].set_title('WAMSA累积胜率变化')
        axes[2].set_xlabel('对战场次')
        axes[2].set_ylabel('累积胜率')
        axes[2].set_ylim(0, 1)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图像
        plot_path = os.path.join(self.save_dir, 'quick_battle_results.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')

        plt.show()
        print(f"📊 可视化结果已保存: {plot_path}")


def main():
    """主函数"""
    print("🎮 多机态势评估方法快速对战测试")
    print("🥊 WAMSA vs 最大隶属度 (Max Membership)")
    print("⚡ 快速验证模式 - 仅5回合对战")
    print("=" * 80)

    # 设置随机种子
    set_seed(42)

    # 创建测试器
    tester = WAMSAvsMaxMembershipBattleTest()

    try:
        # 加载智能体
        tester.load_agents()

        # 创建对战环境
        tester.create_battle_environment()

        # 修改环境以支持双方智能体对战
        tester.modify_environment_for_battle()

        # 运行快速对战测试
        final_wamsa_win_rate = tester.run_battle_test()

        # 保存结果
        tester.save_results()

        # 绘制结果
        tester.plot_quick_results()

        # 给出建议
        print(f"\n💡 建议:")
        if abs(final_wamsa_win_rate - 0.5) < 0.2:
            print(f"   📊 当前5回合结果差异不明显，建议增加到20-50回合获得更可靠的统计结果")
        else:
            print(f"   ✅ 5回合测试已显示明显差异，可以得出初步结论")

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