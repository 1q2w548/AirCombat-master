import os
from scipy.stats import pearsonr
import numpy as np
import random
from datetime import datetime

from RLandDAODAN.Aircombat import AirCombat
from RLandDAODAN.DDPG import DDPG


def log_weights_to_file(weights, episode, stage, winner=None, total_reward=None, actor_loss=None, critic_loss=None,
                        avg_pred_error=None, file_path="weight_logs.txt"):
    """
    扩展日志功能：新增预测误差（avg_pred_error）记录
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(file_path, "a") as f:
        f.write(f"[{timestamp}] 阶段{stage} -  Episode {episode}:\n")
        # 获胜方记录
        if winner is not None:
            f.write(f"  获胜方: {winner} (agent=红方, enemy=蓝方)\n")
        # 总奖励记录
        if total_reward is not None:
            f.write(f"  本轮总奖励: {total_reward:.6f}\n")
        # 损失记录
        if actor_loss is not None and critic_loss is not None:
            f.write(f"  Actor Loss: {actor_loss:.6f} | Critic Loss: {critic_loss:.6f}\n")
        # 新增：预测误差记录（阶段1/3有，阶段2无）
        if avg_pred_error is not None:
            f.write(f"  平均预测误差: {avg_pred_error:.6f}m\n")
        # 权重信息
        f.write(f"  权重值: {weights.round(6)}\n")
        f.write(f"  权重和: {np.sum(weights):.6f}\n")
        f.write("----------------------------------------\n")


def update_prediction_weight(W_e, S_seq, r_seq):
    """更新预测层权重（双向反馈：基于态势-奖励相关性）"""
    eta = 0.1  # 权重学习率
    S_seq = np.array(S_seq)
    r_seq = np.array(r_seq)

    # 计算各态势维度与奖励的皮尔逊相关系数
    rho = []
    for i in range(4):
        if np.std(S_seq[:, i]) < 1e-6:
            rho.append(0)
        else:
            corr, _ = pearsonr(S_seq[:, i], r_seq)
            rho.append(corr)
    rho = np.array(rho)

    # 归一化相关系数，计算权重更新量
    rho_abs_sum = np.sum(np.abs(rho))
    if rho_abs_sum < 1e-6:
        delta_W = np.zeros_like(W_e)
    else:
        delta_W = eta * (rho / rho_abs_sum)

    # 更新并归一化权重（含0-1约束）
    W_e_new = W_e + delta_W
    W_e_new = W_e_new / np.sum(W_e_new)  # 第一次归一化
    W_e_new = np.clip(W_e_new, a_min=1e-8, a_max=1 - 1e-8)  # 截断到(0,1)
    W_e_new = W_e_new / np.sum(W_e_new)  # 第二次归一化
    return W_e_new


def evaluate_win_rate(env, agent, num_test=10):
    """评估红方胜率"""
    win_count = 0
    for _ in range(num_test):
        scenario = random.choice(["equal", "advantage", "disadvantage"])
        s = env.reset(scenario)
        done = False
        while not done:
            a = agent.select_action(s, explore_noise=0)
            s, _, done, winner = env.step(a)
        if winner == "agent":
            win_count += 1
    return win_count / num_test


def joint_training():
    """联合优化训练主流程（新增每轮状态记录）"""
    # 1. 环境与智能体初始化
    env = AirCombat()
    state_dim = 6  # [z_r, v_diff, d_rb, theta_rb, theta_br, S_pred]
    action_dim = 3  # [Δv, Δγ, Δψ]
    action_bound = np.array([3.0, 3.0, np.pi / 12])
    ddpg_agent = DDPG(state_dim, action_dim, action_bound)

    # 2. 训练参数
    total_episodes = 5000
    log_interval = 5
    save_interval = 50
    weight_log_interval = 1  # 权重日志间隔（每轮记录1次）
    best_win_rate = 0.0
    S_seq_all = []
    r_seq_all = []

    # 初始化日志文件（添加表头说明，标注新增字段）
    with open("weight_logs.txt", "w") as f:
        f.write(f"权重日志开始于: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("日志说明：每轮记录获胜方、总奖励、损失、平均预测误差（阶段1/3）、当前胜率（阶段2/3）、权重\n")
        f.write("========================================================\n")

    # # -------------------------- 阶段1：预测层预训练（新增预测误差记录） --------------------------
    # print("=" * 50)
    # print("开始阶段1：预测层预训练（固定决策层为专家算法）")
    # print("=" * 50)
    # for episode in range(1000):
    #     scenario = random.choice(["equal", "advantage", "disadvantage"])
    #     s = env.reset(scenario)
    #     done = False
    #     S_seq = []
    #     r_seq = []
    #     total_reward = 0
    #     while not done:
    #         a = env._blue_expert_action()
    #         s_next, r, done, winner = env.step(a)
    #         S = env.evaluate_situation(env.enemy, env.agent)
    #         S_seq.append(S)
    #         r_seq.append(r)
    #         total_reward += r
    #         s = s_next
    #
    #     if (episode + 1) % 1 == 0:
    #         env.render(episode + 1)
    #
    #     # 每10轮更新权重
    #     if (episode + 1) % 10 == 0:
    #         env.W_e = update_prediction_weight(env.W_e, S_seq, r_seq)
    #         S_seq_all.extend(S_seq)
    #         r_seq_all.extend(r_seq)
    #     # 每1轮记录日志：阶段1需传入【预测误差】，无胜率（无决策层训练）
    #     if (episode + 1) % weight_log_interval == 0:
    #         # 计算当前轮次的平均预测误差（与控制台日志逻辑一致）
    #         current_avg_error = np.mean([env.get_prediction_error() for _ in range(10)])
    #         log_weights_to_file(
    #             weights=env.W_e,
    #             episode=episode + 1,
    #             stage=1,
    #             winner=winner,
    #             total_reward=total_reward,
    #             avg_pred_error=current_avg_error  # 阶段1新增：传入预测误差
    #         )
    #     # 每10轮输出控制台日志
    #     if (episode + 1) % log_interval == 0:
    #         avg_error = np.mean([env.get_prediction_error() for _ in range(10)])
    #         print(f"阶段1 Episode {episode + 1:4d} | 预测误差: {avg_error:6.2f}m | 总奖励: {total_reward:6.2f} | 获胜方: {winner}")
    #         if avg_error <= 71:
    #             print("阶段1目标达成，进入阶段2！")
    #             # 目标达成时补充记录日志，含预测误差
    #             final_avg_error = np.mean([env.get_prediction_error() for _ in range(10)])
    #             log_weights_to_file(env.W_e, episode + 1, 1, winner, total_reward, avg_pred_error=final_avg_error)
    #             break

    # -------------------------- 阶段2：决策层预训练（新增胜率记录） --------------------------
    print("\n" + "=" * 50)
    print("开始阶段2：决策层预训练（固定预测层权重）")
    print("=" * 50)
    fixed_W_e = env.W_e.copy()
    # 阶段2初始化日志：无预测误差（不训练预测层），胜率初始设为0
    log_weights_to_file(fixed_W_e, 0, 2, winner="初始化", total_reward=0, avg_pred_error=None)

    # pretrained_model_path = "models/ddpg_best_ep149.pth"
    # ddpg_agent.load_model(pretrained_model_path)

    # 新增：探索噪声衰减逻辑
    initial_noise_stage2 = 0.1  # 初始噪声
    final_noise_stage2 = 0.01  # 最终噪声
    noise_decay_stage2 = 1 / 1500  # 衰减速率（1500轮衰减到最终值）
    for episode in range(2000):
        scenario = random.choice(["equal", "advantage", "disadvantage"])
        s = env.reset(scenario)
        done = False
        total_reward = 0
        episode_actor_loss = []
        episode_critic_loss = []

        while not done:
            current_noise = max(
                initial_noise_stage2 - (initial_noise_stage2 - final_noise_stage2) * episode * noise_decay_stage2,
                final_noise_stage2)
            # 用衰减噪声选动作（替换原固定0.1）
            a = ddpg_agent.select_action(s, explore_noise=current_noise)
            s_next, r, done, winner = env.step(a)
            ddpg_agent.store_experience(s, a, r, s_next, done)
            loss = ddpg_agent.update()  # 假设返回 (actor_loss, critic_loss)
            if loss is not None:
                episode_actor_loss.append(loss[0])
                episode_critic_loss.append(loss[1])
            total_reward += r
            s = s_next

        if (episode + 1) % 1 == 0:
            env.render(episode + 1)

        # 计算本轮平均损失
        avg_actor_loss = np.mean(episode_actor_loss) if episode_actor_loss else None
        avg_critic_loss = np.mean(episode_critic_loss) if episode_critic_loss else None

        # 每1轮记录日志：阶段2无预测误差（预测层固定）
        if (episode + 1) % weight_log_interval == 0:
            log_weights_to_file(
                weights=fixed_W_e,
                episode=episode + 1,
                stage=2,
                winner=winner,
                total_reward=total_reward,
                actor_loss=avg_actor_loss,
                critic_loss=avg_critic_loss,
                avg_pred_error=None  # 阶段2无预测误差，设为None
            )

        if (episode + 1) % 50 == 0:
            ddpg_agent.save_model(f"models/ddpg_best_ep{episode + 1}.pth")
        # 每5轮输出控制台日志
        if (episode + 1) % 200 == 0:
            win_rate = evaluate_win_rate(env, ddpg_agent)
            print(
                f"阶段2 Episode {episode + 1:4d} | 总奖励: {total_reward:6.2f} | 胜率: {win_rate:4.1%} | 获胜方: {winner} | Actor Loss: {avg_actor_loss:.4f} | Critic Loss: {avg_critic_loss:.4f}")
            if win_rate >= 0.7:
                print("阶段2目标达成，进入阶段3！")
                ddpg_agent.save_model("models/ddpg_pretrained.pth")
                # 目标达成时补充记录日志，含胜率
                log_weights_to_file(fixed_W_e, episode + 1, 2, winner, total_reward, avg_actor_loss, avg_critic_loss,
                                    avg_pred_error=None)
                break

    # -------------------------- 阶段3：联合优化训练（修改后） --------------------------
    print("\n" + "=" * 50)
    print("开始阶段3：联合优化训练（双向反馈）")
    print("=" * 50)
    env.W_e = fixed_W_e.copy()
    # 新增1：阶段3探索噪声衰减逻辑（和阶段2统一策略）
    initial_noise_stage3 = 0.05  # 阶段3初始噪声（低于阶段2）
    final_noise_stage3 = 0.005  # 阶段3最终噪声（更低，减少后期干扰）
    noise_decay_stage3 = 1 / 3000  # 衰减更慢，保留一定探索性
    # 阶段3初始化日志：预测误差初始计算，胜率初始设为0
    init_avg_error = np.mean([env.get_prediction_error() for _ in range(10)])
    log_weights_to_file(env.W_e, 0, 3, winner="初始化", total_reward=0, avg_pred_error=init_avg_error)

    for episode in range(5000):
        # 新增2：场景加权采样（多采劣势场景，提升泛化性）
        scenario_weights = [0.3, 0.3, 0.4]  # equal:30% | advantage:30% | disadvantage:40%
        scenario = np.random.choice(["equal", "advantage", "disadvantage"], p=scenario_weights)

        s = env.reset(scenario)
        done = False
        total_reward = 0
        S_seq = []
        r_seq = []
        episode_actor_loss = []
        episode_critic_loss = []

        while not done:
            # 新增3：计算当前衰减噪声（替换原固定0.05）
            current_noise = max(
                initial_noise_stage3 - (initial_noise_stage3 - final_noise_stage3) * episode * noise_decay_stage3,
                final_noise_stage3
            )
            a = ddpg_agent.select_action(s, explore_noise=current_noise)
            s_next, r, done, winner = env.step(a)
            ddpg_agent.store_experience(s, a, r, s_next, done)

            # 核心修改1：处理update返回None的情况，避免解包报错
            update_result = ddpg_agent.update()
            if update_result is not None:  # 只有返回有效损失时才记录
                actor_loss, critic_loss = update_result
                episode_actor_loss.append(actor_loss)
                episode_critic_loss.append(critic_loss)

            S = env.evaluate_situation(env.enemy, env.agent)
            S_seq.append(S)
            r_seq.append(r)
            total_reward += r
            s = s_next

        # 核心修改2：平均损失计算加空值判断（避免空列表报错）
        avg_actor_loss = np.mean(episode_actor_loss) if episode_actor_loss else None
        avg_critic_loss = np.mean(episode_critic_loss) if episode_critic_loss else None
        current_avg_error = np.mean([env.get_prediction_error() for _ in range(10)])

        # 每10轮更新预测层权重
        if (episode + 1) % 10 == 0:
            env.W_e = update_prediction_weight(env.W_e, S_seq, r_seq)

        # 每轮记录日志：阶段3需传入【预测误差】
        if (episode + 1) % weight_log_interval == 0:
            log_weights_to_file(
                weights=env.W_e,
                episode=episode + 1,
                stage=3,
                winner=winner,
                total_reward=total_reward,
                actor_loss=avg_actor_loss,
                critic_loss=avg_critic_loss,
                avg_pred_error=current_avg_error  # 阶段3新增：预测误差
            )

        # 绘制轨迹
        if (episode + 1) % 1 == 0:
            env.render(episode + 1)

        # 每10轮输出控制台日志与评估
        if (episode + 1) % log_interval == 0:
            win_rate = evaluate_win_rate(env, ddpg_agent)
            avg_error = np.mean([env.get_prediction_error() for _ in range(10)])
            print(
                f"阶段3 Episode {episode + 1:4d} | 总奖励: {total_reward:6.2f} | 胜率: {win_rate:4.1%} | 预测误差: {avg_error:6.2f}m | 获胜方: {winner} | Actor Loss: {avg_actor_loss:.4f} | Critic Loss: {avg_critic_loss:.4f}")

            # 保存最优模型（日志同步记录，含预测误差和胜率）
            if win_rate > best_win_rate:
                best_win_rate = win_rate
                ddpg_agent.save_model(f"models/ddpg_best_ep{episode + 1}.pth")
                np.save(f"models/best_W_e_ep{episode + 1}.npy", env.W_e)
                print(f"最优模型保存！当前最佳胜率: {best_win_rate:4.1%}")
                log_weights_to_file(env.W_e, episode + 1, 3, winner, total_reward, avg_actor_loss, avg_critic_loss,
                                    avg_pred_error=avg_error)

            # 早停条件
            if best_win_rate >= 0.85:
                print("联合优化目标达成，训练结束！")
                log_weights_to_file(env.W_e, episode + 1, 3, winner, total_reward, avg_actor_loss, avg_critic_loss,
                                    avg_pred_error=avg_error)
                return

        # 保存定期模型
        if (episode + 1) % save_interval == 0:
            ddpg_agent.save_model(f"models/ddpg_checkpoint_ep{episode + 1}.pth")
            np.save(f"models/W_e_checkpoint_ep{episode + 1}.npy", env.W_e)

    print("联合优化训练完成！")
    # # 训练结束时记录最终日志，含预测误差和胜率
    # final_avg_error = np.mean([env.get_prediction_error() for _ in range(10)])
    # final_win_rate = evaluate_win_rate(env, ddpg_agent)
    # log_weights_to_file(env.W_e, 5000, 3, winner=winner, total_reward=total_reward,
    #                     actor_loss=avg_actor_loss, critic_loss=avg_critic_loss,
    #                     avg_pred_error=final_avg_error)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("trajectory", exist_ok=True)
    joint_training()