import os
import random
import numpy as np
from datetime import datetime
from scipy.stats import pearsonr
from RLandMissileV2.Aircombat import AirCombat  # 依赖原AirCombat环境（需确保蓝方专家动作已优化）

CAPTURE_DIST = 3000  # 攻击距离（m）
CAPTURE_ANGLE = np.pi / 12  # 攻击角（15度，rad）

# ========== 日志工具（保留原功能，适配红蓝专家对战） ==========
def log_weights_to_file(weights, episode, stage, winner=None, total_reward=None, avg_pred_error=None, file_path="weight_logs.txt"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(file_path, "a") as f:
        f.write(f"[{timestamp}] 阶段{stage} - Episode {episode}:\n")
        if winner is not None:
            f.write(f"  获胜方: {winner} (red=红方专家, blue=蓝方专家)\n")  # 标注双方均为专家
        if total_reward is not None:
            f.write(f"  红方总奖励: {total_reward:.6f}\n")
        if avg_pred_error is not None:
            f.write(f"  平均预测误差: {avg_pred_error:.6f}m\n")
        f.write(f"  态势权重值: {weights.round(6)}\n")
        f.write(f"  权重和: {np.sum(weights):.6f}\n")
        f.write("----------------------------------------\n")


# ========== 预测层权重更新（保留原逻辑，用于态势优化） ==========
def update_prediction_weight(W_e, S_seq, r_seq):
    eta = 0.1
    S_seq = np.array(S_seq)
    r_seq = np.array(r_seq)
    rho = []
    for i in range(4):
        if np.std(S_seq[:, i]) < 1e-6:
            rho.append(0)
        else:
            corr, _ = pearsonr(S_seq[:, i], r_seq)
            rho.append(corr)
    rho = np.array(rho)

    rho_abs_sum = np.sum(np.abs(rho))
    if rho_abs_sum < 1e-6:
        delta_W = np.zeros_like(W_e)
    else:
        delta_W = eta * (rho / rho_abs_sum)

    W_e_new = W_e + delta_W
    W_e_new = W_e_new / np.sum(W_e_new)
    W_e_new = np.clip(W_e_new, a_min=1e-8, a_max=1 - 1e-8)
    W_e_new = W_e_new / np.sum(W_e_new)
    return W_e_new


# ========== 红蓝专家对战胜率评估（新增：统计双方专家胜率） ==========
def evaluate_expert_win_rate(env, num_test=10):
    red_win_count = 0
    blue_win_count = 0
    draw_count = 0
    for _ in range(num_test):
        scenario = random.choice(["equal", "advantage", "disadvantage"])
        s = env.reset(scenario)
        done = False
        while not done:
            # 红方专家动作（新增红方专家逻辑）
            red_action = _red_expert_action(env)
            # 执行红方动作后，直接获取蓝方专家动作（复用AirCombat内置的_blue_expert_action）
            s, r, done, winner = env.step(red_action)
        # 统计结果
        if winner == "agent":
            red_win_count += 1
        elif winner == "enemy":
            blue_win_count += 1
        else:
            draw_count += 1
    return {
        "red_win_rate": red_win_count / num_test,
        "blue_win_rate": blue_win_count / num_test,
        "draw_rate": draw_count / num_test
    }


# ========== 红方专家动作逻辑（新增，与蓝方分层策略对齐） ==========
def _red_expert_action(env):
    """红方专家动作（强化主动接近敌方，优先缩短距离）"""
    red = env.agent  # 红方战机实例
    blue = env.enemy  # 蓝方战机实例

    # 1. 基础安全检查（最高优先级，不修改）
    # 防坠机：高度越低，爬升越激进
    if red.z < 300:
        climb_overload = np.clip(3 - (red.z / 100), 1.5, 3)
        return [0, climb_overload, 0]
    # 速度边界修正
    if red.velocity < VELOCITY_MIN + 50:
        return [2, 0, 0]  # 加速至安全速度
    if red.velocity > VELOCITY_MAX - 50:
        return [-1, 0, 0]  # 减速至安全速度

    # 核心变量：计算敌我相对位置与距离
    d_rb = env.distance(red, blue)  # 敌我距离
    dx = blue.x - red.x  # x方向相对位移（蓝方-红方）
    dy = blue.y - red.y  # y方向相对位移（蓝方-红方）
    dir_angle = np.arctan2(dx, dy)  # 敌方相对于红方的方向角（弧度）
    angle_diff = dir_angle - red.fai_v  # 红方当前航向与目标方向的夹角
    angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi  # 归一化到[-π, π]

    # 2. 防御场景（被锁定时仍优先规避，保留安全性）
    theta_br = env.target_angle(blue, red)  # 蓝方对红方的攻击角（越小越危险）
    red_situation = np.dot(env.W_e, env.evaluate_situation(red, blue))  # 红方态势值
    if theta_br <= np.pi/6 and d_rb <= 4000 and red_situation < 0.4:
        evade_strategies = [
            [0, 0, np.pi/12],   # 右转向规避
            [0, 0, -np.pi/12],  # 左转向规避
            [0, 1, np.pi/18],   # 爬升+小转向
            [0, -1, np.pi/18]   # 俯冲+小转向
        ]
        return random.choice(evade_strategies)

    # 3. 攻击场景（强化接近与瞄准逻辑）
    theta_rb = env.target_angle(red, blue)  # 红方对蓝方的攻击角
    # 3.1 已锁定目标（进入攻击范围）：保持瞄准，小幅加速缩短距离
    if theta_rb <= CAPTURE_ANGLE and d_rb <= CAPTURE_DIST:
        return [1, 0.5, 0]  # 小幅加速+微调高度，保持锁定并接近
    # 3.2 接近攻击范围（1.5倍攻击距离内）：修正方向+加速接近
    elif d_rb <= CAPTURE_DIST * 1.5:
        # 若航向偏离目标方向>5度，优先修正方向
        if abs(angle_diff) > np.pi/36:  # 5度
            turn_dir = 1 if angle_diff > 0 else -1  # 向目标方向转向
            return [1, 0, turn_dir * np.pi/18]  # 加速+10度转向修正
        else:  # 航向基本对准，直接加速接近
            return [2, 0, 0]

    # 4. 远距离场景（超出1.5倍攻击距离）：主动向敌方飞行
    else:
        # 4.1 若航向偏离目标方向>10度，优先大幅转向对准目标
        if abs(angle_diff) > np.pi/18:  # 10度
            turn_dir = 1 if angle_diff > 0 else -1
            return [1, 0, turn_dir * np.pi/12]  # 小幅加速+15度转向（快速对准）
        # 4.2 航向对准目标后，全力加速接近
        else:
            return [2, 0, 0]  # 最大允许加速（CONTROL1_MAX=3，此处用2避免频繁触发速度上限）


# ========== 红蓝专家对战主流程（核心修改：移除DDPG，替换为双专家逻辑） ==========
def expert_vs_expert_training():
    # 1. 环境初始化（复用AirCombat，需确保内置VELOCITY_MIN等常量可访问）
    env = AirCombat()
    # 物理常量（若AirCombat类中未定义为类属性，需手动补充）
    global VELOCITY_MIN, VELOCITY_MAX
    VELOCITY_MIN = 260
    VELOCITY_MAX = 600

    # 2. 训练参数
    total_episodes = 1000  # 双专家对战无需大量迭代，减少总轮次


    # 初始化日志（标注双专家对战）
    with open("weight_logs.txt", "w") as f:
        f.write(f"红蓝专家对战日志开始于: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("日志说明：红方、蓝方均采用分层专家策略，记录获胜方、红方奖励、预测误差、态势权重\n")
        f.write("========================================================\n")

    # -------------------------- 阶段：双专家对战+态势权重优化 --------------------------
    print("=" * 50)
    print("开始红蓝专家对战（双方均采用分层专家策略）")
    print("=" * 50)

    for episode in range(total_episodes):
        # 随机场景初始化
        scenario = random.choice(["equal", "advantage", "disadvantage"])
        s = env.reset(scenario)
        done = False
        total_reward = 0  # 红方总奖励
        S_seq = []        # 态势序列（用于更新权重）
        r_seq = []        # 奖励序列（用于更新权重）

        # 单轮对战循环
        while not done:
            # 红方执行专家动作
            red_action = _red_expert_action(env)
            # 环境步进：自动执行蓝方专家动作（AirCombat.step中已实现_blue_expert_action）
            s_next, r, done, winner = env.step(red_action)

            s = s_next

        # 绘制每轮轨迹（保留可视化）
        env.render(episode + 1)


        # 每轮记录日志（双专家无Actor/Critic损失，仅记录核心信息）
        if (episode + 1) % 1 == 0:
            log_weights_to_file(
                weights=env.W_e,
                episode=episode + 1,
                stage=1,
                winner=winner,
                total_reward=total_reward
            )

    # 训练结束：最终评估与日志
    final_win_stats = evaluate_expert_win_rate(env, num_test=20)
    final_avg_error = np.mean([env.get_prediction_error() for _ in range(10)])
    print("\n" + "=" * 50)
    print("红蓝专家对战训练完成！最终统计：")
    print(f"红方胜率: {final_win_stats['red_win_rate']:4.1%}")
    print(f"蓝方胜率: {final_win_stats['blue_win_rate']:4.1%}")
    print(f"平局率: {final_win_stats['draw_rate']:4.1%}")
    print(f"最终预测误差: {final_avg_error:6.2f}m")
    print("=" * 50)

    # 记录最终日志
    log_weights_to_file(
        weights=env.W_e,
        episode=total_episodes,
        stage=1,
        winner="训练结束",
        total_reward=total_reward,
        avg_pred_error=final_avg_error
    )


if __name__ == "__main__":
    # 创建必要目录
    os.makedirs("models", exist_ok=True)
    os.makedirs("trajectory", exist_ok=True)
    # 启动红蓝专家对战
    expert_vs_expert_training()