import csv

import gym
import numpy as np
import argparse
from model import DDQN
from utils import plot_learning_curve, create_directory
from DDQNAirEnv_eval import AirCombat

parser = argparse.ArgumentParser()
parser.add_argument('--max_episodes', type=int, default=5000)
parser.add_argument('--ckpt_dir', type=str, default='./checkpoints/DDQN/')
parser.add_argument('--reward_path', type=str, default='./output_images/avg_reward.png')
parser.add_argument('--epsilon_path', type=str, default='./output_images/epsilon.png')

args = parser.parse_args()


def main():
    env = AirCombat()
    agent = DDQN(alpha=0.0003, state_dim=env.state_dim, action_dim=env.action_dim,
                 fc1_dim=256, fc2_dim=256, ckpt_dir=args.ckpt_dir, gamma=0.99, tau=0.005, epsilon=1.0,
                 eps_end=0.05, eps_dec=5e-4, max_size=1000000, batch_size=256)
    create_directory(args.ckpt_dir, sub_dirs=['Q_eval', 'Q_target'])
    total_rewards, avg_rewards, eps_history = [], [], []
    file_name = 'train1.csv'
    for episode in range(args.max_episodes):
        total_reward = 0
        done = False
        observation = env.reset()
        info = None
        while not done:
            action = agent.choose_action(observation, isTrain=True)
            observation_, reward, done, info = env.step(action)
            agent.remember(observation, action, reward / 10, observation_, done)
            agent.learn()
            total_reward += reward
            observation = observation_

        total_rewards.append(total_reward)
        avg_reward = np.mean(total_rewards[-50:])
        avg_rewards.append(avg_reward)
        eps_history.append(agent.epsilon)
        print('EP:{} reward:{} avg_reward:{} epsilon:{} winner:{} step:{} a_z:{} e_z{}'.
              format(episode + 1, total_reward, avg_reward, agent.epsilon, info, env.episode_step, env.agent.z,
                     env.enemy.z))
        record = [
            (episode, total_reward, avg_reward, agent.epsilon, info, env.episode_step, env.agent.z, env.enemy.z)]
        with open(file_name, 'a') as file_obj:
            writer = csv.writer(file_obj)
            # 2:写表头
            # 3:遍历列表，将每一行的数据写入csv
            for s in record:
                writer.writerow(s)
        env.render(episode)
        if (episode + 1) % 50 == 0:
            agent.save_models(episode + 1)

    episodes = [i for i in range(args.max_episodes)]
    plot_learning_curve(episodes, avg_rewards, 'Reward', 'reward', args.reward_path)
    plot_learning_curve(episodes, eps_history, 'Epsilon', 'epsilon', args.epsilon_path)


if __name__ == '__main__':
    main()
