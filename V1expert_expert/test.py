from V1expert_expert.expert_vs_expertV1 import AirCombat
import csv


env = AirCombat()
with open('../expert_expert/output.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['i', 'Done', 'Info'])  # 写入表头
    for i in range(30):
        env.reset()
        done = False
        while not done:
            observation, done, info = env.step()
            if done:
                print(i, done, info)
                env.render(i,info)
                writer.writerow([i, done, info])

# for i in range(10):
#     env.reset()
#     done = False
#     while not done:
#         observation, done, info = env.step()
#         if done:
#             print(observation, done, info)
#
#     env.render(i)