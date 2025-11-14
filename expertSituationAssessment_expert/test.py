from expertSituationAssessment_expert import AirCombat
import csv


env = AirCombat()
with open('output.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['i', 'Done', 'Info'])  # 写入表头
    for i in range(2):
        env.reset()
        done = False
        while not done:
            observation, done, info = env.step()
            if done:
                print(i, done, info)
                writer.writerow([i, done, info])

        env.resave_history()
        env.render(i)

