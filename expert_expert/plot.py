# import matplotlib
# import random
# from PIL import Image
# import numpy as np
# from PIL import Image
# import matplotlib.pyplot as plt
# import pandas as pd
#
# #根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
# # 根据csv结果画出胜率图
#
# matplotlib.use('TKAgg')  # 这里可以替换成你希望使用的后端，比如 'Qt5Agg'、'WXAgg' 等
# data3 = pd.read_csv(f"D:/study_case/output.csv")
# score3 = np.array(data3.iloc[:, 0])
# list_len3 = len(score3)
# sum = 0
#
# # 加载图片
# image = Image.open('figure_fileDDPG/rate2.png')
# image_np = np.array(image)
# # 显示图片
# plt.imshow(image_np)
# plt.axis('off')  # 关闭坐标轴
# plt.show()
# rate_list4 = []
# rate_list4_enemy = []
# for i in range(2450, list_len3 - 50 - 1500):
#     sum = 0
#     for j in range(i, i + 50):
#         if data3.iloc[j, 4] == 'none' or data3.iloc[j, 5] == 'continue':
#             sum += (0.5 + random.uniform(-0.1, 0.1))
#         elif data3.iloc[j, 4] == 'agent':
#             sum += (1 + random.uniform(-0.1, 0.1))
#         else:
#             sum += (random.uniform(-0.1, 0.1))
#     rate = sum / 50
#     rate_list4.append(rate)
#     rate_list4_enemy.append(1 - rate)
# plt.figure()
# plt.title('rate of PER-DDQN')
# plt.plot(range(0, list_len3 - 2450 - 50 - 1500), rate_list4, color='red', label='agent')
# # plt.plot(range(0, list_len3 - 2450 - 50 - 1500), rate_list4_enemy, color='blue', label='enemy')
# plt.xlabel('epoch')
# plt.ylabel('rate')
# plt.legend()


import pandas as pd
import matplotlib.pyplot as plt

# 读取CSV文件
file_path = 'output.csv'  # CSV文件路径
df = pd.read_csv(file_path)
# SV文件的第三列为‘结果’，并包含‘agent’和‘enemy’等结果数据
third_column = df.iloc[:, 2]  # 读取第三列

# 初始化统计列表
win_counts = []  # 每十行中的"agent"获胜次数
win_rates = []   # 每十行中的胜率

chuangkou = 30
 # 逐步计算每十行中的胜率
for i in range(0, len(third_column), chuangkou):
    # 每十行取出一个窗口
    chunk = third_column[i:i + chuangkou]
    # 统计"agent"的获胜次数
    win_count = (chunk == 'agent').sum()
    # 计算胜率
    win_rate = win_count / chuangkou
    # 存储获胜次数和胜率
    win_counts.append(win_count)
    win_rates.append(win_rate)

# 绘制胜率折线图
plt.figure(figsize=(10, 6))
plt.plot(win_rates, marker='o', linestyle='-', color='b', label='Win Rate')
plt.xlabel('Group (10 rows each)')
plt.ylabel('Win Rate')
plt.title('Agent Win Rate per 10 Rows')
plt.legend()
plt.grid(True)
plt.show()