import os
import random
import torch
import numpy as np
from PIL import Image
import time
import pickle
import matplotlib.pyplot as plt
from matplotlib import style
from scipy.integrate import odeint
from mpl_toolkits.mplot3d import Axes3D
import math
import copy
import pandas as pd
import csv
import time
import matplotlib

# 验证攻击角，态势评估是否正确
def evaluate_position(v_1, v_2, angle_agent, angle_enemy, Ep, Et, h_1, h_2, φr):
    Sv12 = (v_1 / (2 * v_2)) * np.e ** (-abs(v_1 - 2 * v_2) / v_1)
    Sv21 = (v_2 / (2 * v_1)) * np.e ** (-abs(v_2 - 2 * v_1) / v_2)
    So12 = (2 * (v_1 / 600) * np.e ** (-abs(angle_agent) / (φr / 2))) if -30 <= angle_agent <= 30 else \
        (2 * (v_1 / 600) * (0.36 - ((abs(angle_agent - (φr / 2)) / (10 * (180 - (φr / 2)))))))
    So21 = (2 * (v_2 / 600) * np.e ** (-abs(angle_enemy) / (φr / 2))) if -30 <= angle_enemy <= 30 else \
        (2 * (v_2 / 600) * (0.36 - ((abs(angle_enemy - (φr / 2)) / (10 * (180 - (φr / 2)))))))
    Se1 = 1 if (Ep / Et >= 2) else (0.1 if (Ep / Et <= 0.5) else 1 + (0.9 * (Ep - 2 * Et)) / (1.5 * Et))
    Se2 = 1 if (Et / Ep >= 2) else (0.1 if (Et / Ep <= 0.5) else 1 + (0.9 * (Et - 2 * Ep)) / (1.5 * Ep))
    h_12 = h_1 - h_2
    Sh12 = 0.1 if (h_12 < -2000) else (0.9 if (h_12 > 2000) else 0.5 + 0.0002 * h_12)
    h_21 = h_2 - h_1
    Sh21 = 0.1 if (h_21 < -2000) else (0.9 if (h_21 > 2000) else 0.5 + 0.0002 * h_21)
    return np.array([Sv12, So12, Se1, Sh12]), np.array([Sv21, So21, Se2, Sh21])
v_1 = 100
v_2 = 100
angle_agent = 0
angle_enemy = 0
h_1 = 0
h_2 = 0
φr = 30

Ep = 0.5 * (v_1 ** 2) + 9.81 * h_1
Et = 0.5 * (v_2 ** 2) + 9.81 * h_2

s1, s2 = evaluate_position(v_1, v_2, angle_agent, angle_enemy, Ep, Et, h_1, h_2, φr)

print(s1, s2)
W_e = [[0.4, 0.3, 0.2, 0.1]]
score1 = np.dot(W_e[0], s1)
score2 = np.dot(W_e[0], s2)
print(score1, score2)
scorea = score1/(score1+score2)
scoreb = score2/(score1+score2)
print(scorea, scoreb)