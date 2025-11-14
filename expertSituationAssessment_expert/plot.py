# 画出下一个时刻敌方飞机的态势最高点
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Create a 3D plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# Define points
blue_point = (0, 0, 1000)
red_point1 = (500, 0, 1000)
red_point2 = (199, -109, 1000)

# Plot the blue point
ax.scatter(*blue_point, color='blue', s=100, label="Blue")

# Plot and connect the red points
ax.scatter(*red_point1, color='red', s=100, label="Red")
ax.scatter(*red_point2, color='red', s=100)
# ax.plot([red_point1[0], red_point2[0]], [red_point1[1], red_point2[1]], [red_point1[2], red_point2[2]],
#         color='red', linewidth=2)

# Label the axes
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("3D Trajectory Plot")

# Show legend and plot
ax.legend()
plt.show()
