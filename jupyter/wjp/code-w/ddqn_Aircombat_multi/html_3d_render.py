import plotly.graph_objects as go
import numpy as np
import plotly.io as pio
import pandas as pd

# 读取CSV文件
df = pd.read_csv('test_results/trajectory_episode_12.csv')

# 提取时间和两架飞机的坐标
t = df['time'].values
x1, y1, z1 = df['x1'].values, df['y1'].values, df['z1'].values  # 飞机1的坐标
x2, y2, z2 = df['x2'].values, df['y2'].values, df['z2'].values  # 飞机2的坐标

# 创建图形
fig = go.Figure()

# 创建动画帧
frames = []
for i in range(0, len(t), 2):  # 每5帧取一个点，帧数变大可以加快动画速度
    # 创建飞机1的圆球表示
    sphere1 = go.Scatter3d(x=[x1[i]], y=[y1[i]], z=[z1[i]],
                           mode='markers',
                           marker=dict(size=5, color='red'),  # 缩小圆球大小
                           name='Aircraft 1')

    # 创建飞机2的圆球表示
    sphere2 = go.Scatter3d(x=[x2[i]], y=[y2[i]], z=[z2[i]],
                           mode='markers',
                           marker=dict(size=5, color='blue'),  # 缩小圆球大小
                           name='Aircraft 2')

    # 创建到当前位置的轨迹
    trace1 = go.Scatter3d(x=x1[:i+1], y=y1[:i+1], z=z1[:i+1],
                          mode='lines',
                          line=dict(color='red', width=2),
                          name='Aircraft 1 Path')

    trace2 = go.Scatter3d(x=x2[:i+1], y=y2[:i+1], z=z2[:i+1],
                          mode='lines',
                          line=dict(color='blue', width=2),
                          name='Aircraft 2 Path')

    frames.append(go.Frame(data=[sphere1, sphere2, trace1, trace2]))

# 添加初始位置
fig.add_trace(frames[0].data[0])
fig.add_trace(frames[0].data[1])
fig.add_trace(frames[0].data[2])
fig.add_trace(frames[0].data[3])

# 更新布局
fig.update_layout(
    scene=dict(
        xaxis_title='X',
        yaxis_title='Y',
        zaxis_title='Z',
        aspectmode='manual',
        aspectratio=dict(x=1, y=1, z=0.5),
        camera=dict(eye=dict(x=1.5, y=1.5, z=0.5))
    ),
    updatemenus=[dict(
        type='buttons',
        showactive=False,
        buttons=[dict(label='Play',
                      method='animate',
                      args=[None, dict(frame=dict(duration=80, redraw=True),  # duration越小则减少每帧的持续时间
                                       fromcurrent=True,
                                       mode='immediate')])]
    )],
    width=800,
    height=800,
    title='Two Aircraft Flight Paths'
)

# 添加帧到图形
fig.frames = frames

# 保存为 HTML 文件
pio.write_html(fig, file='two_aircraft_animation.html', auto_open=True)