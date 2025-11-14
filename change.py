import pandas as pd
import numpy as np


# 数据处理，把tacvieew的经纬度和高度转换为xyz坐标
# 数据处理，把tacvieew的经纬度和高度转换为xyz坐标
# 数据处理，把tacvieew的经纬度和高度转换为xyz坐标

# 地球半径（米）
R = 6371000


def lat_lon_to_xyz(lat, lon, alt):
    # 将角度转换为弧度
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    # 计算XYZ
    x = (R + alt) * np.cos(lat_rad) * np.cos(lon_rad)
    y = (R + alt) * np.cos(lat_rad) * np.sin(lon_rad)
    z = (R + alt) * np.sin(lat_rad)

    return x, y, z


# 读取CSV文件
df = pd.read_csv('Tacview-20231221-115207-DCS-23-2Hz.csv')

# 计算XYZ坐标
xyz_coords = df.apply(lambda row: lat_lon_to_xyz(row['Latitude'], row['Longitude'], row['Altitude']), axis=1)
df['X'], df['Y'], df['Z'] = zip(*xyz_coords)


# 缩放函数
def scale_to_range(value, min_range, max_range):
    return ((value - min(value)) / (max(value) - min(value))) * (max_range - min_range) + min_range


# 对XYZ坐标缩放到-5000到5000
df['X'] = scale_to_range(df['X'], -5000, 5000)
df['Y'] = scale_to_range(df['Y'], -5000, 5000)
df['Z'] = scale_to_range(df['Z'], -5000, 5000)

# 用XYZ替换经纬度和高度
df['Longitude'] = df['X']
df['Latitude'] = df['Y']
df['Altitude'] = df['Z']

# 删除临时列df = df.drop(columns=['X', 'Y', 'Z'])

# 保存为新的CSV文件
df.to_csv('Converted_Tacview17.csv', index=False)

print("转换完成，并已保存为 Converted_Tacview.csv")
