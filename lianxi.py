import math
from decimal import Decimal, ROUND_HALF_EVEN
class Point:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    # 复制构造函数，对应 Java 的 Point(Point p)
    def copy(self):
        return Point(self.x, self.y)
# 计算两点间欧氏距离
def distance(p1: Point, p2: Point) -> float:
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

# K-Means 聚类：返回 (中心列表, 各簇点列表)，对应 Java 的 Pair
def kmeans(points: list[Point], k: int) -> tuple[list[Point], list[list[Point]]]:
    # 初始选择前 k 个点作为中心
    centers = [point.copy() for point in points[:k]]
    max_iter = 100
    for _ in range(max_iter):
        # 初始化空簇
        clusters = [[] for _ in range(k)]
        # 步骤1：将每个点分配到最近的中心
        for point in points:
            min_dist = float('inf')
            cluster_idx = 0
            for i in range(k):
                dist = distance(point, centers[i])
                if dist < min_dist:
                    min_dist = dist
                    cluster_idx = i
            clusters[cluster_idx].append(point)

        # 步骤2：重新计算簇中心
        new_centers = []
        total_move_dist = 0.0  # 所有中心的移动距离总和
        for i in range(k):
            cluster = clusters[i]
            if not cluster:  # 空簇保持原中心
                new_centers.append(centers[i].copy())
                continue
            # 计算簇的质心
            sum_x = sum(p.x for p in cluster)
            sum_y = sum(p.y for p in cluster)
            new_center = Point(sum_x / len(cluster), sum_y / len(cluster))
            new_centers.append(new_center)

            # 累加中心移动距离
            total_move_dist += distance(centers[i], new_center)
        centers = new_centers
        # 中心移动足够小，提前停止迭代
        if total_move_dist < 1e-6:
            return centers, clusters
    # 最终迭代后，重新分配点到簇（确保簇划分与中心匹配）
    final_clusters = [[] for _ in range(k)]
    for point in points:
        min_dist = float('inf')
        cluster_idx = 0
        for i in range(k):
            dist = distance(point, centers[i])
            if dist < min_dist:
                min_dist = dist
                cluster_idx = i
        final_clusters[cluster_idx].append(point)
    return centers, final_clusters


# 计算每个簇的轮廓系数
def silhouette_coefficient(clusters: list[list[Point]], centers: list[Point]) -> list[float]:
    coeffs = []
    for i in range(len(clusters)):
        cluster = clusters[i]
        cluster_size = len(cluster)
        sum_coeff = 0.0

        for point in cluster:
            # 计算 a(i)：点到簇内其他点的平均距离
            a = 0.0
            other_count = 0
            for other in cluster:
                if other != point:  # 排除自身
                    a += distance(point, other)
                    other_count += 1
            a = a / other_count if other_count > 0 else 0.0
            # 计算 b(i)：点到其他簇的最小平均距离
            b = float('inf')
            for j in range(len(clusters)):
                if j == i:
                    continue  # 跳过自身簇
                other_cluster = clusters[j]
                if not other_cluster:
                    continue  # 跳过空簇

                avg_dist = sum(distance(point, p) for p in other_cluster) / len(other_cluster)
                if avg_dist < b:
                    b = avg_dist
            # 计算轮廓系数 s(i)，避免除零
            max_ab = max(a, b)
            if max_ab < 1e-9:
                s = 0.0
            else:
                s = (b - a) / max_ab
            sum_coeff += s
        # 簇的平均轮廓系数
        coeffs.append(sum_coeff / cluster_size)
    return coeffs

# 主函数（ACM 模式输入输出）
def main():
    import sys
    input = sys.stdin.read().split()
    ptr = 0
    n = int(input[ptr])
    ptr += 1
    k = int(input[ptr])
    ptr += 1

    points = []
    for _ in range(n):
        x = float(input[ptr])
        ptr += 1
        y = float(input[ptr])
        ptr += 1
        points.append(Point(x, y))

    # 执行 K-Means 聚类
    centers, clusters = kmeans(points, k)
    # 计算轮廓系数
    coeffs = silhouette_coefficient(clusters, centers)

    # 找到轮廓系数最小的簇索引
    min_coeff_idx = 0
    min_coeff = float('inf')
    for i in range(len(coeffs)):
        if coeffs[i] < min_coeff:
            min_coeff = coeffs[i]
            min_coeff_idx = i

    # 获取目标中心，用 ROUND_HALF_EVEN 舍入保留两位小数（对应 Java 的 HALF_EVEN）
    target_center = centers[min_coeff_idx]
    # 使用 Decimal 确保舍入规则一致
    x_rounded = Decimal(str(target_center.x)).quantize(Decimal('0.00'), rounding=ROUND_HALF_EVEN)
    y_rounded = Decimal(str(target_center.y)).quantize(Decimal('0.00'), rounding=ROUND_HALF_EVEN)

    # 输出格式（去除 Decimal 的末尾零，如 0.3300 转为 0.33）
    print(f"{x_rounded},{y_rounded}")


if __name__ == "__main__":
    main()
