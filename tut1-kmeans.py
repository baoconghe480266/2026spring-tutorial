import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# 1. 生成模拟数据
X, y_true = make_blobs(
    n_samples=300,
    centers=3,
    cluster_std=0.8,
    random_state=42
)

# 2. 创建 K-Means 模型
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# 3. 训练模型并预测类别
y_pred = kmeans.fit_predict(X)

# 4. 获取聚类中心
centers = kmeans.cluster_centers_

# 5. 可视化结果
plt.figure(figsize=(8, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_pred,
    s=40
)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c='red',
    s=200,
    marker='X',
    label='Cluster Centers'
)

plt.title("K-Means Clustering Demo")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()
