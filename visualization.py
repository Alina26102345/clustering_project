import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram


def plot_clusters(data, labels):
    plt.scatter(data[:, 0], data[:, 1], c=labels)
    plt.title("Кластеры")
    plt.show()


def plot_dendrogram(Z):
    plt.figure(figsize=(10, 5))
    dendrogram(Z)
    plt.title("Дендрограмма")
    plt.show()