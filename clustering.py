import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage


# ==============================
# K-MEANS КЛАСТЕРИЗАЦИЯ
# ==============================

def kmeans_clustering(data, n_clusters=3):
    """
    Выполняет кластеризацию методом K-Means

    :param data: масштабированные данные (numpy array)
    :param n_clusters: количество кластеров
    :return: labels (метки кластеров), модель
    """

    print(f"\nЗапуск K-Means с {n_clusters} кластерами...")

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(data)

    print("K-Means завершен.")
    return labels, model


# ==============================
# DBSCAN
# ==============================

def dbscan_clustering(data, eps=0.5, min_samples=5):
    """
    Кластеризация методом DBSCAN

    :param data: данные
    :param eps: радиус соседства
    :param min_samples: минимальное количество точек
    :return: labels
    """

    print("\nЗапуск DBSCAN...")

    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(data)

    unique_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    print(f"DBSCAN завершен. Найдено кластеров: {unique_clusters}")
    return labels


# ==============================
# ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ
# ==============================

def hierarchical_clustering(data, method='ward'):
    """
    Выполняет иерархическую кластеризацию

    :param data: данные
    :param method: метод объединения (ward, single, complete)
    :return: матрица связей (linkage matrix)
    """

    print("\nЗапуск иерархической кластеризации...")

    Z = linkage(data, method=method)

    print("Иерархическая кластеризация завершена.")
    return Z


# ==============================
# МЕТОД ЛОКТЯ
# ==============================

def elbow_method(data, max_k=10):
    """
    Метод локтя для определения оптимального количества кластеров

    :param data: данные
    :param max_k: максимальное число кластеров
    """

    print("\nРасчет метода локтя...")

    inertia = []
    K_range = range(1, max_k + 1)

    for k in K_range:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(data)
        inertia.append(model.inertia_)
        print(f"k={k}, inertia={model.inertia_:.2f}")

    plt.figure()
    plt.plot(K_range, inertia, marker='o')
    plt.title("Метод локтя")
    plt.xlabel("Количество кластеров (k)")
    plt.ylabel("Инерция")
    plt.grid()
    plt.show()


# ==============================
# СИЛУЭТНЫЙ КОЭФФИЦИЕНТ
# ==============================

def silhouette_method(data, k_range=(2, 10)):
    """
    Оценивает качество кластеризации с помощью silhouette score

    :param data: данные
    :param k_range: диапазон кластеров (tuple)
    """

    print("\nРасчет silhouette score...")

    scores = []
    K_values = range(k_range[0], k_range[1] + 1)

    for k in K_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(data)

        score = silhouette_score(data, labels)
        scores.append(score)

        print(f"k={k}, silhouette score={score:.4f}")

    # график
    plt.figure()
    plt.plot(K_values, scores, marker='o')
    plt.title("Silhouette Score")
    plt.xlabel("Количество кластеров (k)")
    plt.ylabel("Silhouette score")
    plt.grid()
    plt.show()

    # лучший k
    best_k = K_values[np.argmax(scores)]
    print(f"\nЛучшее количество кластеров по silhouette: {best_k}")

    return best_k


# ==============================
# АНАЛИЗ КЛАСТЕРОВ
# ==============================

def analyze_clusters(data, labels):
    """
    Выводит базовую статистику по кластерам

    :param data: исходные данные (numpy array)
    :param labels: метки кластеров
    """

    print("\nАнализ кластеров:")

    unique_labels = set(labels)

    for cluster in unique_labels:
        if cluster == -1:
            print("\nШум (noise):")
        else:
            print(f"\nКластер {cluster}:")

        cluster_data = data[labels == cluster]

        print(f"Количество объектов: {len(cluster_data)}")

        if len(cluster_data) > 0:
            print(f"Средние значения: {np.mean(cluster_data, axis=0)}")