import os

from data_preprocessing import load_data, clean_data, scale_data
from clustering import (
    kmeans_clustering,
    dbscan_clustering,
    hierarchical_clustering,
    elbow_method,
    silhouette_method,
    analyze_clusters
)
from visualization import plot_clusters, plot_dendrogram


def main():
    print("=== ЗАПУСК ПРОЕКТА КЛАСТЕРИЗАЦИИ ===")

    # ==============================
    # 1. ПРАВИЛЬНЫЙ ПУТЬ К ФАЙЛУ
    # ==============================
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, "data", "PP13_ISP23V_clustering.csv")

    print("Путь к файлу:", DATA_PATH)

    # ==============================
    # 2. ЗАГРУЗКА ДАННЫХ
    # ==============================
    df = load_data(DATA_PATH)

    # ==============================
    # 3. ОЧИСТКА
    # ==============================
    df = clean_data(df)

    # ==============================
    # 4. МАСШТАБИРОВАНИЕ
    # ==============================
    scaled_data = scale_data(df)

    # ==============================
    # 5. МЕТОД ЛОКТЯ
    # ==============================
    elbow_method(scaled_data)

    # ==============================
    # 6. SILHOUETTE → ЛУЧШЕЕ k
    # ==============================
    best_k = silhouette_method(scaled_data)
    print(f"\nОптимальное количество кластеров: {best_k}")

    # ==============================
    # 7. K-MEANS
    # ==============================
    kmeans_labels, kmeans_model = kmeans_clustering(scaled_data, n_clusters=best_k)

    plot_clusters(scaled_data, kmeans_labels)

    analyze_clusters(scaled_data, kmeans_labels)

    # ==============================
    # 8. DBSCAN
    # ==============================
    print("\n=== DBSCAN ===")

    dbscan_labels = dbscan_clustering(
        scaled_data,
        eps=1.5,          # можно менять!
        min_samples=3
    )

    plot_clusters(scaled_data, dbscan_labels)

    analyze_clusters(scaled_data, dbscan_labels)

    # ==============================
    # 9. ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ
    # ==============================
    print("\n=== ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ ===")

    Z = hierarchical_clustering(scaled_data)

    plot_dendrogram(Z)

    print("\n=== ГОТОВО ===")


if __name__ == "__main__":
    main()