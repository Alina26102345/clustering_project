import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(path):
    """
    Загружает данные из CSV файла
    """
    df = pd.read_csv(path)
    print("Данные загружены:")
    print(df.head())
    return df


def clean_data(df):
    """
    Очистка данных:
    - удаление пропусков
    """
    df = df.dropna()
    return df


def scale_data(df):
    """
    Масштабирование признаков
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df)
    return scaled