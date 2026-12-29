import pandas as pd
from pathlib import Path

def get_dataset() -> pd.DataFrame:
    root = Path(__file__).parent.parent.parent
    dataset_path = root / "data" / "neural_recommender" / "ml-latest-small" / "ratings.csv"
    df = pd.read_csv(dataset_path)  
    df = df[['userId', 'movieId', 'rating', 'timestamp']]
    return df

def get_train_test_datasets(df: pd.DataFrame, test_size: float=0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(by="timestamp", ascending=True)
    df = df.drop(columns=["timestamp"])
    train_lim = int(len(df) * test_size)
    train_data, test_data = df.iloc[:train_lim], df.iloc[train_lim:]
    return train_data, test_data
