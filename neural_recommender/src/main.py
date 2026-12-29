import torch
import pandas as pd
from data_setup import get_dataset, get_train_test_datasets
from engine import train_model
from utils import save_model
from model_builder import MODEL_DISPATCHER
from argparse import ArgumentParser

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--name")
    parser.add_argument("--model")

    args = parser.parse_args()
    print(args.model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    df = get_dataset()
    df["userId"], _ = pd.factorize(df["userId"])
    df["movieId"], _ = pd.factorize(df["movieId"])
    num_users, num_items = len(df['userId'].unique()), len(df['movieId'].unique())
    train_df, test_df = get_train_test_datasets(df)

    model = MODEL_DISPATCHER.get(args.model)(num_items=num_items, num_users=num_users, embedding_dim=30)
    if not model:
        raise ValueError(f"Model: {model} does not exist")

    loss_fn = torch.nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters())

    train_model(
        device,
        model,
        loss_fn,
        optimiser,
        train_df,
        test_df,
        epochs=5
    )

    save_model(
        model,
        "neural_recommender",
        args.name,
    )

    
