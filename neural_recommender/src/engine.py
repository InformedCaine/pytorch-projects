import torch
import pandas as pd
from torch import nn
from torch.optim import Optimizer

def train_step(
        device: torch.Device,
        model: nn.Module,
        loss_fn: nn.Module,
        optimiser: Optimizer,
        data: pd.DataFrame
):
    model.train()

    users = torch.as_tensor(
        data["userId"].to_numpy(), dtype=torch.long, device=device
    )
    items = torch.as_tensor(
        data["movieId"].to_numpy(), dtype=torch.long, device=device
    )
    ratings = torch.as_tensor(
        data["rating"].to_numpy(), dtype=torch.float32, device=device
    )

    for user, item, rating in zip(users, items, ratings):
        y_pred = model.forward(user, item)
        loss = loss_fn(y_pred, rating)
        loss.backward()
        optimiser.step()
        optimiser.zero_grad()

def eval_step(
        device: torch.Device,
        model: nn.Module,
        loss_fn: nn.Module,
        data: pd.DataFrame
):
    model.eval()

    users = torch.as_tensor(
        data["userId"].to_numpy(), dtype=torch.long, device=device
    )
    items = torch.as_tensor(
        data["movieId"].to_numpy(), dtype=torch.long, device=device
    )
    ratings = torch.as_tensor(
        data["rating"].to_numpy(), dtype=torch.float32, device=device
    )

    eval_loss = 0
    with torch.no_grad():
        for user, item, rating in zip(users, items, ratings):
            y_pred = model.forward(user, item)
            eval_loss += loss_fn(y_pred, rating).item()

    eval_loss = (1/len(users) * eval_loss)**(1/2)


    print(f"EVAL Loss: {eval_loss:.2f}")
    return eval_loss

def train_model(
        device: torch.Device,
        model: nn.Module,
        loss_fn: nn.Module,
        optimiser: Optimizer,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        epochs: int
):
    model = model.to(device)
    for i in range(epochs):
        print("START TRAIN")
        train_step(device, model, loss_fn, optimiser, train_data)
        print("START EVAL")
        eval_step(device, model, loss_fn, test_data)

    