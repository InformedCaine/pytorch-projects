import torch
from pathlib import Path

def save_model(
        model: torch.nn.Module,
        target_dir: str,
        model_name: str
):
    models_root = Path(__file__).parent.parent / "models"
    model_dir_path = models_root / target_dir
    model_dir_path.mkdir(parents=True, exist_ok=True)

    assert model_name.endswith(".pth") or model_name.endswith(".pt")
    model_save_path = model_dir_path / model_name

    torch.save(
        obj=model.state_dict(),
        f=model_save_path
    )
