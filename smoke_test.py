"""Small full-network forward pass for checking a configured PyTorch machine."""

from __future__ import annotations

import torch

try:
    from .config import VIEWS, TrainConfig
    from .model import DAiSEECropSECABiLSTM
except ImportError:
    from config import VIEWS, TrainConfig
    from model import DAiSEECropSECABiLSTM


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = TrainConfig()
    batch_size, frames, image_size = 1, 2, 64
    model = DAiSEECropSECABiLSTM(config).to(device).eval()
    batch = {
        "images": {
            view: torch.randn(batch_size, frames, 3, image_size, image_size, device=device)
            for view in VIEWS
        },
        "roi_geometry": torch.rand(batch_size, frames, 3, 7, device=device),
        "temporal_positional_encoding": torch.rand(
            batch_size, frames, config.token_dim, device=device
        ),
        "view_mask": torch.ones(batch_size, frames, 3, dtype=torch.bool, device=device),
        "frame_mask": torch.ones(batch_size, frames, dtype=torch.bool, device=device),
    }
    with torch.inference_mode():
        output = model(batch)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device}")
    print(f"Parameters: {parameters:,}")
    print("Logits:", {task: tuple(value.shape) for task, value in output["logits"].items()})
    print("SECA attention:", tuple(output["view_attention"].shape))
    print("Temporal attention:", tuple(output["temporal_attention"].shape))
    print("Full-network smoke test: PASS")


if __name__ == "__main__":
    main()

