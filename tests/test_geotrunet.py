from __future__ import annotations

from pathlib import Path

import torch
from torch import optim

from geosciai2026.config import load_config
from geosciai2026.experiment import build_model_pair, make_train_loader, prepare_datasets
from geosciai2026.training import count_parameters
from geosciai2026.training.engine import make_grad_scaler, run_deterministic_epoch
from geosciai2026.training.losses import masked_amount_loss


def test_geotrunet_sequence_dataset_shapes() -> None:
    config = load_config("configs/geotrunet_v1_t8_metonly.yaml")
    _, manifests, _, datasets = prepare_datasets(config, root=Path("."), include_hidden_eval=True)

    assert len(manifests["train"]) == 5816
    assert len(manifests["val"]) == 1453
    assert len(manifests["val_jja"]) == 368
    assert len(manifests["hidden_eval"]) == 361

    sample = datasets["train"][0]
    assert sample["x_lr"].shape == (8, 7, 10, 10)
    assert sample["z_hr"].shape == (1, 50, 50)
    assert sample["y_hr"].shape == (1, 50, 50)
    assert sample["timestep"].item() == 7

    hidden_sample = datasets["hidden_eval"][0]
    assert hidden_sample["x_lr"].shape == (8, 7, 10, 10)
    assert hidden_sample["timestep"].item() == 7


def test_geotrunet_train_loader_uses_plain_shuffle() -> None:
    config = load_config("configs/geotrunet_v1_t8_metonly.yaml")
    _, _, _, datasets = prepare_datasets(config, root=Path("."), include_hidden_eval=False)
    loader = make_train_loader(config, datasets["train"], phase="content")
    first_batch = next(iter(loader))
    assert first_batch["x_lr"].shape[1:] == (8, 7, 10, 10)


def test_geotrunet_forward_shapes_and_parameter_budget() -> None:
    config = load_config("configs/geotrunet_v1_t8_metonly.yaml")
    generator, critic = build_model_pair(config)
    assert critic is None

    x_lr = torch.randn(2, 8, 7, 10, 10)
    z_hr = torch.rand(2, 1, 50, 50)
    prediction = generator(x_lr, z_hr)

    assert prediction["occurrence_logits"].shape == (2, 1, 50, 50)
    assert prediction["occ_prob"].shape == (2, 1, 50, 50)
    assert prediction["amount_log"].shape == (2, 1, 50, 50)
    assert prediction["amount_raw"].shape == (2, 1, 50, 50)
    assert prediction["rain"].shape == (2, 1, 50, 50)
    assert torch.all(prediction["rain"] >= 0)

    total_params = count_parameters(generator)
    assert 200_000 <= total_params <= 2_500_000


def test_geotrunet_masked_amount_huber_is_finite() -> None:
    prediction = torch.zeros(2, 1, 4, 4, requires_grad=True)
    target = torch.ones(2, 1, 4, 4)
    wet_target = torch.ones(2, 1, 4, 4)
    loss = masked_amount_loss(prediction, target, wet_target, loss_type="huber")
    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.grad is not None


def test_geotrunet_deterministic_step_is_finite() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config("configs/geotrunet_v1_t8_metonly.yaml")
    generator, _ = build_model_pair(config)
    generator = generator.to(device)
    optimizer = optim.AdamW(generator.parameters(), lr=1e-4, weight_decay=1e-4)

    rain = torch.rand(2, 1, 50, 50, device=device)
    wet_target = (rain >= 0.1).float()
    batch = {
        "x_lr": torch.randn(2, 8, 7, 10, 10, device=device),
        "z_hr": torch.rand(2, 1, 50, 50, device=device),
        "y_hr": rain,
        "wet_target": wet_target,
        "amount_target_log": torch.log1p(rain),
        "year": torch.full((2,), 1998, device=device),
        "timestep": torch.tensor([7, 8], device=device),
    }
    loader = [batch]
    metrics = run_deterministic_epoch(
        generator,
        loader,
        optimizer,
        device=device,
        amp_enabled=False,
        loss_weights={"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
        occurrence_pos_weight=7.0,
        amount_loss_type="huber",
        scaler=make_grad_scaler(device, False),
        gradient_clip_norm=5.0,
        field_loss_type="mse",
    )

    assert torch.isfinite(torch.tensor(metrics["generator_loss"]))
    assert torch.isfinite(torch.tensor(metrics["occurrence_loss"]))
    assert torch.isfinite(torch.tensor(metrics["amount_loss"]))
    assert torch.isfinite(torch.tensor(metrics["raw_loss"]))
