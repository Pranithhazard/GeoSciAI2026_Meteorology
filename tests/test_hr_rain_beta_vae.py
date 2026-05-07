from __future__ import annotations

from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader

from geosciai2026.config import load_config
from geosciai2026.data.hr_rain_autoencoder import prepare_hr_rain_autoencoder_datasets
from geosciai2026.data.rain_observables import (
    RAIN_OBSERVABLE_NAMES,
    compute_rain_observable_stats,
    compute_rain_observables,
    denormalize_rain_observables,
    normalize_rain_observables,
)
from geosciai2026.eval.hr_rain_autoencoder import evaluate_hr_rain_autoencoder
from geosciai2026.models.hr_rain_beta_vae import HRRainBetaVAE
from geosciai2026.training.engine import make_grad_scaler
from geosciai2026.training.precip_beta_vae_loss import PrecipBetaVAELoss


def test_hr_rain_autoencoder_data_pipeline_shapes() -> None:
    config = load_config("configs/ae_hr_rain_det.yaml")
    _, manifests, _, datasets = prepare_hr_rain_autoencoder_datasets(config, root=Path("."))

    assert len(manifests["train"]) == 5844
    assert len(manifests["val"]) == 1460
    assert len(manifests["val_jja"]) == 368

    sample = datasets["train"][0]
    assert sample["x_hr_rain"].shape == (1, 50, 50)
    assert sample["z_hr"].shape == (1, 50, 50)
    assert sample["wet_target"].shape == (1, 50, 50)
    assert sample["amount_target_log"].shape == (1, 50, 50)
    assert sample["x_hr_rain"].dtype == torch.float32
    assert torch.all((sample["wet_target"] == 0) | (sample["wet_target"] == 1))
    assert torch.all(sample["amount_target_log"] >= 0)


def test_hr_rain_beta_vae_forward_shapes() -> None:
    model = HRRainBetaVAE(use_kl=True, decoder_use_hr_topography=True)
    x = torch.rand(2, 1, 50, 50)
    z_hr = torch.rand(2, 1, 50, 50)
    output = model(x, z_hr)

    assert output["mu"].shape == (2, 8, 7, 7)
    assert output["logvar"].shape == (2, 8, 7, 7)
    for key in ("occurrence_logits", "occ_prob", "amount_log", "amount_raw", "rain_recon"):
        assert output[key].shape == (2, 1, 50, 50)
    assert torch.all(output["rain_recon"] >= 0)


def test_hr_rain_beta_vae_a4_forward_shapes() -> None:
    model = HRRainBetaVAE(
        use_kl=True,
        decoder_use_hr_topography=True,
        latent_channels=4,
        latent_hw=(10, 10),
    )
    x = torch.rand(2, 1, 50, 50)
    z_hr = torch.rand(2, 1, 50, 50)
    output = model(x, z_hr)

    assert output["mu"].shape == (2, 4, 10, 10)
    assert output["logvar"].shape == (2, 4, 10, 10)
    assert output["z"].shape == (2, 4, 10, 10)
    for key in ("occurrence_logits", "occ_prob", "amount_log", "amount_raw", "rain_recon"):
        assert output[key].shape == (2, 1, 50, 50)
    assert torch.all(output["rain_recon"] >= 0)


def test_rain_observables_are_finite_and_normalize_roundtrip() -> None:
    rain = torch.zeros(3, 1, 50, 50)
    rain[1, 0, 10:15, 20:25] = 2.0
    rain[2, 0, 30, 40] = 10.0

    observables = compute_rain_observables(rain, wet_threshold=0.1)
    assert observables.shape == (3, len(RAIN_OBSERVABLE_NAMES))
    assert torch.isfinite(observables).all()
    assert torch.allclose(observables[0, 3:5], torch.tensor([0.5, 0.5]))
    assert torch.allclose(observables[0, 5:7], torch.zeros(2))

    stats = compute_rain_observable_stats(rain, wet_threshold=0.1)
    normalized = normalize_rain_observables(observables, stats)
    recovered = denormalize_rain_observables(normalized, stats)
    assert torch.isfinite(normalized).all()
    assert torch.allclose(recovered, observables, atol=1.0e-5)


def test_hr_rain_beta_vae_observable_spatial_forward_shapes() -> None:
    model = HRRainBetaVAE(
        use_kl=True,
        decoder_use_hr_topography=True,
        latent_channels=1,
        latent_hw=(10, 10),
        use_observable_head=True,
    )
    x = torch.rand(2, 1, 50, 50)
    z_hr = torch.rand(2, 1, 50, 50)
    output = model(x, z_hr)

    assert output["mu"].shape == (2, 1, 10, 10)
    assert output["logvar"].shape == (2, 1, 10, 10)
    assert output["observable_pred_norm"].shape == (2, len(RAIN_OBSERVABLE_NAMES))
    assert output["rain_recon"].shape == (2, 1, 50, 50)


def test_hr_rain_beta_vae_observable_vector_forward_shapes() -> None:
    model = HRRainBetaVAE(
        use_kl=True,
        decoder_use_hr_topography=True,
        latent_channels=100,
        latent_hw=(1, 1),
        use_observable_head=True,
    )
    x = torch.rand(2, 1, 50, 50)
    z_hr = torch.rand(2, 1, 50, 50)
    output = model(x, z_hr)

    assert output["mu"].shape == (2, 100, 1, 1)
    assert output["logvar"].shape == (2, 100, 1, 1)
    assert output["z"].shape == (2, 100, 1, 1)
    assert output["observable_pred_norm"].shape == (2, len(RAIN_OBSERVABLE_NAMES))
    assert output["rain_recon"].shape == (2, 1, 50, 50)


def test_precip_beta_vae_loss_modes_are_finite() -> None:
    rain = torch.rand(4, 1, 50, 50)
    wet_target = (rain >= 0.1).float()
    output = {
        "mu": torch.zeros(4, 8, 7, 7),
        "logvar": torch.zeros(4, 8, 7, 7),
        "occurrence_logits": torch.randn(4, 1, 50, 50),
        "amount_log": torch.log1p(rain + 0.1),
        "rain_recon": rain,
    }
    batch = {
        "x_hr_rain": rain,
        "wet_target": wet_target,
        "amount_target_log": torch.log1p(rain),
    }

    beta_loss = PrecipBetaVAELoss(
        occurrence_positive_weight=4.0,
        loss_weights={"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
        use_kl=True,
        kl_mode="beta",
        beta=1.0e-4,
        beta_warmup_epochs=10,
    )
    observable_stats = compute_rain_observable_stats(rain, wet_threshold=0.1)
    observable_loss = PrecipBetaVAELoss(
        occurrence_positive_weight=4.0,
        loss_weights={"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
        use_kl=True,
        kl_mode="beta",
        beta=1.0e-4,
        beta_warmup_epochs=10,
        observable_stats=observable_stats,
        observable_loss_weight=0.1,
    )
    cap_loss = PrecipBetaVAELoss(
        occurrence_positive_weight=4.0,
        loss_weights={"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
        use_kl=True,
        kl_mode="capacity",
        capacity_max=25.0,
        capacity_warmup_epochs=20,
        capacity_gamma=25.0,
    )

    beta_out = beta_loss(output, batch, epoch=0)
    cap_out = cap_loss(output, batch, epoch=0)

    a4_output = {
        "mu": torch.zeros(4, 4, 10, 10),
        "logvar": torch.zeros(4, 4, 10, 10),
        "occurrence_logits": torch.randn(4, 1, 50, 50),
        "amount_log": torch.log1p(rain + 0.1),
        "rain_recon": rain,
    }
    a4_out = beta_loss(a4_output, batch, epoch=20)
    observable_output = dict(a4_output)
    observable_output["observable_pred_norm"] = torch.zeros(4, len(RAIN_OBSERVABLE_NAMES))
    observable_out = observable_loss(observable_output, batch, epoch=20)

    assert torch.isfinite(beta_out["total_loss"])
    assert torch.isfinite(beta_out["kl_loss"])
    assert torch.isfinite(cap_out["total_loss"])
    assert torch.isfinite(cap_out["kl_penalty"])
    assert torch.isfinite(a4_out["total_loss"])
    assert torch.isfinite(a4_out["kl_loss"])
    assert torch.isfinite(observable_out["total_loss"])
    assert torch.isfinite(observable_out["observable_loss"])


def test_hr_rain_autoencoder_smoke_step_and_eval() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HRRainBetaVAE(use_kl=False).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1.0e-4)
    scaler = make_grad_scaler(device, False)
    loss_fn = PrecipBetaVAELoss(
        occurrence_positive_weight=4.0,
        loss_weights={"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
        use_kl=False,
    )

    rain = torch.rand(4, 1, 50, 50, device=device)
    batch = {
        "x_hr_rain": rain,
        "z_hr": torch.rand(4, 1, 50, 50, device=device),
        "wet_target": (rain >= 0.1).float(),
        "amount_target_log": torch.log1p(rain),
        "year": torch.full((4,), 1998, device=device),
        "timestep": torch.tensor([604, 605, 606, 607], device=device),
        "hr_max_rain": rain.amax(dim=(1, 2, 3)),
    }

    optimizer.zero_grad(set_to_none=True)
    output = model(batch["x_hr_rain"], batch["z_hr"])
    losses = loss_fn(output, batch, epoch=0)
    scaler.scale(losses["total_loss"]).backward()
    scaler.step(optimizer)
    scaler.update()

    assert torch.isfinite(losses["total_loss"])
    loader = DataLoader([{k: v.detach().cpu() for k, v in batch.items()}], batch_size=None)
    metrics = evaluate_hr_rain_autoencoder(
        model,
        loader,
        device=device,
        amp_enabled=False,
        wet_threshold=0.1,
    )
    assert metrics["full"]["rmse"] >= 0.0
    assert metrics["jja"]["occurrence_f1"] >= 0.0


def test_hr_rain_observable_autoencoder_smoke_step_and_eval() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HRRainBetaVAE(
        use_kl=True,
        decoder_use_hr_topography=True,
        latent_channels=1,
        latent_hw=(10, 10),
        use_observable_head=True,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1.0e-4)
    scaler = make_grad_scaler(device, False)

    rain = torch.rand(4, 1, 50, 50, device=device)
    observable_stats = compute_rain_observable_stats(rain.detach().cpu(), wet_threshold=0.1)
    loss_fn = PrecipBetaVAELoss(
        occurrence_positive_weight=4.0,
        loss_weights={"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
        use_kl=True,
        beta=1.0e-4,
        observable_stats=observable_stats,
        observable_loss_weight=0.1,
    )
    batch = {
        "x_hr_rain": rain,
        "z_hr": torch.rand(4, 1, 50, 50, device=device),
        "wet_target": (rain >= 0.1).float(),
        "amount_target_log": torch.log1p(rain),
        "year": torch.full((4,), 1998, device=device),
        "timestep": torch.tensor([604, 605, 606, 607], device=device),
        "hr_max_rain": rain.amax(dim=(1, 2, 3)),
    }

    optimizer.zero_grad(set_to_none=True)
    output = model(batch["x_hr_rain"], batch["z_hr"])
    losses = loss_fn(output, batch, epoch=0)
    scaler.scale(losses["total_loss"]).backward()
    scaler.step(optimizer)
    scaler.update()

    assert torch.isfinite(losses["total_loss"])
    assert torch.isfinite(losses["observable_loss"])

    loader = DataLoader([{k: v.detach().cpu() for k, v in batch.items()}], batch_size=None)
    metrics = evaluate_hr_rain_autoencoder(
        model,
        loader,
        device=device,
        amp_enabled=False,
        wet_threshold=0.1,
        observable_stats=observable_stats,
    )
    assert metrics["full"]["rmse"] >= 0.0
    assert "observables_full" in metrics
    assert metrics["observables_full"]["log_total_rain"]["mae"] >= 0.0
