"""Model definitions for GeoSciAI2026."""

from .critic import ConditionalCritic
from .final_boss_autoencoder import FinalBossRainAutoencoder
from .final_boss_latent import (
    FinalBossDeterministicLatent,
    FinalBossLatentBridge,
    FinalBossLatentDDPM,
)
from .forced_rain_latent_dynamics import ForcedConvGRURainLatentDynamics
from .generator import ConditionalGenerator
from .geotrunet import GeoTRUNET
from .hr_rain_beta_vae import HRRainBetaVAE
from .latent_diffusion_model import ConditionalLatentDiffusionModel
from .latent_downscaler import LatentDownscalingResNet
from .latent_prior_deterministic import DeterministicLatentRegressor
from .latent_prior_net import FrozenStage1Backbone, GaussianLatentPriorNet
from .lr_meteorology_beta_vae import LRMeteorologyBetaVAE
from .pixel_base_unet import PixelBaseUNet, PixelResidualDenoiser
from .pixel_resdiff_model import PixelResidualDiffusionModel
from .precip_decoder_heads import PrecipDecoderHeads

__all__ = [
    "ConditionalCritic",
    "ConditionalGenerator",
    "ConditionalLatentDiffusionModel",
    "DeterministicLatentRegressor",
    "FinalBossDeterministicLatent",
    "FinalBossLatentBridge",
    "FinalBossLatentDDPM",
    "FinalBossRainAutoencoder",
    "FrozenStage1Backbone",
    "ForcedConvGRURainLatentDynamics",
    "GaussianLatentPriorNet",
    "GeoTRUNET",
    "HRRainBetaVAE",
    "LatentDownscalingResNet",
    "LRMeteorologyBetaVAE",
    "PixelBaseUNet",
    "PixelResidualDenoiser",
    "PixelResidualDiffusionModel",
    "PrecipDecoderHeads",
]
