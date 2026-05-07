# GeoSciAI2026 Meteorological Challenge — Project Context and Implementation Blueprint

## 1. Project purpose

This repository is for developing a machine-learning framework for the **GeoSciAI2026 Meteorological Challenge**.

The challenge is to predict **high-resolution precipitation** on a **50×50 grid** from **low-resolution meteorological variables** on a **10×10 grid** over the Shikoku region.

This document is meant to serve as a high-level technical and scientific brief for future coding, refactoring, experimentation, and discussion. It is written so that a coding agent or collaborator can quickly understand:

- what the task is,
- how the data are structured,
- what the core scientific difficulty is,
- what model family we are starting with,
- what the first implementation roadmap should be,
- and what experimental priorities matter most.

---

## 2. Official challenge formulation

### 2.1 Input / output structure

The challenge provides:

### Low-resolution grid: 0.25 degree, size 10×10
Variables:
- `rain` : precipitation [mm/hr]
- `temp` : surface air temperature [K]
- `slp` : sea level pressure [hPa]
- `ua850` : zonal wind at 850 hPa [m/s]
- `va850` : meridional wind at 850 hPa [m/s]
- `ta850` : air temperature at 850 hPa [K]
- `hus850` : specific humidity at 850 hPa [kg/kg]
- `zs` : surface elevation [m], static

### High-resolution grid: 0.05 degree, size 50×50
Variables:
- `rain` : precipitation [mm/hr], **target variable**
- `t` : surface air temperature [K]
- `zs` : surface elevation [m], static

Important structural fact:
- each 10×10 coarse grid cell corresponds exactly to a 5×5 block in the 50×50 grid.

### 2.2 Training and evaluation periods

- training years: **1994–1998**
- evaluation period: **JJA 2003**
- cadence: **6-hourly**
- target is the **preceding 1-hour accumulated precipitation**
- evaluation set has **368 time steps**

### 2.3 Official metric

The competition score is:
- **RMSE of precipitation**
- computed in **raw mm/hr space**
- aggregated over **all grid cells** and **all evaluation time steps**
- **zero precipitation is included directly**
- no transform is used in the official score

### 2.4 Important challenge rule

Do **not** inspect, visualize, statistically analyze, or infer properties of the hidden evaluation dataset before submission.  
All internal validation must be done using training years only.

---

## 3. Current scientific understanding of the dataset

## 3.1 Most plausible interpretation

At first glance, the LR and HR precipitation fields may look weakly correlated or even “unpaired”, because HR rain sometimes contains spatial structures that are not obvious in LR rain.

However, after looking at other variables, especially temperature, it appears much more plausible that:

- LR and HR data are **paired in time**,
- the grids are physically nested,
- but **precipitation is not a simple degraded/downsampled version** of the HR target.

So the best framing is:

> This is **not** classical synthetic super-resolution.
> It is a **paired conditional precipitation downscaling** problem with substantial subgrid uncertainty and likely forecast-to-truth mismatch.

In other words:

- `temp`, `slp`, `winds`, `humidity`, and `topography` likely carry information about HR rain
- LR rain alone is **not sufficient**
- the mapping from LR state to HR rain is likely **multimodal / under-determined**

This is exactly why a purely deterministic rain-only regression model is likely to look blurry or collapse toward weak rainfall.

---

## 4. Why a stochastic / generative model is justified

The most important observation is:

- there are cases where HR rain shows localized nonzero structure,
- while LR rain is near-zero or much weaker in the same broad region,
- yet other LR state variables may still indicate favorable conditions for precipitation.

So the conditional mapping
\[
p(y^{HR}_{rain} \mid x^{LR}_{all\ channels})
\]
is likely broad or multimodal.

A deterministic MSE-only model tends to learn something close to the conditional mean:
\[
\mathbb{E}[y^{HR}\mid x^{LR}]
\]
and this can become spatially diffuse, low-amplitude, or overly smooth.

That is why the first serious research model should include a **stochastic generative component**.

However, because the official competition score is **RMSE**, the final system still needs a strong **mean prediction**. So the practical goal is:

- use a stochastic model to learn realistic fine-scale HR structure and uncertainty,
- but train it in a way that keeps the **ensemble mean** competitive under RMSE.

This is exactly the logic behind Harris et al.

---

## 5. Key literature anchor: Harris et al. (2022)

Paper:
**A Generative Deep Learning Approach to Stochastic Downscaling of Precipitation Forecasts**

### 5.1 What they did

They built a **conditional GAN** and **VAE-GAN** for precipitation downscaling from coarse forecast fields to high-resolution radar truth.

Their setup is very relevant because they explicitly say the task is not just pure super-resolution:
- the input forecast and target truth come from different sources,
- the model must both:
  - add fine-scale structure,
  - and correct forecast error.

### 5.2 Their inputs

They used:
- 9 low-resolution forecast variables
- plus high-resolution static geography:
  - land-sea mask
  - orography

### 5.3 Their target

- high-resolution precipitation truth

### 5.4 Their loss design

Their conditional WGAN-GP used:
- adversarial discriminator loss
- gradient penalty
- **ensemble-mean content loss**:
  MSE between truth and the **mean of multiple stochastic generator samples**

This is a crucial idea:
- the GAN is allowed to generate diverse outputs,
- but the ensemble mean is still anchored to the target.

### 5.5 Their findings

Broadly:
- **VAE-GAN** slightly won on CRPS
- **GAN** was better calibrated, better on intense rainfall, and had the best ensemble-mean RMSE
- deterministic CNN was blurrier and worse on extremes
- pure super-resolution was much easier than the full forecast-to-truth downscaling problem

### 5.6 Why this matters here

For GeoSciAI2026:
- the official metric is RMSE
- the dataset is much smaller spatially: 10×10 → 50×50
- there is no land-sea mask provided, but HR topography is available
- a Harris-style **conditional WGAN-GP** is a very strong first serious model family

---

## 6. Chosen first model family

## 6.1 Decision

The first serious model to implement is:

> **Conditional WGAN-GP / cGAN inspired by Harris et al. (2022), adapted specifically for GeoSciAI2026**

This is preferred over:
- plain deterministic U-Net
- vanilla ESRGAN
- unconditional diffusion + DPS
- full VAE-GAN
- neural operators as a first try

### Why this is the right starting point

- stochasticity is likely needed
- conditioning on all LR variables is important
- topography is likely crucial
- GAN is simpler and faster to prototype than diffusion
- ensemble-mean content loss can keep performance aligned with RMSE

---

## 7. GeoSciAI-specific formulation

## 7.1 Inputs for v1

Let

- `x_lr_dyn` = dynamic LR variables on 10×10  
  shape: `(B, 7, 10, 10)` if excluding LR `zs`, or `(B, 8, 10, 10)` if including LR `zs`
- `z_hr` = HR topography on 50×50  
  shape: `(B, 1, 50, 50)`
- `y_hr` = HR rain target on 50×50  
  shape: `(B, 1, 50, 50)`

### Recommendation for v1:
Use **all 8 LR channels**, including LR `zs`, and also condition on **HR `zs`**.

So conditioning input effectively includes:
- LR rain
- LR temp
- LR slp
- LR ua850
- LR va850
- LR ta850
- LR hus850
- LR zs
- HR zs

### Main target:
- **HR rain only**

### Not a prediction target in v1:
- HR temperature
- HR topography

HR topography is known exactly and should be treated as conditioning, not prediction.

Optional later:
- add HR temperature as an auxiliary output head during training only

---

## 8. Proposed model architecture (v1)

## 8.1 Generator

A clean first generator:

1. Input LR tensor `(B, 8, 10, 10)`
2. LR stem convolution
3. 3–4 residual blocks at LR scale
4. inject stochastic noise tensor at LR scale
   - e.g. `z ~ N(0,1)` with 4 or 8 channels
5. bilinearly upsample from 10×10 to 50×50
6. concatenate HR topography `(B,1,50,50)`
7. 3–5 residual blocks at HR scale
8. final `1×1` convolution to 1 channel
9. softplus output to enforce nonnegative rainfall

### Why bilinear upsampling instead of transposed convolution
- stable
- simple
- avoids checkerboard artifacts
- scaling factor is fixed and small (×5)

## 8.2 Critic / discriminator

The critic should be conditional.

It should receive:
- candidate HR rain field (real or fake)
- conditioning information from LR variables
- HR topography

Simple first design:
- bilinearly upsample LR channels to 50×50
- concatenate:
  - candidate HR rain
  - upsampled LR conditioning
  - HR topography
- process with convolutional downsampling blocks
- output scalar score

Alternative later:
- separate LR branch + HR branch + fusion

But for v1, simple concatenation is fine.

---

## 9. Output variable and transforms

## 9.1 Network output space

Use a transformed rainfall variable for network stability, but always retain access to raw rain for metrics.

Recommended transform:
\[
T(r) = \log(1 + r)
\]
or
\[
T(r) = \log_{10}(1 + r)
\]

Either is acceptable; `log1p` is simple and standard.

### Store both:
- transformed rain for training
- raw rain for evaluation and submission

## 9.2 Other input normalization

Suggested normalization:
- `rain` channels: `log1p`
- temperature / pressure / humidity / winds:
  - standardize using training-period mean/std
- topography:
  - normalize to `[0,1]` or standardize

Winds should be normalized channel-wise.

All normalization statistics must be computed **using training years only**.

---

## 10. Loss functions

## 10.1 Critic loss

Use Wasserstein GAN with gradient penalty:
\[
L_D
=
\mathbb{E}[D(y_{real},c)]
-
\mathbb{E}[D(y_{fake},c)]
+
\gamma \cdot GP
\]

with typical choice:
- `gamma = 10`

## 10.2 Generator loss

For v1:
\[
L_G
=
L_{adv}
+
\lambda_{raw} \cdot \text{MSE}(y_{raw}, \bar y_{raw})
+
\lambda_{log} \cdot \text{MSE}(T(y), T(\bar y))
\]

where:
- `L_adv = - E[D(y_fake,c)]`
- `\bar y` = mean over `K` stochastic samples for the same conditioning input

### Important:
The content term should be computed on the **ensemble mean**, not on each single sample.

This preserves stochasticity while anchoring the mean forecast.

## 10.3 Initial recommended settings

Start with:
- `gamma = 10`
- critic steps per generator step = `5`
- ensemble size for content term = `4` or `8`
- `lambda_raw` dominant
- `lambda_log` smaller but nonzero

Reason:
- official score is raw-space RMSE
- log-space helps rare/extreme rain not get ignored

### Optional later additions
- wet/dry BCE term
- focal loss for rain occurrence
- spectral regularization
- coarse consistency penalty

But keep v1 simple.

---

## 11. Training-data strategy

## 11.1 Do not use random patches at first

Unlike Harris, our domain is tiny:
- LR = 10×10
- HR = 50×50

So for v1:
- train on full fields, not spatial crops

## 11.2 But do rebalance rainy samples

Because precipitation is sparse, uniform time-step sampling may bias training toward dry scenes.

So compute a raininess score for each time step, for example:
- HR rainy fraction above threshold
- HR max rain
- HR total rain sum

Then oversample rainier examples.

### Suggested simple binning strategy
Bin each time step into 4 classes based on HR raininess:
- mostly dry
- light rain
- moderate rain
- heavy/extreme rain

Then sample with weights favoring the wetter bins.

This idea is strongly supported by Harris et al.

---

## 12. Validation strategy

## 12.1 Internal split

Use training years only.

Recommended split:
- train: 1994–1997
- val_full: all of 1998
- val_summer: JJA 1998

### Why JJA validation matters
The official test period is JJA 2003 only, so a summer-specific validation split is essential.

## 12.2 Main validation metric

Primary checkpoint-selection metric:
- **RMSE of ensemble mean in raw rain space on JJA 1998**

Secondary diagnostics:
- full-year 1998 RMSE
- visual realism
- rain occurrence frequency
- heavy-rain skill
- spatial spectra
- calibration of generated members

Because this is a GAN, “last epoch” is not automatically best.
Save many checkpoints and select based on validation.

---

## 13. Deterministic baseline

Even though the main direction is generative, we still need a deterministic baseline.

Implement:
- same generator backbone
- remove noise
- no critic
- optimize MSE / mixed raw+log loss

This is important because:
- it tells us how much the adversarial/stochastic part helps
- it gives a sanity-check benchmark
- it is useful for debugging data pipelines

---

## 14. Suggested experiment order

## Phase 0 — data and infrastructure
1. verify data loading
2. verify shapes and time indexing
3. compute normalization stats
4. generate quick plots
5. create train/val splits
6. write evaluation scripts for raw-space RMSE

## Phase 1 — deterministic backbone
1. implement deterministic ResUNet-like model
2. train on HR rain only
3. verify nontrivial learning
4. inspect outputs

## Phase 2 — conditional WGAN-GP v1
1. implement conditional generator
2. implement critic
3. implement gradient penalty
4. add ensemble-mean content loss
5. train single-GPU
6. select checkpoints by JJA-1998 ensemble-mean RMSE

## Phase 3 — ablations
1. no HR topography
2. no LR rain
3. only LR rain
4. different rainy-sample weighting
5. different noise dimensions
6. different content-loss weights

## Phase 4 — optional improvements
1. temporal context: use `t-1, t, t+1`
2. auxiliary HR temperature head
3. residual stochastic refinement
4. conditional diffusion model
5. coarse consistency constraints

---

## 15. Risks and pitfalls

## 15.1 Main scientific risk
GAN may generate visually plausible rain that does not improve RMSE enough.

Mitigation:
- strong ensemble-mean content loss
- checkpoint selection based on raw RMSE
- compare against deterministic baseline

## 15.2 Main technical risk
GAN training instability.

Mitigation:
- single-GPU first
- frequent checkpointing
- strong logging
- overfit small subset before full runs
- keep architecture modest

## 15.3 Main data risk
The model may learn climatology or topography too strongly and ignore dynamic inputs.

Mitigation:
- run ablations removing LR rain / removing HR topography
- inspect conditional sensitivity
- compare dry vs rainy event behavior

## 15.4 Main evaluation risk
Optimizing only for visual realism can hurt competition score.

Mitigation:
- always track raw-space validation RMSE of the ensemble mean

---

## 16. Initial repo restructuring suggestion

Current root contents:
- `lr_data/`
- `hr_data/`
- `sample_codes/`
- `cGAN-main/`
- `papers/`

Recommended target structure (with a .gitignore too):

```text
GeoSciAI2026/
  README.md
  PROJECT_CONTEXT.md
  data/
    raw/
      lr_data/
      hr_data/
    processed/
    splits/
    stats/
  sample_codes/
  references/
    cGAN-main/
    papers/
  src/
    geosci/
      data/
        dataset.py
        preprocess.py
        normalize.py
        split.py
      models/
        blocks.py
        generator.py
        critic.py
        deterministic.py
      losses/
        wgan_gp.py
        content.py
      train/
        train_det.py
        train_gan.py
        validate.py
        checkpoint.py
      eval/
        metrics.py
        plots.py
        submit.py
      utils/
        config.py
        io.py
        seed.py
        logging.py
  configs/
    det_v1.yaml
    gan_v1.yaml
    gan_v1_jja.yaml
  scripts/
    inspect_dataset.py
    compute_stats.py
    make_splits.py
    run_train_det.sh
    run_train_gan.sh
  notebooks/