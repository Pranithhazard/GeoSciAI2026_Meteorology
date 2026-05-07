````markdown
# GeoSciAI2026 Pixel-Space Residual Diffusion Plan

## 1. Purpose of this branch

We are pivoting from the latent branch to a **direct pixel-space conditional residual diffusion model** for HR precipitation downscaling.

The reason is clear from previous experiments:

- Direct LR→HR deterministic/GAN/TRU-NET-style models learned smooth conditional means and failed to recover sparse localized HR rain structures.
- Stage-1 HR-rain autoencoders reconstructed HR rain very well from true posterior latents.
- Stage-2 LR→latent regressors and conditional latent diffusion failed: generated latents decoded into weak, smooth, under-amplified rain fields.
- The frozen decoder was not the bottleneck, because posterior-decoded fields remained good.
- The likely bottleneck was that the learned continuous latent space was reconstructive but not sufficiently generative/predictable from LR meteorology.

So the new branch should avoid the fragile chain:

```text
LR meteorology -> generated latent -> frozen decoder -> HR rain
````

and instead train directly in HR rain image/state space:

```text
LR meteorology + HR topography + base prediction + diffusion noise -> HR rain correction
```

The target HR grid is only `50 x 50`, so pixel-space diffusion is computationally feasible.

---

## 2. External reference repos

Two external repos are now available in the working codebase.

### 2.1 Primary scientific reference: NVIDIA PhysicsNeMo CorrDiff

Use this repo primarily for **design inspiration**, not as a dependency to install or copy wholesale.

Relevant location:

```text
physicsnemo/examples/weather/corrdiff/
```

Why it matters:

CorrDiff follows the exact high-level idea we want:

```text
deterministic regression prediction
+
diffusion-based correction / stochastic refinement
```

This is close to our intended GeoSciAI model:

```text
base log-rain prediction
+
pixel-space residual diffusion corrector
```

What Codex should inspect:

* how CorrDiff separates regression and diffusion stages
* how the diffusion model is conditioned on coarse/large-scale inputs
* how CorrDiff-Mini simplifies the full workflow
* how training/evaluation scripts are organized
* how the regression output is used by the diffusion stage

What Codex should NOT do:

* do not install the full PhysicsNeMo framework unless strictly needed
* do not port large SongUNet/EDM architecture blindly
* do not copy dataset abstractions directly
* do not make the GeoSciAI implementation dependent on the full NVIDIA stack

Use CorrDiff as the **scientific blueprint**.

---

### 2.2 Lightweight DDPM implementation reference: lucidrains/denoising-diffusion-pytorch

Use this repo mainly for **DDPM mechanics and compact PyTorch implementation patterns**.

Why it matters:

It contains clean PyTorch references for:

* DDPM noise schedule logic
* `q_sample`
* epsilon-prediction training
* reverse sampling loops
* DDIM/DDPM-style sampling
* U-Net time embeddings
* compact diffusion model organization

What Codex should inspect:

* `GaussianDiffusion`
* `Unet`
* timestep embedding implementation
* noise schedule helpers
* sampling functions
* EMA handling if useful

What Codex should NOT do:

* do not use the repo as a black-box trainer
* do not force our data into image-folder assumptions
* do not copy its unconditional image-generation interface directly
* do not ignore our precipitation-specific normalization/evaluation logic

Use lucidrains as the **mechanical DDPM reference**, while implementing a custom GeoSciAI conditional residual diffusion model.

---

## 3. Core model idea

We want to model HR precipitation in transformed space.

Let:

```text
y_raw = HR rain in mm/hr
s = normalized log1p(y_raw)
```

where:

```text
s = (log1p(y_raw) - mean_lograin_train) / std_lograin_train
```

First train or reuse a deterministic base predictor:

```text
base = f_base(LR meteorology, HR topography)
```

where:

```text
base ≈ s
```

Then define the residual:

```text
residual = s - base
```

The diffusion model learns the conditional distribution of this residual:

```text
p(residual | LR meteorology, HR topography, base)
```

At sampling time:

```text
sampled_residual ~ diffusion(condition)
s_hat = base + sampled_residual
y_hat_raw = expm1(unnormalize(s_hat))
```

Clamp final rain to be nonnegative.

---

## 4. Why residual diffusion instead of direct full-field diffusion?

A plain conditional DDPM could learn:

```text
p(s | LR meteorology, HR topography)
```

But residual diffusion is preferred for the first serious pixel-diffusion attempt because:

1. The deterministic base predictor can capture the broad conditional mean.
2. The diffusion model can focus on what the base misses:

   * sparse structure
   * local intensification
   * fine-scale event morphology
   * stochastic uncertainty
3. This is directly aligned with CorrDiff-style thinking:

   * regression gives a mean estimate
   * diffusion corrects and sharpens it
4. It should be easier than asking diffusion to learn the entire HR rain field from scratch.

So the recommended first branch is:

```text
GeoPixelCorrDiff-v1 = deterministic base predictor + residual DDPM corrector
```

---

## 5. Stage P0: deterministic base predictor

### 5.1 Purpose

Train or reuse a deterministic model that predicts normalized HR log-rain:

```text
x_lr, z_hr -> base_s
```

This model does not need to be perfect.

Its job is to provide a coarse conditional anchor for diffusion.

### 5.2 Inputs

Use:

```text
LR meteorology temporal window
HR topography
optional LR rain
```

Recommended first default:

```text
T_in = 8
use_lr_rain = true
```

That means previous 48 hours of 6-hourly LR fields.

Use LR rain in the first pixel-diffusion run because the diffusion model can learn to correct it rather than merely copy it. Keep no-LR-rain as an ablation.

### 5.3 Target

The deterministic base predictor should target:

```text
s = normalized log1p(HR rain)
```

not raw rain.

### 5.4 Architecture

Keep this simple.

Acceptable first base model:

* upsample LR fields to `50 x 50`
* stack temporal LR fields as channels
* concatenate HR topography
* use a compact conditional U-Net / ResUNet
* output one channel: normalized log-rain base prediction

This can reuse existing code from previous deterministic or TRU-NET-style models if convenient.

### 5.5 Loss

For P0, use:

```text
L_base = L1_or_Huber(base_s, s)
```

Optionally add MSE.

Do not overcomplicate P0.

The diffusion stage is the main new experiment.

---

## 6. Stage P1: pixel-space residual DDPM

### 6.1 Target

Compute:

```text
s_true = normalized log1p(HR rain)
base_s = deterministic base prediction
r = s_true - base_s
```

Recommended stabilization:

```text
r_std = (r - residual_mean_train) / residual_std_train
```

Train diffusion on `r_std`.

At sampling:

```text
r_hat = unstandardize(sampled_r_std)
s_hat = base_s + r_hat
rain_hat = expm1(unnormalize_lograin(s_hat))
rain_hat = clamp(rain_hat, min=0)
```

This residual standardization should improve DDPM stability.

### 6.2 Diffusion target

For the first implementation:

```text
prediction_type = epsilon
loss = MSE(predicted_epsilon, true_epsilon)
```

Do **not** use wet loss in the first run.

Do **not** add complicated event-aware auxiliary losses yet.

Optional later:

```text
L = L_epsilon + lambda_x0 * L1(x0_pred, x0_true)
```

But first run should be clean:

```text
L = L_epsilon
```

### 6.3 Forward process

Given clean residual target `r_std`:

```text
t ~ Uniform({0, ..., T-1})
epsilon ~ N(0, I)
r_t = sqrt(alpha_bar_t) * r_std + sqrt(1 - alpha_bar_t) * epsilon
```

Denoiser predicts:

```text
epsilon_hat = model(r_t, t, condition)
```

Loss:

```text
MSE(epsilon_hat, epsilon)
```

### 6.4 Reverse process

At inference:

1. compute deterministic base prediction `base_s`
2. initialize residual noise:

```text
r_T ~ N(0, I)
```

3. denoise using the conditional U-Net:

```text
r_T -> r_0
```

4. unstandardize residual:

```text
r_hat = r_0 * residual_std + residual_mean
```

5. reconstruct:

```text
s_hat = base_s + r_hat
y_hat = expm1(s_hat * std_lograin + mean_lograin)
y_hat = clamp(y_hat, min=0)
```

---

## 7. Conditioning design

The diffusion denoiser receives:

```text
noisy residual r_t
diffusion timestep t
conditioning information c
```

Conditioning `c` should include:

1. LR meteorology temporal window
2. LR rain by default
3. HR topography
4. deterministic base prediction

### 7.1 Simplest first conditioning implementation

For v1, keep conditioning simple and robust.

#### LR temporal condition

Take LR sequence:

```text
x_lr_seq: (B, T, C, 10, 10)
```

Upsample each LR frame to HR grid:

```text
x_lr_up: (B, T, C, 50, 50)
```

Then stack time into channels:

```text
x_lr_cond: (B, T*C, 50, 50)
```

For example:

```text
T = 8
C = 8 if LR rain included
T*C = 64 channels
```

This is high but manageable for `50 x 50`.

#### Static and base condition

Concatenate:

```text
HR topography: (B, 1, 50, 50)
base_s:        (B, 1, 50, 50)
```

#### Denoiser input channels

The denoiser input at the first layer can be:

```text
concat([
    noisy_residual,   # 1 channel
    base_s,           # 1 channel
    hr_topography,    # 1 channel
    x_lr_cond         # T*C channels
])
```

The model still predicts only:

```text
epsilon_hat: (B, 1, 50, 50)
```

This simple concatenation conditioning should be implemented first.

### 7.2 Later conditioning improvements

Only after v1 works:

* separate LR temporal encoder
* ConvGRU conditioning branch
* multi-scale conditioning injection into U-Net blocks
* FiLM conditioning from LR features
* cross-attention is unnecessary for v1

Do not overengineer conditioning in the first implementation.

---

## 8. Denoising U-Net design

Use a compact 2D U-Net operating at `50 x 50`.

Suggested rough configuration:

```text
input_channels  = 1 + 1 + 1 + T*C
output_channels = 1
base_channels   = 32 or 64
channel_mults   = [1, 2, 4]
num_res_blocks  = 2
attention        = optional bottleneck only
dropout          = 0.0 to 0.1
```

Must include:

* sinusoidal timestep embedding
* timestep embedding injected into ResBlocks
* group normalization or batch-independent normalization
* skip connections
* final output channel = predicted epsilon

Reference lucidrains for:

* timestep embedding
* DDPM U-Net block patterns
* sampling loop patterns

But keep the architecture smaller and custom for GeoSciAI.

---

## 9. Noise schedule and sampling

### 9.1 Training schedule

Start with:

```text
num_timesteps = 1000
beta_schedule = cosine or linear
prediction_type = epsilon
```

If using lucidrains as reference, inspect how cosine schedule is implemented.

For v1, either cosine or linear is fine. Cosine often works better, but avoid making this the main focus.

### 9.2 Validation sampling

Use DDIM-style fast sampling for validation if implemented.

Recommended:

```text
validation_sampling_steps = 50
fixed_seed = true
num_samples_per_condition = 4 or 8
```

For early training diagnostics, even:

```text
num_samples_per_condition = 1
```

is acceptable to save time.

But final validation should report both:

```text
single-sample metrics
ensemble-mean metrics
```

### 9.3 DDPM vs DDIM

Implement only what is simple first.

Minimum acceptable v1:

* DDPM ancestral sampling

Better v1:

* DDPM ancestral sampling
* DDIM sampling with configurable steps

Use lucidrains repo as reference if needed.

---

## 10. Data normalization

### 10.1 HR rain target

Compute training statistics using train years only.

```text
lograin = log1p(HR rain)
mean_lograin = train mean
std_lograin = train std
s = (lograin - mean_lograin) / std_lograin
```

Store these stats.

### 10.2 Residual target

After base predictor is trained, generate base predictions for train/val.

Then compute:

```text
r = s_true - base_s
residual_mean = train mean of r
residual_std = train std of r
r_std = (r - residual_mean) / residual_std
```

Store residual stats.

### 10.3 Inputs

Use existing normalization logic for LR variables:

* LR rain: `log1p` then standardize
* other LR meteorological variables: standardize
* topography: min-max or standardized, consistent with current codebase

Use training years only for all stats.

---

## 11. Training workflow

### 11.1 Phase P0

Train base predictor.

Outputs:

```text
saved_models/pixel_corrdiff_base/
work/experiments/pixel_corrdiff_base/
```

Save:

* checkpoint
* config
* normalization stats
* validation metrics
* prediction cache if useful

### 11.2 Phase P1 preprocessing/cache

Use the frozen base predictor to generate base predictions for:

* train split
* full 1998 validation
* JJA 1998 validation

Then compute residuals and residual normalization.

This can be done on the fly or cached.

Recommended first:

```text
cache base predictions and residual targets
```

because it simplifies diffusion training and removes one moving part.

### 11.3 Phase P1 training

Train residual diffusion model.

Every epoch/log interval report:

* epsilon MSE train loss
* validation sampled RMSE in raw rain space
* validation sampled RMSE in normalized log-rain space
* ensemble mean RMSE if using multiple samples
* max rain bias
* wet fraction bias
* occurrence F1

Do not rely only on epsilon loss.

Epsilon loss can improve while sampled rain remains poor.

---

## 12. Evaluation protocol

For each validation scene, produce:

1. true HR rain
2. deterministic base prediction
3. one diffusion sample
4. ensemble mean of diffusion samples
5. absolute error maps
6. signed error maps
7. residual sample maps

Metrics:

```text
full-1998 RMSE
JJA-1998 RMSE
wet F1 at 0.1 mm/hr
wet fraction bias
max-rain bias
95th percentile bias
99th percentile bias
99.5th percentile bias
heavy-rain RMSE for target > 1 mm/hr
heavy-rain RMSE for target > 5 mm/hr
```

Optional but recommended later:

```text
FSS at thresholds 0.1, 1, 5, 10 mm/hr
radially averaged spectrum
block-mean consistency with LR rain
```

The key visual question:

> Are samples sparse and localized like HR rain, or still broad and smooth like previous models?

The key numerical question:

> Does the ensemble mean match or improve RMSE relative to the deterministic base and previous direct models?

---

## 13. First experiment configs

Suggested configs:

```text
configs/pixel_base_lograin_v1.yaml
configs/pixel_resdiff_v1.yaml
configs/pixel_resdiff_v1_no_lrrain.yaml
configs/pixel_direct_ddpm_v1.yaml
```

But implement in this order:

1. `pixel_base_lograin_v1`
2. `pixel_resdiff_v1`
3. `pixel_resdiff_v1_no_lrrain`
4. `pixel_direct_ddpm_v1` only as comparison

---

## 14. Suggested new files/modules

Possible structure:

```text
src/geosci/models/pixel_base_unet.py
src/geosci/models/pixel_diffusion_unet.py
src/geosci/diffusion/ddpm.py
src/geosci/diffusion/schedules.py
src/geosci/diffusion/sampling.py
src/geosci/train/train_pixel_base.py
src/geosci/train/train_pixel_resdiff.py
src/geosci/eval/eval_pixel_resdiff.py
src/geosci/data/pixel_diffusion_dataset.py
src/geosci/utils/rain_transforms.py
```

If existing equivalents already exist, reuse them.

Do not duplicate precipitation helpers unnecessarily.

---

## 15. Implementation guidance from downloaded repos

### 15.1 How to use PhysicsNeMo CorrDiff locally

Ask Codex to inspect:

```text
physicsnemo/examples/weather/corrdiff/
```

Focus on:

* separation of regression model and diffusion model
* how correction diffusion is formulated
* training script organization
* custom dataset adaptation ideas
* inference and evaluation flow

Do not import PhysicsNeMo into our main code unless absolutely necessary.

### 15.2 How to use lucidrains DDPM locally

Ask Codex to inspect:

```text
denoising-diffusion-pytorch/
```

Focus on:

* `GaussianDiffusion`
* `Unet`
* beta schedule
* `q_sample`
* `p_sample`
* `p_sample_loop`
* DDIM if available
* time embedding

Borrow/adapt the DDPM mechanics into our own small `src/geosci/diffusion/` utilities.

Do not force the lucidrains trainer or image dataset interface onto our project.

---

## 16. Critical pitfalls to avoid

### 16.1 Do not train diffusion on raw rain

Raw rain is sparse and heavy-tailed.

Use normalized `log1p(rain)`.

### 16.2 Do not forget residual standardization

Diffusion should see a reasonably normalized target.

If training on residuals:

```text
r_std = (r - residual_mean) / residual_std
```

### 16.3 Do not judge by epsilon loss only

Sampled output quality matters.

Log raw-space validation metrics regularly.

### 16.4 Do not overcomplicate v1 conditioning

Start with simple concatenation conditioning.

Only add ConvGRU / FiLM / multiscale injection if v1 fails or underuses condition.

### 16.5 Do not make the base predictor too central psychologically

The base predictor can be imperfect.

The diffusion model is meant to correct it.

But if the base predictor is completely useless, residual diffusion may struggle.

### 16.6 Do not expect single-sample RMSE to beat deterministic RMSE immediately

Diffusion is stochastic.

Compare:

* single sample: realism / structure
* ensemble mean: RMSE
* ensemble spread: uncertainty

---

## 17. Minimal first-run specification

The first working implementation should be:

```text
Name:
  GeoPixelCorrDiff-v1

Base:
  deterministic U-Net predicting normalized log1p(HR rain)

Diffusion:
  pixel-space residual DDPM

Target:
  standardized residual:
    r = normalized_lograin_true - normalized_lograin_base

Condition:
  noisy residual r_t
  timestep t
  upsampled temporal LR meteorology
  LR rain included
  HR topography
  base prediction

Loss:
  epsilon MSE only

Sampling:
  DDPM or DDIM
  fixed seed validation
  1 sample for quick diagnostics
  4-8 samples for final validation

Output:
  raw rain after:
    residual unstandardization
    add base
    lograin unnormalization
    expm1
    clamp >= 0
```

---

## 18. Next ablation order

After v1 runs:

1. residual diffusion vs deterministic base only
2. with LR rain vs without LR rain
3. residual diffusion vs direct conditional DDPM on normalized log-rain
4. epsilon-only loss vs epsilon + small x0 L1
5. simple input concatenation vs multiscale conditioning injection

Do not start with all ablations at once.

---

## 19. What would count as success?

This branch is successful if:

* samples are visibly more sparse and HR-like than previous direct models
* samples recover stronger localized peaks rather than weak broad drizzle
* ensemble mean matches or improves previous validation RMSE
* event-conditioned plots show meaningful structure near observed HR events
* diffusion adds useful detail beyond the deterministic base

The first goal is not perfection.

The first goal is to escape the smooth, weak, under-amplified failure mode.

---

## 20. Recommended Codex task framing

The coding agent should first create an implementation plan before editing.

It should:

1. Inspect current GeoSciAI codebase:

   * data loaders
   * normalization helpers
   * precipitation losses
   * existing U-Net/TRU-NET/direct models
   * evaluation scripts
2. Inspect downloaded PhysicsNeMo CorrDiff example.
3. Inspect downloaded lucidrains DDPM repo.
4. Propose a minimal GeoPixelCorrDiff-v1 implementation plan.
5. Implement P0 base predictor if no suitable one exists.
6. Implement P1 residual DDPM utilities and model.
7. Add configs and training/evaluation scripts.
8. Run smoke tests on a tiny subset.
9. Only then launch full training.

---

## 21. Bottom line

The next serious branch should be:

> **direct pixel-space residual diffusion on normalized log-rain, CorrDiff-style, with epsilon-prediction DDPM as the first implementation.**

Use:

* PhysicsNeMo CorrDiff for the design idea,
* lucidrains DDPM for the diffusion mechanics,
* existing GeoSciAI precipitation helpers for data, transforms, and evaluation.

Do not overengineer v1.

Get one clean residual DDPM working first.


