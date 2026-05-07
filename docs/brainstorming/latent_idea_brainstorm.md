# Stage-1 Plan for GeoSciAI2026: β-VAE / KL Autoencoder for HR Rain Manifold Learning

## 1. Goal of this branch

This branch is **Stage 1** of a larger 3-stage plan:

1. **Train a precipitation-aware β-VAE / KL autoencoder on HR rain fields alone**
2. If reconstructions are promising, train a cheap conditional latent predictor / CVAE baseline
3. Then train a **conditional latent diffusion model** in the learned latent space

The immediate goal is **not** to solve the full LR→HR task yet.

The immediate goal is:

> Can we learn a compact latent manifold for HR precipitation fields such that the decoder can accurately reconstruct sparse, localized, sharp HR rain morphology?

If the answer is no, then stage 2 and stage 3 are not worth implementing yet.

---

## 2. Recommended external code references to keep locally

## Primary reference repo
### `gaozhihan/PreDiff`
Use this as the **main conceptual and structural reference**.

Why it matters:
- official precipitation latent diffusion repo
- explicitly uses **2-stage training**
  - stage 1: frame-wise VAE
  - stage 2: latent diffusion
- PyTorch-based
- most aligned with our intended long-term roadmap

What to borrow:
- high-level two-stage logic
- VAE stage organization
- latent-first forecasting philosophy
- code organization for “train stage 1, then reuse ckpt in stage 2”

What **not** to copy blindly:
- their nowcasting-specific sequence setup
- their Earthformer latent model
- their SEVIR-specific data handling
- their exact VAE architecture without adaptation

## Secondary implementation repo
### `AntixK/PyTorch-VAE`
Use this as the **best practical β-VAE implementation reference**.

Why it matters:
- modern PyTorch
- reproducible
- includes β-VAE and VQ-VAE implementations
- good for encoder/decoder / KL loss scaffolding
- much cleaner and more current than older standalone β-VAE repos

What to borrow:
- clean β-VAE module structure
- KL objective organization
- config patterns
- model API style

## Conceptual objective reference
### `1Konny/Beta-VAE`
Use this as a **light conceptual reference only**.

Why it matters:
- very direct implementation of classic β-VAE
- includes both:
  - Higgins-style β objective
  - Burgess-style capacity-controlled objective

What to borrow:
- idea of β scheduling / capacity control
- objective naming and interpretation

What **not** to copy:
- old PyTorch version
- old training scripts
- old project structure

## Optional auxiliary references
### `OpenEarthLab/CasCast`
Useful as context for:
- deterministic + probabilistic decoupling
- precipitation-specific latent modeling
- autoencoder usage before probabilistic latent model

### `DSIP-FBK/DiffScaler`
Useful as context for:
- downscaling-specific latent diffusion project structure
- Lightning / Hydra organization
- configs / notebooks / pretrained model layout

---

## 3. Stage-1 scientific formulation

We are **not** yet conditioning on LR meteorology.

Stage 1 should focus on the question:

> What latent representation best compresses and reconstructs HR rain morphology?

The autoencoder should therefore be trained on:
- input: `HR rain`
- output: reconstructed `HR rain`

Optional side conditioning:
- `HR topography` can be offered to the decoder as an optional side channel

This is worth testing because topography is fixed, local, and likely important for localization, but the latent should still primarily represent rain morphology.

### Recommended initial ablation switch
- `decoder_use_hr_topography = false`
- `decoder_use_hr_topography = true`

---

## 4. Recommended stage-1 model

## 4.1 Core choice
Start with a **continuous latent β-VAE / KL autoencoder**, not VQ-VAE.

Reason:
- more natural for later latent DDPM
- smoother latent geometry
- less brittle optimization
- easier first test of whether the HR rain manifold can be learned at all

## 4.2 Decoder should be precipitation-aware
Do **not** use a single regression head.

The decoder should output:
- `occurrence_logits`
- `amount_log`

Then reconstruct:
- `occ_prob = sigmoid(occurrence_logits)`
- `amount_log_pos = softplus(amount_log_head)`
- `amount_raw = expm1(amount_log_pos)`
- `rain_recon = occ_prob * amount_raw`

This is essential because:
- HR rain is sparse and zero-inflated
- one-head regression tends to blur or drizzle
- this keeps stage 1 aligned with what we already learned from the failed direct models

---

## 5. Suggested architecture for GeoSciAI Stage 1

Because the field is only `50 x 50`, keep the architecture modest and clean.

## 5.1 Encoder
Suggested encoder:
- conv stem
- 3 or 4 downsampling conv/residual stages
- final spatial bottleneck small enough to compress meaningfully
- project to:
  - `mu`
  - `logvar`

### Example rough design
Input: `(B, 1, 50, 50)` or `(B, 1/2, 50, 50)` depending on whether topo is injected at encoder input

Possible widths:
- 32
- 64
- 128
- 128

Latent options:
- spatial latent tensor, e.g. `(B, C_lat, 7, 7)` or `(B, C_lat, 6, 6)`
- OR flattened vector latent

### Recommendation
Prefer a **spatial latent tensor**, not a fully collapsed vector, because:
- rain morphology is spatial
- later latent diffusion can work more naturally on latent feature maps
- spatial latent keeps decoder easier

## 5.2 Decoder
Mirror the encoder with:
- upsampling + conv/residual blocks
- final two heads:
  - occurrence
  - amount

Optional side channel:
- concatenate `HR topography` at decoder input or at one intermediate decoder stage

### Recommendation
Start with:
- topo concatenated only in decoder, not encoder
- this keeps latent focused on rain rather than static geography

---

## 6. Loss design

The first stage should use a **precipitation-aware β-VAE objective**.

## 6.1 Reconstruction loss
Use four terms:

### A. Occurrence loss
Weighted BCE or focal BCE on:
- target wet mask: `rain >= 0.1 mm/hr`

### B. Amount loss
Masked Huber or masked L1 on:
- `log1p(rain)`
- only on wet pixels

### C. Raw-space field loss
MSE or Huber on final reconstructed rain in raw `mm/hr`

### D. Log-space field loss
MSE on `log1p(reconstructed rain)` vs `log1p(true rain)`

## 6.2 KL regularization
Use a β-weighted KL term:

\[
L = L_{\text{recon}} + \beta \, KL(q(z|x)\,\|\,N(0,I))
\]

### Important recommendation
Do **not** use a fixed large β from epoch 1.

Use either:
- **β warmup / KL annealing**
- or **capacity-controlled Burgess-style objective**

Because:
- if KL is too strong too early, reconstructions will collapse or become overly smooth
- stage 1 must first prove it can reconstruct sparse HR rain morphology

### Recommended initial strategy
Implement both options behind a config flag:

- `kl_mode: beta`
- `kl_mode: capacity`

and default to:
- `capacity` or gentle warmup

---

## 7. Strong recommendation on training strategy

## 7.1 First do a no-KL smoke test
Before true β-VAE training, do a short deterministic autoencoder run with:
- same encoder/decoder
- no stochastic sampling
- no KL

Reason:
- verify architecture can reconstruct sparse HR rain at all
- if even the plain autoencoder is too blurry, the issue is architectural or loss-related, not latent regularization

This is **not** a separate baseline project.
It is a stage-1 sanity check.

## 7.2 Then turn on KL / β-VAE
Once the plain autoencoder is reconstructing reasonably:
- enable KL
- start with small β or capacity warmup
- monitor reconstruction degradation carefully

---

## 8. Metrics for stage 1

Do not evaluate only by RMSE.

Stage 1 should be judged by whether the reconstructed fields preserve the **morphology** of HR rain.

Track:

### Primary
- full-1998 reconstruction RMSE
- JJA-1998 reconstruction RMSE

### Secondary
- wet-area fraction bias
- max-rain bias
- 95th / 99th percentile intensity bias
- wet-pixel masked MAE in log space
- occurrence precision / recall / F1
- visual inspection of sparse localization

### Important
For stage 1, morphology matters more than a tiny RMSE gain.

If the reconstructions are still broad and diffuse, stage 1 is not yet successful.

---

## 9. When to add adversarial sharpening

Do **not** add a discriminator immediately.

But if the β-VAE reconstructions remain noticeably blurry even after the loss design is working, then the next refinement should be:

- add a **small PatchGAN-style decoder sharpening loss**
- keep the KL latent
- keep precipitation-aware reconstruction heads

This is closer to what PreDiff did in its frame-wise VAE stage:
- VAE + pixelwise loss + adversarial loss
- no perceptual loss because no standard Earth-system perceptual model exists

So:
- first try precipitation-aware β-VAE alone
- only if reconstructions are too smooth, add light adversarial sharpening

---

## 10. Immediate experiment order

### Experiment A0
Plain deterministic precipitation-aware autoencoder
- no KL
- no adversarial loss

Purpose:
- test architecture + losses

### Experiment A1
β-VAE with KL warmup
- no topo side-conditioning

Purpose:
- test whether smooth latent manifold is possible without destroying morphology

### Experiment A2
β-VAE with KL warmup
- decoder_use_hr_topography = true

Purpose:
- test whether fixed terrain helps reconstruction sharply

### Experiment A3
β-VAE with capacity control instead of plain β
- compare against A1

Purpose:
- see whether Burgess-style latent capacity stabilizes reconstruction better

### Experiment A4
If A1–A3 are still blurry:
- β-VAE + light PatchGAN decoder loss

---

## 11. What to inspect inside each external repo

## `PreDiff`
Inspect:
- frame-wise VAE model definition
- how stage 1 is separated from stage 2
- latent tensor shapes
- reconstruction and adversarial training setup
- checkpoint handoff between stages

## `AntixK/PyTorch-VAE`
Inspect:
- β-VAE model class
- loss computation structure
- config patterns
- how latent spatial maps are handled

## `1Konny/Beta-VAE`
Inspect only:
- objective H vs objective B
- capacity scheduling idea
- interpretation of β and latent bottleneck control

## `CasCast`
Inspect:
- how their autoencoder is organized inside the deterministic/probabilistic cascade
- whether any useful precipitation-specific decoder structure can be borrowed

---

## 12. Implementation recommendation for our repo

Suggested new modules:
- `src/geosci/models/hr_rain_beta_vae.py`
- `src/geosci/models/precip_decoder_heads.py`
- `src/geosci/losses/precip_beta_vae_loss.py`
- `src/geosci/train/train_hr_rain_beta_vae.py`
- `src/geosci/eval/eval_hr_rain_autoencoder.py`

Suggested configs:
- `configs/ae_hr_rain_det.yaml`
- `configs/betavae_hr_rain_v1.yaml`
- `configs/betavae_hr_rain_topo.yaml`
- `configs/betavae_hr_rain_capacity.yaml`

---

## 13. Final recommendation

The best next step is:

> implement a **precipitation-aware β-VAE / KL autoencoder** for HR rain fields, using a two-head decoder for occurrence and amount, and evaluate whether the learned latent manifold can reconstruct sparse HR precipitation morphology convincingly.

The **most important external repo** for this next step is:
- `gaozhihan/PreDiff`

The **best implementation utility repo** is:
- `AntixK/PyTorch-VAE`

The **best conceptual β-VAE objective reference** is:
- `1Konny/Beta-VAE`

The **best optional precipitation-specific auxiliary reference** is:
- `OpenEarthLab/CasCast`