# Stage-2 Implementation Brief: Conditional Latent Prior / CVAE Branch for GeoSciAI2026

## 1. Objective

Stage 1 already answered the key prerequisite question:

> a compact latent tensor can reconstruct sparse, localized HR rain morphology well.

The Stage-1 report shows:
- `A0` deterministic AE is the best pure reconstruction model,
- `A1` beta-VAE preserves nearly the same reconstruction under very gentle KL,
- `A2` beta-VAE + decoder-side HR topography appears to yield a more structured and potentially more semantically useful latent space,
- `A3` is over-regularized and should not be the Stage-2 backbone in its current form. :contentReference[oaicite:4]{index=4}

So Stage 2 should now answer the next scientific question:

> Can LR meteorology predict the correct HR-rain latent state better than it could predict HR rain pixels directly?

This stage should therefore implement a **conditional latent prior / CVAE-style model** on top of the frozen Stage-1 latent autoencoder.

---

## 2. Recommended Stage-2 backbone choice

### Primary backbone: `A2`
Use `A2` as the main Stage-2 backbone.

Reason:
- reconstruction remains strong,
- latent channels appear more globally organized / semantically useful,
- decoder-side topography likely frees the latent from carrying static terrain burden,
- that is exactly the kind of factorization we want for a conditional latent prior. :contentReference[oaicite:5]{index=5}

### Control backbone: `A1`
Use `A1` as a controlled ablation backbone.

Reason:
- it is the safest KL-regularized latent space,
- reconstruction is still strong,
- useful to tell whether any Stage-2 benefit is specifically tied to `A2`’s topography-aware factorization rather than just the latent approach itself. :contentReference[oaicite:6]{index=6}

### Reconstruction ceiling reference: `A0`
Keep `A0` only as the best pure reconstruction ceiling, not as the main Stage-2 backbone.

---

## 3. What Stage 2 should be

Stage 2 should **not** start with latent diffusion.

Instead, it should first build a **simpler conditional latent prior / CVAE-style branch**.

The main reason is scientific clarity:

- if LR meteorology cannot land us in the right part of latent space even with a simple prior model,
  then a larger latent DDPM is unlikely to solve the core signal problem cleanly.
- if it can, then latent DDPM becomes much more justified as the next refinement.

This is also consistent with staged latent generative workflows in precipitation modeling:
- train latent compressor first,
- then train latent conditional model second. PreDiff is a strong reference for this staged logic. :contentReference[oaicite:7]{index=7}

---

## 4. Core Stage-2 formulation

Let:

- `x` = LR conditioning inputs
- `y` = HR rain field
- `z` = Stage-1 latent tensor of shape `(8, 7, 7)`

Use the frozen Stage-1 encoder and decoder:

- encoder: `E(y) -> (mu_q, logvar_q)`
- decoder: `D(z, topo?) -> y_hat`

Then train a new LR-conditioned prior network:

- prior network: `P(x) -> (mu_p, logvar_p)`

This means the Stage-2 model learns:
\[
p(z \mid x)
\]
where the target latent distribution is obtained from the frozen Stage-1 encoder on the true HR rain.

### Important shape rule
The prior network must predict:
- `mu_p`: `(B, 8, 7, 7)`
- `logvar_p`: `(B, 8, 7, 7)`

because the frozen decoder expects latent tensors of that shape. :contentReference[oaicite:8]{index=8}

---

## 5. Where LR inputs enter

The LR inputs should enter **only through the new prior network** in the first Stage-2 implementation.

That is the recommended design.

### Do not do this yet
Do not condition the frozen decoder directly on LR meteorology yet.

Reason:
- we want a clean test of whether the latent manifold itself is predictable from LR inputs,
- not another end-to-end direct conditional mapping problem,
- and we do not want to immediately reintroduce the same smoothing pressures that hurt the direct LR->HR models.

### So the first design is:
- frozen encoder
- frozen decoder
- train only `x -> (mu_p, logvar_p)`

---

## 6. What should be frozen

For the first Stage-2 implementation:

### Freeze:
- Stage-1 encoder weights
- Stage-1 decoder weights

### Train:
- the new LR-conditioned prior network only

This is the cleanest and most informative first experiment.

Reason:
- keeps the HR-rain manifold fixed,
- keeps latent target extraction fixed,
- isolates the true Stage-2 question:
  **can LR meteorology predict the latent state?**

Only after this works should we consider optional fine-tuning of the encoder/decoder jointly.

---

## 7. Recommended input design for the prior network

Because the LR->HR map appears underdetermined at one time step, the Stage-2 prior should use **temporal context**.

### Recommended first input
A short causal window of LR fields, e.g.
- `T_in = 8` time steps
- previous 48 hours at 6-hourly cadence

### Channels
Make this configurable:

#### Variant A
- `temp`
- `slp`
- `ua850`
- `va850`
- `ta850`
- `hus850`
- optional `zs_lr`

#### Variant B
Same as A plus:
- `rain`

This should be a config ablation, not a hard-coded choice.

The Stage-1 and dataset reports suggest LR rain is only moderately aligned with HR rain, so whether it helps or hurts should be tested empirically. 

---

## 8. Topography handling in Stage 2

If we build on `A2`, then:

### Must do
Keep topography in the **frozen decoder** exactly as in Stage 1.

### Optional but recommended
Allow the Stage-2 prior network to also receive topography as a static conditioning branch.

Practical recommendation:
- encode HR topography into latent resolution (`50x50 -> 7x7`) with a small conv/downsample branch
- concatenate or fuse it with LR-derived latent features in the prior network

Reason:
- on a single fixed domain, topo is constant and not strictly necessary as a per-sample input,
- but because `A2` latent factorization likely assumes topography-aware decoding, it is reasonable to make topo available to the prior too.

### First implementation choice
Make this a config switch:
- `prior_use_hr_topography: false/true`

Default:
- `true` for `A2`
- `false` still worth testing as an ablation

---

## 9. Stage-2 loss design

The first Stage-2 CVAE-style branch should use **three kinds of losses**.

### A. Latent distribution matching
Match the LR-predicted prior to the HR-encoded posterior.

Use:
\[
KL(q(z|y)\;||\;p(z|x))
\]

where both are diagonal Gaussians:
- `q` comes from the frozen Stage-1 encoder
- `p` comes from the new prior network

### B. Latent mean alignment
Add direct supervision on the posterior mean:
- Huber or L1 between `mu_p` and `mu_q`

This often stabilizes training substantially.

### C. Decoded precipitation loss
Sample from the LR prior:
- `z_p = mu_p + sigma_p * eps`

Then decode through the frozen decoder and compute the same precipitation-aware field losses used in Stage 1:
- occurrence BCE / focal BCE
- masked amount loss
- raw-space field loss
- log-space field loss

### Summary
The first Stage-2 objective should therefore combine:
- latent-space agreement
- decoded field correctness

That is better than using only a latent loss or only a decoded field loss.

---

## 10. Recommended implementation sequence

## Stage 2a.0 — deterministic latent regressor
Before the full stochastic prior, first implement a simpler probe:

- network predicts `z_hat` directly, targeting `mu_q`
- decode `z_hat` through the frozen decoder
- optimize latent loss + decoded field loss

Purpose:
- quick answer to whether LR can predict the latent mean at all
- easier debugging than full stochastic prior

## Stage 2a.1 — Gaussian conditional latent prior
Then implement the actual Stage-2 CVAE-style branch:

- `P(x) -> (mu_p, logvar_p)`
- latent KL to frozen posterior
- sample `z_p`
- decode with frozen decoder
- optimize latent KL + mean alignment + decoded field loss

This should be the main Stage-2 model.

## Stage 2a.2 — A1 vs A2 comparison
Run the same prior on:
- `A2` (primary)
- `A1` (control)

Purpose:
- assess whether `A2`’s apparently more structured latent space really helps LR-conditioned latent prediction

## Stage 2b — only after 2a is informative
Then move to:
- conditional latent diffusion
- same latent backbone
- same decoder

Do not implement Stage 2b until Stage 2a results are clear.

---

## 11. Recommended prior-network architecture

For the first implementation, keep it simple.

### Input
- LR sequence: `(B, T, C, 10, 10)`
- optional HR-topography branch

### Suggested first design
Use a small temporal-spatial encoder such as:

- per-time-step conv stem on `10x10`
- temporal aggregation via:
  - ConvGRU
  - or temporal 1D conv over encoded per-frame features
- spatial projection to `7x7`
- output heads:
  - `mu_p`
  - `logvar_p`

### Simpler fallback
A very simple first model is acceptable:
- stack time into channels
- small CNN on `10x10`
- adaptive pooling to `7x7`
- `1x1` conv heads for `mu_p` and `logvar_p`

This is enough for the first Stage-2 probe.

---

## 12. Open-source repo references Codex should use

### Primary structural reference: `PreDiff`
Use for:
- staged latent workflow
- “train latent compressor first, latent model second”
- checkpoint handoff philosophy
- latent-model training organization

Why:
- PreDiff explicitly describes a two-stage pipeline where the VAE is trained first and the latent model is trained afterward. :contentReference[oaicite:10]{index=10}

### Main implementation utility reference: `PyTorch-VAE`
Use for:
- conditional VAE patterns
- Beta-VAE patterns
- Gaussian latent parameterization
- clean model/loss structuring

Why:
- the repo contains both **Conditional VAE** and **Beta-VAE** implementations in PyTorch. :contentReference[oaicite:11]{index=11}

### Auxiliary systems reference: `CasCast`
Use for:
- staged deterministic/autoencoder/probabilistic separation
- latent-space probabilistic modeling after compression
- practical repo organization ideas

Why:
- CasCast explicitly trains an autoencoder first, compresses data into latent space, and then trains the probabilistic model in latent space. :contentReference[oaicite:12]{index=12}

### Important warning
Do **not** copy any of these repos blindly.
Use them only as:
- architectural reference
- staged-workflow reference
- code-organization reference

The GeoSciAI task is different:
- fixed 10x10 -> 50x50 domain
- sparse HR rain target
- paired LR meteorology conditioning
- frozen Stage-1 latent autoencoder already exists

---

## 13. Suggested files/modules to create

Suggested new modules:

- `src/geosci/models/latent_prior_net.py`
- `src/geosci/models/latent_prior_deterministic.py`
- `src/geosci/losses/latent_prior_loss.py`
- `src/geosci/train/train_latent_prior.py`
- `src/geosci/eval/eval_latent_prior.py`

Suggested configs:

- `configs/stage2_latent_regressor_a2.yaml`
- `configs/stage2_cvae_prior_a2.yaml`
- `configs/stage2_cvae_prior_a1.yaml`
- `configs/stage2_cvae_prior_a2_with_lrrain.yaml`
- `configs/stage2_cvae_prior_a2_no_topo.yaml`

---

## 14. Evaluation for Stage 2

Primary evaluation:
- full-1998 RMSE after decoding
- JJA-1998 RMSE after decoding

Secondary evaluation:
- occurrence F1
- wet-fraction bias
- max-rain bias
- latent mean prediction error
- qualitative plots:
  - true HR rain
  - decoded HR rain from Stage-1 posterior
  - decoded HR rain from LR-predicted latent
  - latent-channel comparisons
  - absolute and signed error

Important:
- compare against the earlier direct LR->HR models
- compare against Stage-1 reconstruction ceiling
- compare `A2` vs `A1`

---

## 15. Final implementation recommendation

The next Stage-2 implementation should be:

> a frozen-decoder **conditional latent prior / CVAE-style branch** that maps LR meteorology (with temporal context) to the `8x7x7` latent tensor distribution of the Stage-1 autoencoder, beginning with `A2` as the primary backbone and `A1` as the control.

This is the correct next step before latent diffusion.