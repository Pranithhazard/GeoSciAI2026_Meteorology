# GeoSciAI2026 Stage-1 HR-Rain Autoencoder Report

## Summary

Stage 1 of the latent branch was successful.

The core scientific question for this stage was:

> Can a compact latent autoencoder reconstruct sparse, sharp HR precipitation morphology at all, before attempting latent diffusion or any LR-conditioned latent prior?

The answer from these experiments is **yes**.

A precipitation-aware spatial latent autoencoder with an `8 x 7 x 7` latent tensor was able to reconstruct HR rain fields far better than our earlier direct LR->HR models were able to predict them. In particular:

- `A0` deterministic autoencoder gave the strongest overall reconstruction quality.
- `A1` beta-VAE with gentle KL warmup preserved almost all of that quality.
- `A2` beta-VAE with decoder-side HR topography gave slightly worse reconstruction than `A0`, but produced a qualitatively more structured and potentially more semantically useful latent representation.
- `A3` capacity-controlled KL regularization was too strong for this stage and substantially degraded reconstruction quality.

This is a major positive result for the broader latent-modeling direction: the HR rain field is not “too sparse” or “too pathological” to be represented compactly. The earlier failures are therefore more likely due to the direct conditional mapping setup and training objectives, not because the HR target field is inherently unlearnable.

## Model Family and Shared Design

All Stage-1 runs used the same precipitation-aware HR-rain autoencoder family.

### Input and output

Input:
- HR rain only, shape `(B, 1, 50, 50)`
- optional decoder-side HR topography conditioning, shape `(B, 1, 50, 50)`

Encoder outputs:
- `mu`: `(B, 8, 7, 7)`
- `logvar`: `(B, 8, 7, 7)`

Decoder heads:
- `occurrence_logits`
- `amount_head`

Final reconstruction:
- `occ_prob = sigmoid(occurrence_logits)`
- `amount_log = softplus(amount_head)`
- `amount_raw = expm1(amount_log)`
- `rain_recon = occ_prob * amount_raw`

### Shared architectural settings

Across all runs:
- latent tensor: `8 x 7 x 7`
- base width: `32`
- decoder output transform: occurrence-times-amount gating
- optimizer: `AdamW`
- learning rate: `1e-4`
- weight decay: `1e-4`
- batch size: `32`
- gradient clip norm: `5.0`
- wet threshold: `0.1 mm/hr`
- training split: `1994-1997`
- validation split: `1998`
- JJA validation slice: `1998[604:972]`

### Loss terms

All runs used the same precipitation-aware reconstruction loss components:

- weighted BCE on wet/dry occurrence mask
- masked Huber on `log1p(rain)` over wet pixels only
- raw-space MSE on final reconstructed rain
- log-space MSE on final reconstructed rain

Loss weights:
- occurrence: `4.0`
- amount: `2.0`
- raw: `100.0`
- log: `10.0`

These losses converged smoothly and consistently, unlike the unstable or misleading curves observed in the earlier direct LR->HR GAN-family experiments.

## Run Definitions

### A0: deterministic autoencoder

Config:
- run name: `ae_hr_rain_det`
- KL: off
- decoder-side HR topography: off
- training length used in final baseline run: `150` epochs
- early-stop patience: `50`

Interpretation:
- pure reconstruction baseline
- best test of whether the architecture itself can preserve sparse HR rain structure without latent regularization pressure

### A1: beta-VAE with KL warmup

Config:
- run name: `betavae_hr_rain_v1`
- KL: on
- KL mode: `beta`
- `beta = 1e-4`
- beta warmup: `10` epochs
- decoder-side HR topography: off
- training length used: `100` epochs
- early-stop patience: `50`

Interpretation:
- mild KL-regularized latent space
- designed to answer whether Gaussian-prior regularization can be introduced without destroying reconstruction quality

### A2: beta-VAE with decoder-side HR topography

Config:
- run name: `betavae_hr_rain_topo`
- same KL setup as A1
- decoder-side HR topography: on
- training length used: `150` epochs
- early-stop patience: `50`

Interpretation:
- same mild beta-VAE regime as A1
- tests whether giving the decoder explicit static terrain context changes the latent factorization and reconstruction behavior

### A3: capacity-controlled beta-VAE

Config:
- run name: `betavae_hr_rain_capacity`
- KL: on
- KL mode: `capacity`
- capacity max: `25.0`
- capacity warmup: `20` epochs
- capacity gamma: `25.0`
- decoder-side HR topography: off
- training length used: `150` epochs
- early-stop patience: `50`

Interpretation:
- much stronger latent regularization regime
- intended to encourage a more constrained and structured latent space
- in practice, this strongly penalized reconstruction quality for Stage 1

## Quantitative Results

### Best checkpoints

#### A0 deterministic autoencoder

Best epoch:
- epoch `149`

Metrics:
- full-1998 RMSE: `0.4017569`
- JJA-1998 RMSE: `0.6714166`
- full occurrence F1: `0.9316788`
- JJA occurrence F1: `0.9145680`
- full wet-fraction bias: `0.0042244`
- JJA wet-fraction bias: `0.0118554`

#### A1 beta-VAE

Best full-RMSE checkpoint:
- epoch `91`
- full-1998 RMSE: `0.4392317`
- JJA-1998 RMSE at that epoch: `0.7302019`

Best JJA-RMSE checkpoint:
- epoch `92`
- JJA-1998 RMSE: `0.7281748`
- full-1998 RMSE at that epoch: `0.4445123`
- full occurrence F1: `0.9204426`
- JJA occurrence F1: `0.9037850`
- full wet-fraction bias: `0.0012050`
- JJA wet-fraction bias: `0.0084196`

#### A2 beta-VAE + topography

Best epoch:
- epoch `75`

Metrics:
- full-1998 RMSE: `0.4143464`
- JJA-1998 RMSE: `0.7056145`
- full occurrence F1: `0.9019597`
- JJA occurrence F1: `0.8796228`
- full wet-fraction bias: `0.0233625`
- JJA wet-fraction bias: `0.0418967`

#### A3 capacity beta-VAE

Best epoch:
- epoch `121`

Metrics:
- full-1998 RMSE: `0.7146351`
- JJA-1998 RMSE: `1.1764892`
- full occurrence F1: `0.7592683`
- JJA occurrence F1: `0.7295863`
- full wet-fraction bias: `0.0471200`
- JJA wet-fraction bias: `0.1042391`

### Ranking by pure reconstruction quality

By both RMSE and qualitative inspection, the ranking is:

1. `A0`
2. `A2`
3. `A1`
4. `A3`

`A1` and `A2` are fairly close, but `A2` is slightly better on RMSE than `A1`, while `A1` is slightly better on occurrence F1 and wet-fraction bias.

### Key KL observation

A very important finding is that `A1` and `A2` used only **very gentle KL regularization** in practice.

For `A1` and `A2`:
- raw KL magnitude stayed large: roughly `~650-760`
- but KL weight was only `1e-4`
- so actual KL penalty was only around `~0.06-0.08`

So `A1` and `A2` were effectively still operating in a reconstruction-dominated regime, which likely explains why they preserved the strong visual fidelity of `A0`.

By contrast, `A3` used capacity control and imposed a much larger effective KL-related penalty. That produced a much more constrained latent regime, but reconstruction quality degraded substantially.

## Qualitative Reconstruction Findings

Visual inspection of the notebook outputs showed the following:

### A0
- strongest overall reconstruction baseline
- rain placement, sparse morphology, and elongated structures match the HR truth extremely well
- clearly demonstrates that the autoencoder architecture can compress and reconstruct sparse HR rain morphology successfully

### A1
- visually very close to A0
- to the naked eye, differences from A0 are small
- confirms that a mild KL term can be added without materially degrading reconstructions

### A2
- reconstructions remain strong and spatially well aligned with the ground truth
- amplitudes are sometimes slightly underpredicted relative to A0/A1
- still a high-quality reconstruction model overall

### A3
- reconstructions are noticeably smoother and more diffuse
- sparse fine structure is lost or weakened
- clearly over-regularized for the purpose of Stage 1 reconstruction quality

## Latent-Space Observations

The most interesting qualitative result from Stage 1 concerns the latent representation itself, especially in `A2`.

### General latent finding

Across `A0`, `A1`, and `A2`, multiple latent channels show strong spatial organization that is clearly correlated with the HR precipitation structures in the original field.

This means:
- the latent tensor is not arbitrary or noisy
- even though individual channels may not be directly physically interpretable to a human, they are carrying structured spatial information about precipitation morphology
- the latent branch is therefore learning meaningful internal organization of sparse rainfall events

This is a very strong positive signal for using the latent space as the foundation for a later Stage-2 generative model.

### A2-specific latent observation

The user’s most important observation was about `A2`, especially latent channel `0`.

Observed pattern:
- `A2` latent channel `0` appeared more globally organized than the corresponding channel in `A0` or `A1`
- its spatial pattern looked more strongly correlated with the localized precipitation structures in the HR rain snapshots
- although many values were negative, the sign itself is not scientifically important; what matters is the relative spatial organization

Interpretation:
- decoder-side topography conditioning may be changing the latent factorization in a useful way
- with topography available to the decoder, the latent may no longer need to carry as much static geographic burden
- this may allow the latent tensor to focus more cleanly on event morphology, placement relative to terrain, and precipitation structure itself

In other words:
- `A2` may not be the best pure reconstruction model
- but it may produce a **more structured or more semantically useful latent space** for the next generative stage

This is a potentially important result and should not be dismissed just because `A0` has the lowest reconstruction RMSE.

## Interpretation and Discussion

### What Stage 1 answered successfully

Stage 1 has now answered the crucial prerequisite question positively:

- a compact spatial latent tensor can preserve sparse, localized HR rain morphology
- this was not obvious from the earlier LR-conditioned modeling failures
- therefore a latent-space generative approach remains highly plausible

This substantially de-risks the overall latent-diffusion / latent-generative direction.

### Why earlier direct LR->HR models likely failed

The autoencoder results support the idea that the earlier failures were not primarily due to the HR precipitation field being too sparse or too hard to model.

Instead, the earlier failures were more likely due to:
- direct conditional mapping pressure from LR inputs to HR rain
- scoring pressure toward smooth conditional means
- insufficiently appropriate architectures for sparse stochastic precipitation generation
- over-smoothing induced by objectives that rewarded mean-field accuracy more than sharp sparse structure

### What A3 suggests

`A3` is important because it shows the downside of pushing latent regularization too hard too early.

The capacity-controlled run did converge, but to a noticeably worse reconstruction regime. This suggests:
- the chosen capacity schedule and/or penalty strength is too aggressive for this dataset and architecture
- stronger latent regularization is possible in principle, but needs better tuning if reconstruction quality is to remain acceptable

## Preliminary Recommendation for Stage 2

At this point, the most promising Stage-2 candidates are:

- `A1`: safest KL-regularized latent backbone
- `A2`: most interesting structurally organized latent backbone

Current recommendation:
- keep `A0` as the best pure reconstruction baseline
- treat `A1` as the baseline KL-latent model
- treat `A2` as the most interesting alternative latent model for downstream generative modeling
- deprioritize `A3` in its current form unless the capacity schedule is retuned

### Practical next-step framing

The key Stage-2 decision is not just:
- “Which model reconstructs best?”

but rather:
- “Which latent space is the best substrate for a downstream generative model?”

From the current evidence:
- `A0` wins on pure reconstruction
- `A1` wins on safe KL regularization with minimal damage
- `A2` may offer the most promising latent structure for a future conditional VAE or latent diffusion model

## Questions for Further Expert Discussion

1. For the next stage, should we prioritize the best reconstruction backbone (`A0`) or the most promising latent-factorization backbone (`A2`)?
2. Is the mild-KL `A1` regime sufficient for a downstream latent diffusion prior, or should KL pressure be increased carefully later?
3. Does decoder-side topography in `A2` create a more useful latent decomposition by offloading static terrain information from the latent tensor?
4. Should Stage 2 begin with a latent diffusion model, a conditional VAE-style latent prior, or another simpler latent generative baseline first?
5. If `A2` is selected for Stage 2, should topography also be supplied to the Stage-2 latent prior, or only to the Stage-1 decoder?

## Bottom Line

Stage 1 was a success.

The main conclusions are:
- compact latent reconstruction of sparse HR rain works very well
- `A0` is the strongest pure reconstruction baseline
- `A1` shows that KL can be introduced safely when kept gentle
- `A2` may be the most interesting latent-space variant for the next generative stage
- `A3` is too strongly regularized in its current form

This sets up the next research step well: the project can now move beyond the question of whether sparse HR rain is compressible, and focus on how best to model and generate that learned latent space.
