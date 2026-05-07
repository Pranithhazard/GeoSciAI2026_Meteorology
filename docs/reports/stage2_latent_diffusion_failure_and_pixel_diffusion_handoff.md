# GeoSciAI2026 Stage-2 Latent Diffusion Failure and Pixel-Diffusion Handoff

## Purpose

This report summarizes the Stage-2 latent generative experiments for HR precipitation downscaling/generation in GeoSciAI2026, explains the observed failure mode, and frames a request for expert review.

The main question for expert review is:

> Did the latent diffusion branch fail because the Stage-1 latent space was not sufficiently structured as a generative state space, and should we now pivot to direct conditional pixel-space diffusion for HR rain?

The short project-side conclusion is: **yes, a pivot to direct conditional pixel-space diffusion is now justified.**

Stage 1 showed that HR rain can be compressed and reconstructed very well. Stage 2 showed that learning to generate valid latents from LR meteorological conditioning is much harder than expected. Even after adding latent scaling, hybrid decoded-field loss, fixed-seed evaluation, DDPM/DDIM sampling sweeps, and strong classifier-free guidance, the diffusion-sampled latents decode into weak, smooth, severely under-amplified HR rain fields.

## Scientific Context

The broader goal is HR precipitation generation/downscaling from LR meteorological inputs.

Earlier direct LR-to-HR models struggled to generate realistic sparse HR rain structures. Stage 1 was introduced to test whether HR rain itself has a compact reconstructible manifold. That part succeeded.

Stage 2 then asked:

> Can LR meteorology predict or generate the correct region of that HR-rain latent manifold?

The answer so far appears to be **no**, at least with the current continuous autoencoder/beta-VAE latent spaces and the current conditional latent diffusion implementation.

This does not mean diffusion is unsuitable. It means that the particular latent bottleneck may be the wrong place to apply diffusion, or that the latent space needs a substantially different first-stage model such as a stronger VAE, VQ-VAE, or other explicitly generative latent representation.

## Stage-1 Recap: Autoencoder Results

Stage 1 trained HR-rain autoencoder and beta-VAE variants with latent tensor shape `(8, 7, 7)`.

The key variants were:

- `A0`: deterministic HR-rain autoencoder
- `A1`: gentle beta-VAE
- `A2`: gentle beta-VAE with decoder-side HR topography
- `A3`: capacity-controlled beta-VAE

Main findings:

- `A0` and `A1` reconstructed HR rain very well.
- `A2` reconstructed nearly as well and appeared to produce more interpretable/structured latent channels, especially in some channels aligned with precipitation localization.
- `A3` was too strongly regularized and produced overly smooth, degraded reconstructions.

Important quantitative context from the Stage-1 report:

- `A0` best JJA RMSE: about `0.671`
- `A1` best JJA RMSE: about `0.728`
- `A2` best JJA RMSE: about `0.706`
- `A3` best JJA RMSE: about `1.176`

Qualitatively, posterior-decoded reconstructions from `A0/A1/A2` preserved sparse HR rain morphology very well. This matters because the Stage-2 failures are **not** decoder failures. When the true HR field is encoded by the frozen Stage-1 encoder and decoded by the frozen decoder, the reconstruction remains strong.

## Stage-2a: Conditional Latent Prior / Regressor

Stage 2a tested whether LR meteorology could directly predict the frozen Stage-1 latent target.

Implemented variants:

- deterministic latent regressor: `x_lr -> z_hat`
- Gaussian conditional latent prior: `x_lr -> (mu_p, logvar_p)`
- primary backbone: `A2`
- control backbone: `A1`
- LR rain inclusion as an ablation
- frozen Stage-1 encoder and decoder throughout

Latent target:

- `mu_q`, `logvar_q` from frozen Stage-1 encoder
- shape `(B, 8, 7, 7)`

Outcome:

- Training losses improved and appeared numerically healthy.
- Validation RMSE plateaued well above Stage-1 posterior reconstruction quality.
- Visual inspection showed the LR-predicted latents decoded into broad, weak, spatially inaccurate HR rain fields.
- Adding LR rain helped slightly numerically, but did not solve the qualitative failure.

Interpretation:

- The LR-to-latent map appears strongly multimodal and hard.
- Simple regression or diagonal Gaussian conditional priors tend toward conditional-mean behavior.
- This motivated trying conditional latent diffusion.

## Stage-2b: Conditional Latent Diffusion

Stage 2b implemented a frozen-decoder conditional latent diffusion model.

Design:

- frozen Stage-1 encoder and decoder
- latent target: posterior mean `mu_q`
- latent shape: `(B, 8, 7, 7)`
- conditional denoiser: compact 2D latent U-Net
- conditioning: temporal LR meteorology window, optional LR rain, optional HR topography branch
- primary backbone: `A2`
- control backbone: `A1`
- initial objective: epsilon-prediction DDPM
- sampling: DDIM-style respaced sampling, with notebook-side DDPM/DDIM comparisons
- classifier-free guidance support

The implementation was deliberately modest and close to common latent diffusion structure:

- first-stage model frozen
- second-stage denoising model learns a latent distribution
- decoder maps sampled latent back to HR rain

## Stage-2b Correction Pass

After the first latent diffusion run also produced under-amplified fields, a correction pass was implemented based on PreDiff/LDM-style concerns.

Corrections added:

- scalar latent scaling computed from training-set frozen posterior means `mu_q`
- diffusion trained in scaled latent space
- unscale predicted latents before frozen decoding
- hybrid loss: epsilon loss plus optional `x0` loss plus decoded precipitation losses
- fixed-seed validation sampling
- scaled latent error metrics
- posterior-decoded RMSE logging
- DDPM/DDIM and respacing sweeps in notebook inspection
- strong classifier-free guidance sweeps, including high guidance values

Rationale:

- Latent diffusion papers often emphasize first-stage latent scaling/calibration.
- Pure epsilon loss can improve denoising objective while still failing decoded amplitude.
- Stochastic validation without fixed seed can blur epoch-to-epoch interpretation.

Outcome after correction:

- Training curves still looked healthy.
- Posterior-decoded fields remained good.
- Diffusion-decoded fields still showed severe underprediction and weak spatial structure.
- DDPM vs DDIM and different sampling step counts did not fix the issue.
- High classifier-free guidance did not fix the issue.

Representative visual failure:

- True HR rain contains localized structures with magnitudes around tens to over `100` in intense cases.
- Posterior-decoded fields reproduce these structures well.
- Diffusion-decoded fields remain broad, smooth, and low amplitude, often capped visually around single-digit or low-ten values.
- Absolute and signed-error maps are dominated by missing intensity at the actual HR rain structures.

## Current Working Hypotheses

### Hypothesis 1: The latent space is reconstructive but not generative

The most likely explanation is that the Stage-1 latent space is excellent as a reconstruction coordinate system but poor as a generative state space.

In other words:

- `E(y) -> z -> D(z)` works well when `z` is produced by the encoder.
- But sampled/generated `z` from a learned prior or diffusion model does not reliably lie on the subset of latent space that decodes into physically scaled HR rain.

This is consistent with the observed gap:

- posterior-decoded: good
- generated-latent decoded: weak and invalid

### Hypothesis 2: Gentle KL was too weak to shape the latent distribution

`A1` and `A2` used very mild KL regularization:

- raw KL was large
- effective KL contribution was tiny because beta was only `1e-4`
- reconstruction dominated the objective

This preserved reconstruction but may have left the latent distribution too irregular for generative modeling.

### Hypothesis 3: Stronger KL can help, but current A3 overshot

`A3` was more strongly regularized and likely closer to a simple prior, but it damaged reconstruction quality too much.

So the issue is not simply “use A3.”

A better Stage-1.5, if pursued, would need to preserve `A2`-level reconstruction while moderately improving latent regularity. Candidate directions:

- topo-aware beta-VAE with slightly stronger beta
- milder capacity schedule than A3
- VQ-VAE or VQGAN-style discrete latent space
- hierarchical latent representation
- explicit latent normalization/whitening

However, this would restart a substantial first-stage modeling loop.

### Hypothesis 4: Direct pixel-space diffusion may be more appropriate

The HR field is only `50 x 50`, so pixel/state-space diffusion is not prohibitively large.

A direct conditional diffusion model avoids the fragile chain:

```text
LR meteorology -> generated latent -> frozen decoder -> HR rain
```

and instead trains:

```text
LR meteorology + noise -> HR rain distribution
```

This may be better aligned with the immediate goal: produce HR precipitation fields whose spatial patterns resemble the ground truth HR fields, not just LR-upsampled fields.

## Why Pixel-Space Diffusion Is Now Attractive

The practical goal is not necessarily to build the most elegant latent model. The immediate goal is to get generated/reconstructed HR rain images that show plausible spatial agreement with ground truth HR precipitation structures.

Direct conditional diffusion has several advantages here:

- no dependency on latent manifold validity
- no frozen decoder bottleneck
- direct supervision on the generated HR rain field
- easier visual and metric interpretation
- natural support for multimodality through sampling
- compatible with temporal LR conditioning, HR topography, and LR rain

The main disadvantage is that pixel-space diffusion may be slower or harder than latent diffusion, but at `50 x 50` this is likely manageable.

## Candidate Pixel-Space Diffusion Formulations

The simplest next model is a conditional DDPM over transformed HR rain.

Recommended first target space:

- diffuse `log1p(rain)` rather than raw rain
- normalize the transformed field using training statistics
- invert with `expm1` for evaluation

Conditioning:

- temporal LR meteorology window, e.g. 8 previous 6-hourly steps
- HR topography
- LR rain as a configurable ablation, but include it in the first main run

Denoiser:

- compact conditional 2D U-Net over `50 x 50`
- time embedding injected through residual blocks
- conditioning features fused through concatenation or cross-scale feature injection

Training objective options:

- epsilon prediction DDPM baseline
- `v` prediction as a potentially more stable alternative
- hybrid epsilon plus `x0` reconstruction loss in normalized log-rain space
- optional precipitation-aware auxiliary losses after inverse transform

Sampling/evaluation:

- DDIM for fast validation
- DDPM/ancestral sampling for comparison
- fixed-seed validation
- guidance-scale sweep if classifier-free guidance is used

## Beyond Plain DDPM: Alternatives Worth Reviewing

The expert agent should consider whether a plain conditional DDPM is the right first direct diffusion model, or whether another diffusion-family formulation is better suited to precipitation downscaling.

Relevant families to consider:

- Conditional DDPM / DDIM
- residual diffusion / residual denoising diffusion
- image-to-image diffusion conditioned on bicubic/LR-upsample baseline
- cold diffusion / degradation-based diffusion
- score-based SDE models
- rectified flow / flow matching
- consistency models for faster sampling
- latent-free conditional diffusion with multi-scale U-Net conditioning
- diffusion trained on residuals between HR rain and an LR-upsampled baseline

Residual diffusion is especially interesting because the model could learn:

```text
HR rain = coarse baseline + stochastic high-resolution residual
```

For precipitation, this may be a natural formulation because the LR state may already explain broad placement, while the model learns sparse HR enhancement, structure, and intensity residuals.

However, residual diffusion must be handled carefully because previous direct LR-to-HR models tended to blur/smooth. The conditioning and residual target must not force the model into merely sharpening LR-upsampled rain if the HR pattern is displaced or structurally different.

## Questions for Expert Agent

Please review this Stage-2 failure and provide literature-informed recommendations.

Primary questions:

1. Does the observed failure support the hypothesis that the Stage-1 latent space is reconstructive but not sufficiently structured/generative for latent diffusion?
2. In latent diffusion literature, how important is first-stage latent regularity/disentanglement versus reconstruction quality?
3. Would a stronger beta-VAE, VQ-VAE, VQGAN, or hierarchical latent model be the expected remedy, or is this likely an unnecessary detour for `50 x 50` precipitation fields?
4. Does severe amplitude underprediction after latent diffusion sampling suggest off-manifold latents, latent scaling/calibration problems, insufficient conditional signal, weak denoiser capacity, or something else?
5. Given the small HR grid, is direct conditional pixel-space diffusion scientifically and practically preferable now?
6. For precipitation downscaling/generation, should the next model be plain conditional DDPM/DDIM, residual diffusion, image-to-image diffusion, score-SDE, rectified flow, or another related approach?
7. Should the target be raw rain, `log1p(rain)`, occurrence+amount factorization, normalized anomalies, or a residual relative to an LR-upsampled baseline?
8. How should HR topography and temporal LR meteorology be injected into a direct conditional diffusion model?
9. Should LR rain be included as conditioning by default, or treated only as an ablation?
10. What evaluation protocol best separates true HR structure generation from merely reproducing LR-upsampled spatial patterns?

## Proposed Prompt to Send the Expert Agent

We completed Stage 1 and Stage 2 of a latent branch for HR rain generation/downscaling in GeoSciAI2026. Please review the report at:

`docs/reports/stage2_latent_diffusion_failure_and_pixel_diffusion_handoff.md`

Context:

- Stage 1 HR-rain autoencoders worked very well. Posterior-decoded HR rain from `A0/A1/A2` preserves sparse precipitation morphology and amplitude.
- `A2`, a beta-VAE with decoder-side HR topography, had good reconstruction and visually structured latent channels.
- Stage 2a direct LR-to-latent regressors/priors failed visually: predicted latents decoded into weak, smooth fields.
- Stage 2b conditional latent diffusion also failed. Even after latent scaling, hybrid epsilon plus decoded-field loss, fixed-seed validation, DDPM/DDIM sampling sweeps, high classifier-free guidance, and LR-rain conditioning, diffusion-decoded fields were still severely under-amplified and spatially weak.
- The frozen posterior-decoded fields remain good, so the decoder is not the bottleneck. The sampled/generated latents appear not to land on the valid reconstruction manifold.

Please give a literature-informed diagnosis and recommendation.

Specific questions:

1. Is this a known failure mode of latent diffusion when the first-stage latent is reconstructive but not sufficiently regularized/generative?
2. How important is latent disentanglement/regularity for successful latent diffusion, compared with reconstruction quality?
3. Would VQ-VAE/VQGAN or stronger beta-VAE regularization be a reasonable next step, or is that a detour given the HR field is only `50 x 50`?
4. Should we pivot to direct conditional pixel-space diffusion now?
5. If yes, what specific formulation is best for precipitation downscaling/generation: plain conditional DDPM, residual diffusion, image-to-image diffusion, score-SDE, rectified flow, or another approach?
6. Should the diffusion target be raw rain, normalized `log1p(rain)`, occurrence+amount components, or residuals relative to LR-upsampled rain?
7. How should LR meteorology, LR rain, and HR topography enter the conditioning network?
8. What visual and quantitative evaluation protocol would best test whether the generated fields match HR spatial structures rather than just LR-upsampled patterns?

Our immediate practical goal is modest: generate HR rain fields whose spatial patterns and magnitudes even roughly resemble the ground-truth HR fields. We care less about preserving the latent branch if direct conditional diffusion is the more scientifically sensible next experiment.
