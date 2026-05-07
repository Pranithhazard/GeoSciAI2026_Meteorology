# Final Report: HR Rainfall Downscaling Experiments and Negative Findings

## Executive Summary

This report closes the first major experimental arc of the GeoSciAI2026 HR rainfall project: learning high-resolution precipitation fields from low-resolution meteorological inputs.

The headline result is a strong negative result:

> With the current dataset, input variables, spatial scale, and train/validation split, the tested models did not learn reliable HR precipitation morphology from LR meteorological conditioning.

This conclusion is not based on one failed architecture. It emerged repeatedly across several increasingly sophisticated branches:

- direct supervised and adversarial LR-to-HR models
- Stage-1 HR rain autoencoders
- deterministic and probabilistic LR-to-latent predictors
- conditional latent diffusion
- corrected scaled/hybrid latent diffusion
- strongly regularized latent diffusion diagnostics
- pixel-space residual diffusion
- event-only direct pixel U-Nets

The important nuance is that not everything failed. The Stage-1 autoencoder branch succeeded clearly. HR rain fields are compactly reconstructible when the model is given an encoder-derived representation of the HR target. The failure appears when trying to infer that missing HR structure from the available LR meteorological predictors.

So the current best interpretation is:

> The HR rain field is compressible, but the LR-to-HR conditional mapping in this dataset is too underdetermined, too imbalanced, or too weakly conditioned for the tested models to recover localized HR precipitation morphology.

This is a valuable research finding. It redirects future effort away from repeated architecture changes and toward dataset design, conditioning variables, event sampling, and representation learning.

## Original Scientific Goal

The original goal was to learn a model that maps coarse meteorological information to high-resolution rainfall:

```text
LR meteorology + optional LR rain + HR topography -> HR rain
```

The desired output was not just low RMSE. The real visual/scientific goal was:

> produce HR rain fields whose spatial patterns and localized structures resemble the ground-truth HR precipitation, even if the output is somewhat blurry or imperfect.

This distinction matters because many models achieved superficially acceptable global RMSE while visually producing weak, smooth, low-amplitude, or spatially misplaced rain.

## Dataset and Problem Characteristics

The working dataset uses:

- HR rain target fields of shape `50 x 50`
- LR meteorological inputs of shape `10 x 10`
- temporal LR windows, typically `T_in = 8`
- training years: `1994-1997`
- validation year: `1998`
- JJA 1998 subset for summer-event evaluation
- HR topography as a static conditioning field in some experiments

The central difficulty is that precipitation is sparse and intermittent. Most samples contain weak or dry fields, while the scientifically interesting cases contain localized intense structures. The LR inputs are often too smooth to visibly identify the HR event morphology.

This creates two problems:

1. The model is rewarded heavily for predicting broad conditional means rather than sharp event morphology.
2. Many different HR rain patterns can be compatible with nearly identical LR meteorological inputs.

That second issue is an identifiability problem. It cannot be solved by architecture alone unless the model is given more information, more data, or a more carefully constructed training task.

## Stage 0: Earlier Direct LR-to-HR Models

The first set of experiments explored direct LR-to-HR prediction using deterministic and adversarial model families.

The key observation was consistent:

- models learned smooth, broad rain fields
- localized HR structures were missing
- intensities were often underpredicted
- validation RMSE was not a reliable guide to visual realism

This motivated the latent branch. The reasoning was:

> Maybe HR rain itself has a compact manifold, and downscaling would be easier if we first learn that manifold.

That was a scientifically reasonable next step.

## Stage 1: HR Rain Autoencoders

Stage 1 asked a simpler question:

> Can HR rain fields be compressed and reconstructed at all?

The answer was yes.

The major Stage-1 variants were:

- `A0`: deterministic autoencoder
- `A1`: gentle beta-VAE
- `A2`: topo-aware beta-VAE with decoder-side HR topography
- `A3`: capacity-controlled beta-VAE
- `A4`: topo beta-VAE with latent shape `4 x 10 x 10` and `beta = 1e-3`

The strongest positive result was that `A0`, `A1`, and `A2` could reconstruct HR precipitation morphology very well from encoder-derived latents.

Representative Stage-1 reconstruction metrics:

- `A0` best JJA RMSE: about `0.67`
- `A1` best JJA RMSE: about `0.73`
- `A2` best JJA RMSE: about `0.71`
- `A3` best JJA RMSE: about `1.18`

Qualitatively:

- `A0` and `A1` were visually very similar and strong.
- `A2` was slightly worse in magnitude but appeared to produce more spatially interpretable latents in some channels.
- `A3` was more regularized but too smooth and degraded.
- `A4` compressed more aggressively but produced a latent distribution that was not actually diffusion-friendly.

This branch taught the most important positive lesson:

> HR rain morphology is not intrinsically impossible to represent. The model can reconstruct it when the latent code is produced from the HR target itself.

That means the later failures should not be blamed on the decoder or the HR field being unreconstructible. The hard part is predicting or generating the correct representation from LR inputs.

## Stage 2a: LR-Conditioned Latent Regressor and CVAE Prior

Stage 2a froze the successful Stage-1 autoencoder and asked:

> Can LR meteorology predict the Stage-1 latent tensor?

Two variants were implemented:

- deterministic latent regressor:

```text
x_lr -> z_hat
```

- Gaussian conditional prior:

```text
x_lr -> (mu_p, logvar_p)
```

The target was the frozen Stage-1 posterior:

```text
mu_q, logvar_q = encoder(y_hr)
```

The primary backbone was `A2`, with `A1` as the control.

The outcome was disappointing:

- training losses decreased
- validation metrics plateaued
- decoded predictions were smooth and weak
- the LR-predicted latent did not land in the right region of the HR-rain latent manifold

This was the first strong sign that the mapping

```text
LR meteorology -> HR-rain latent
```

was not a simple supervised regression problem.

## Stage 2b: Conditional Latent Diffusion

The next hypothesis was that direct regression was too naive because the LR-to-HR mapping is multimodal.

Stage 2b therefore replaced the regressor with conditional latent diffusion:

```text
LR meteorology + noise -> denoised Stage-1 latent
```

The design was intentionally modest and controlled:

- frozen Stage-1 encoder and decoder
- diffusion target: posterior mean `mu_q`
- latent shape: initially `(8, 7, 7)`
- denoiser: compact conditional 2D latent U-Net
- objective: epsilon-prediction DDPM
- sampling: DDPM and DDIM
- conditioning: LR meteorology, optional LR rain, optional HR topography
- classifier-free guidance

The initial latent diffusion runs again failed visually:

- generated latents decoded into under-amplified rain
- structures were broad and smooth
- posterior-decoded fields remained good

This distinction was crucial:

```text
encoder(y_hr) -> decoder -> good reconstruction
diffusion_sample(x_lr) -> decoder -> weak reconstruction
```

The decoder was not the main problem. The generated latents were not valid/useful HR-rain latents.

## Stage 2b Correction Pass

A focused correction pass was implemented before giving up on latent diffusion.

The correction added several standard latent-diffusion stabilizers:

- scalar latent scaling from training-set posterior means
- diffusion in scaled latent space
- unscale before decoding
- hybrid objective with epsilon loss plus decoded-field auxiliary losses
- fixed-seed validation sampling
- DDPM/DDIM sampling sweeps
- sampling-step respacing sweeps
- classifier-free guidance sweeps

This was inspired by first-stage/second-stage separation principles used in latent diffusion and PreDiff-like workflows.

The outcome did not materially improve. The same qualitative failure remained:

- posterior-decoded fields were good
- diffusion-decoded fields were weak, smooth, and misplaced
- increasing sampling steps did not solve the problem
- DDPM vs DDIM did not solve the problem
- strong guidance did not solve the problem

This suggested that the problem was not merely sampler noise, latent scaling, or a missing decoded auxiliary loss.

## Strongly Regularized Latent Diagnostics: A3 and A4

An important diagnostic question remained:

> Did latent diffusion fail because the Stage-1 latent spaces were too reconstruction-like and not Gaussian/structured enough?

To test this, stronger latent regularization was examined.

### A3 Capacity VAE

`A3` was much closer to a Gaussian posterior-sampled latent distribution than `A1/A2`.

Diagnostics showed:

- posterior-sampled `z` was close to standard normal in aggregate
- several channels had posterior std close to one
- Q-Q plots were far better than reconstruction-dominated latents

But `A3` had much worse reconstruction. Its posterior-decoded fields were smoother and less faithful.

A3 latent diffusion was trained as a diagnostic. It also failed. The generated decoded fields converged toward repeated or generic structures rather than matching the target event.

Interpretation:

> Gaussian-looking aggregate latent statistics are not enough. The latent must also preserve event morphology and provide a learnable conditional relationship to LR inputs.

### A4 Topo Beta-VAE

`A4` attempted a compromise:

- topo-aware beta-VAE
- latent shape `(4, 10, 10)`
- beta `1e-3`

The hope was to get a more regularized but still reconstructive latent space.

The result was mixed to poor:

- posterior mean reconstructions were recognizable
- posterior samples were not stable enough
- latent distributions had heavy tails/outliers
- KL was imbalanced
- Q-Q diagnostics showed strong deviations from normality

This ruled out A4 as a clean diffusion backbone.

## Pixel-Space Residual Diffusion

After the latent branch failed, the project pivoted to pixel-space diffusion.

The implemented design was CorrDiff-inspired:

1. Train a deterministic base predictor for normalized `log1p(HR rain)`.
2. Cache base predictions.
3. Train a residual diffusion model on:

```text
residual = normalized_log_rain - base_prediction
```

The idea was:

```text
base model -> broad conditional mean
diffusion -> stochastic residual correction
```

This branch was scientifically reasonable because the HR grid is only `50 x 50`, so pixel-space diffusion is computationally feasible.

### Base Predictor

The base predictor trained successfully in the narrow numerical sense.

Representative metrics:

- full validation RMSE: about `1.47`
- JJA validation RMSE: about `2.33`

However, visual inspection showed that the base fields were still smooth and weak, often missing the localized HR morphology.

### Residual Diffusion

The residual diffusion branch initially produced absurd validation RMSE values around `1e8`. This was traced to sampling-time residual explosion followed by `expm1` in physical rain space.

After adding residual clipping and evaluation controls, aggregate metrics became numerically reasonable. Some ensemble metrics were slightly better than the base predictor.

But visual inspection showed the core problem remained:

- corrected fields were still smooth
- residual corrections were weak or spatially unhelpful
- localized HR structures were not recovered
- visual morphology remained far from ground truth

This was an important lesson:

> A model can slightly improve aggregate RMSE while still failing the scientific visual objective.

The residual diffusion branch did not solve HR morphology recovery.

## Event-Only Direct Pixel U-Net

As a final "back to basics" check, the project tested whether the main problem was the dominance of dry or weak samples.

The E0 event-only U-Net trained only on rainy/eventful full `50 x 50` fields.

The default event filter was:

```text
top 25% by total HR rain mass, threshold computed from train split only
```

This gave:

- train: `1454 / 5816`
- val: `394 / 1453`
- val JJA: `156 / 368`

The model was deterministic and simple:

```text
LR meteorology + LR rain + HR topography -> normalized log1p(HR rain)
```

The result was slightly more encouraging visually than the diffusion failures:

- broad event regions appeared more often
- occurrence recall was high
- event-only occurrence F1 was better than global visual impressions suggested

But the model still failed to recover sharp morphology and intensity:

- predictions were too wet over broad areas
- peak rain was strongly underpredicted
- localized structures were blurred or misplaced
- stricter top-15% event filtering with intensity-weighted loss did not solve the problem

Representative E0 event-JJA metrics:

- event JJA RMSE: about `3.51`
- wet-fraction bias: about `+0.51`
- max-rain bias: about `-17.35`
- p99 bias: about `-9.50`
- occurrence recall: about `0.98`
- occurrence F1: about `0.60`

This says the model learned something like:

> "This is an eventful field."

but not:

> "This is where the HR storm cores and filaments should be."

## Cross-Experiment Failure Pattern

Across all downscaling branches, the same pattern recurred:

1. Training losses often decreased smoothly.
2. Global validation RMSE sometimes looked stable or even slightly improved.
3. Visual inspection revealed weak, smooth, under-amplified fields.
4. The model did not reproduce the localized HR rain morphology.

This repetition is meaningful. It suggests the problem is not a single bug, not a single architecture failure, and not simply insufficient training epochs.

The common bottleneck is likely the information content of the conditioning problem:

```text
available LR predictors -> localized HR precipitation morphology
```

The current LR predictors often do not appear to uniquely determine the HR structure.

## Main Scientific Interpretation

The best current interpretation is:

> The dataset is valuable, but the current downscaling formulation is underdetermined and sample-limited for learning HR rain morphology.

Several interacting causes are likely:

- too few years and too few event-rich examples
- severe dry/wet imbalance
- rare intense events
- weak or smooth LR rain signal
- possible mismatch between LR meteorology and HR rain timing/location
- insufficient conditioning variables for convective/orographic details
- validation year distribution shift
- many-to-one ambiguity from HR to LR

This is why fancier models did not help much. A diffusion model can represent multimodality, but it still needs enough conditional information and enough examples to learn a meaningful conditional distribution.

## Comparison to Literature Practice

Successful precipitation downscaling papers often have advantages that this setup does not yet have:

- many more samples
- larger spatial domains
- many geographical regions
- patch extraction that creates tens or hundreds of thousands of examples
- synthetic LR-HR pairs made by downsampling HR precipitation directly
- stronger meteorological predictors, often including multi-level atmospheric variables
- explicit event sampling
- specialized loss functions for extremes
- multi-scale architectures with richer conditioning

There is an important distinction:

### Synthetic super-resolution setting

```text
LR rain = downsample(HR rain)
```

In this case, the LR input is guaranteed to contain the HR event in coarse form. The problem is closer to image super-resolution.

### Physical/statistical downscaling setting

```text
LR meteorology comes from independent coarse atmospheric fields
```

In this case, the LR input may not contain enough information to identify the exact HR rain morphology. The problem is much harder and more stochastic.

The GeoSciAI2026 setup appears closer to the second case.

## What Was Learned

Despite the frustration, the project produced several useful lessons.

### Lesson 1: HR rain is compactly reconstructible

The autoencoder results are genuinely positive. They show that sparse HR rain is not impossible to compress.

### Lesson 2: Reconstruction latents are not automatically generative latents

`A0/A1/A2` latents worked well for reconstruction but not for conditional generation from LR inputs.

### Lesson 3: Gaussian-looking latents are not sufficient

`A3` was more Gaussian in aggregate, but its reconstruction was too degraded and latent diffusion still failed.

### Lesson 4: Pixel diffusion is not magic when conditioning is weak

Residual diffusion did not recover missing morphology when the base prediction and LR conditioning did not provide enough event localization.

### Lesson 5: Event-only training helps occurrence, not necessarily morphology

Filtering to wet/eventful fields made the model more willing to predict rain, but did not solve peak intensity or spatial structure.

### Lesson 6: Visual inspection was essential

RMSE and training loss often failed to reveal the true scientific failure. The most important evidence came from side-by-side plots.

## Recommended Decision

The recommended decision is:

> Stop actively pursuing HR rainfall downscaling success on this dataset with the current input formulation.

This does not mean deleting the code or abandoning the dataset. It means no longer treating this as a benchmark where success is expected from architecture iteration alone.

The current branch should be considered a closed negative-result study.

## When This Direction Would Be Worth Revisiting

The HR rainfall downscaling direction could become worth revisiting if one or more of the following changes are available:

- more training years
- more geographical regions
- higher-resolution or more physically informative predictors
- multi-level atmospheric variables
- better temporal alignment
- synthetic degradation experiments for controlled super-resolution
- patch-based training with many more event samples
- explicit storm-object tracking or event-centered sampling
- larger event-conditioned benchmark construction

Without such changes, further architecture experiments are unlikely to be the best use of time.

## Final Takeaway

The most compact conclusion is:

> The project did not fail to find the right neural network. It found evidence that the current supervised HR-rain downscaling problem is not sufficiently identifiable from the available LR inputs and sample size.

That is a useful result.

The best next use of this dataset is not more direct downscaling. It is representation learning, compression diagnostics, latent dynamics, and controlled ML experimentation on real geophysical fields.

