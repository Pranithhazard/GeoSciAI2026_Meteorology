# A5-O Latent Representation Results and Next-Step Dynamics Brainstorm

## Purpose

This report summarizes the recent representation-learning results in GeoSciAI2026 and frames a request for expert feedback on the next stage.

The project originally attempted direct HR rainfall downscaling from LR meteorological inputs. That direction produced a strong negative result: direct LR-to-HR models, latent regressors, latent diffusion, pixel residual diffusion, and event-only U-Nets did not reliably recover localized HR precipitation morphology from the available LR inputs.

The project has now been reframed as a compact geophysical representation-learning playground.

The most important new positive result is:

> HR rain can be compressed into a single interpretable `1 x 10 x 10` latent field with good reconstruction quality, especially when using an observable-augmented beta-VAE.

This opens a more mature route:

```text
HR rain -> compact latent -> latent dynamics / cross-latent coupling
```

instead of immediately returning to direct pixel-space downscaling.

## Current Best HR-Rain Latent Model

The strongest current representation is:

```text
A5-O spatial 1x10x10 beta-VAE
latent shape: 1 x 10 x 10
decoder-side HR topography: true
observable head: true
beta: 1e-2 appears especially promising
```

The observable head predicts seven physical precipitation summaries from the latent mean:

```text
log_total_rain
wet_fraction
log_max_rain
centroid_x
centroid_y
spread_x
spread_y
```

This design was inspired by observable/lift-augmented autoencoders: the latent is not trained only to reconstruct the field, but also to preserve physically meaningful summary variables.

## Key A5 Findings

### 1. Spatial latent geometry is much better than vector geometry

The first A5 sweep compared:

```text
1 x 10 x 10 spatial latent
100 x 1 vector-style latent, implemented as 100 x 1 x 1
```

Both contain 100 scalar latent values, and both used similarly sized networks.

Metrics showed a large gap:

```text
A5 spatial 1x10x10 + observables, beta=1e-4:
  best JJA RMSE ~0.715

A5 vector 100x1 + observables, beta=1e-4:
  best JJA RMSE ~1.780
```

The vector model also looked visually much worse. It reconstructed generic broad blobs rather than preserving spatial event morphology.

Interpretation:

> For this HR precipitation field, the spatial organization of the latent is not cosmetic. It is a crucial inductive bias.

Same scalar capacity is not equivalent to same representational power.

### 2. Observable augmentation helps

For the `1 x 10 x 10` spatial latent at `beta=1e-4`:

```text
plain beta-VAE:
  best JJA RMSE ~0.751

observable-augmented beta-VAE:
  best JJA RMSE ~0.715
```

Observable augmentation also improved occurrence-related metrics and wet-fraction calibration.

The observable head learned meaningful physical summaries. For the `1 x 10 x 10` observable model at `beta=1e-4`, validation correlations were high:

```text
log_total_rain: ~0.96
wet_fraction:   ~0.97
log_max_rain:   ~0.91
centroid_x:     ~0.78
centroid_y:     ~0.81
spread_x:       ~0.86
spread_y:       ~0.77
```

Interpretation:

> The latent is not only reconstructive; it is also physically readable.

### 3. The single `10 x 10` latent map is interpretable

Visual inspection of the `1 x 10 x 10` latent map showed coherent spatial structure.

The latent map behaves like a coarse signed precipitation-activation field:

- active regions in the latent correspond to nonzero HR precipitation regions
- stronger precipitation often corresponds to more negative latent values
- the sign is arbitrary, but the spatial correspondence is meaningful

Interpretation:

> The latent is interpretable in a distributed spatial-map sense, not as a set of disentangled scalar variables.

This is actually desirable for precipitation. A single spatial latent image gives a readable, low-dimensional event morphology code.

### 4. Stronger beta regularization remains viable up to at least `1e-2`

The follow-up sweep increased beta for the best `1 x 10 x 10` observable-augmented model.

The `beta=1e-3` model still reconstructed well and had a more regular latent distribution than `beta=1e-4`.

The `beta=1e-2` model is especially interesting:

- reconstructions remain visually good
- event locations and broad morphology are preserved
- posterior-sampled `z` histogram moves closer to Gaussian
- latent maps remain spatially interpretable

Interpretation:

> `A5-O 1x10x10 beta=1e-2` may be the best current balance between reconstruction, interpretability, and latent regularity.

This is a major improvement over previous reconstruction-dominated A1/A2-style latents and over the too-degraded A3 capacity VAE.

## Current Scientific Interpretation

The project now has a compact HR-rain latent state:

```text
z_rain(t) in R^{1 x 10 x 10}
```

This latent is:

- much smaller than the HR `50 x 50` rain field
- spatially interpretable
- topography-conditioned through the decoder
- physically anchored through observable prediction
- more Gaussian/regular under stronger beta values

This makes it a plausible state representation for downstream experiments.

However, precipitation alone is probably not a closed dynamical state.

Rain is usually better viewed as a diagnostic/output variable of the atmospheric state rather than a complete prognostic state. It is influenced by wind, humidity, temperature, pressure, vertical motion, stability, topography, and microphysics.

So a rain-only latent dynamics model should be framed modestly:

```text
Can compact HR-rain latents support short-horizon event evolution modeling?
```

not:

```text
Can rain alone learn the full governing dynamics of precipitation?
```

## Proposed Next Research Direction

We are considering two linked paths.

## Path 1: HR-Rain Latent Dynamics

Freeze the best HR-rain VAE and encode the HR rain sequence:

```text
HR rain(t) -> z_rain(t)
```

Then train lightweight dynamics models:

```text
z_rain[t-k:t] -> z_rain[t+1]
```

Candidate models:

- persistence baseline
- linear transition model
- MLP
- temporal CNN
- ConvGRU
- tiny FNO
- small transformer

The point is not to immediately use a large model. The goal is to establish a baseline hierarchy and determine whether the latent is dynamically smooth and predictable.

Possible evaluation:

```text
predicted z_rain[t+1] -> frozen decoder -> predicted HR rain[t+1]
```

Compare:

- latent RMSE
- decoded HR rain RMSE
- occurrence F1
- wet-fraction bias
- physical observable error
- visual event evolution

Important scientific question:

> Is the HR-rain latent temporally learnable at all without meteorological input?

If yes, this is a useful compact event-evolution representation. If no, it supports the hypothesis that precipitation is not sufficiently closed as a standalone dynamical variable.

## Path 2: LR Meteorology Latent Manifold

Build a separate autoencoder for the LR meteorological state.

Input could include LR variables such as:

- temperature
- sea-level pressure / pressure
- wind components
- other available LR dynamic fields
- optionally LR rain, though we may want a no-rain version as a cleaner physics/state representation

Learn:

```text
LR meteorology(t) -> z_met(t) -> reconstructed LR meteorology(t)
```

Possible first latent shape:

```text
1 x 10 x 10
```

or a small multi-channel latent if a single channel is too compressed for multivariable meteorology.

Important distinction:

> LR meteorological variables are closer to prognostic atmospheric state variables than precipitation is.

Therefore, `z_met(t)` may have cleaner dynamics than `z_rain(t)`.

Next train:

```text
z_met[t-k:t] -> z_met[t+1]
```

with the same baseline hierarchy:

- persistence
- linear model
- MLP
- ConvGRU
- FNO
- transformer

## Path 3: Cross-Latent Coupling

If both latent spaces are useful, then revisit the original downscaling question in latent form.

Instead of:

```text
LR meteorology -> HR rain pixels
```

try:

```text
z_met[t-k:t] -> z_rain[t]
```

or:

```text
z_met[t-k:t] -> rain observables + z_rain[t]
```

This is much better posed than direct pixel prediction.

It answers:

> What precipitation-relevant information is actually present in LR meteorology?

Possible outcomes:

- If `z_met` predicts total rain and wet fraction but not centroid, the main failure is localization.
- If it predicts centroid but not max rain, the main failure is intensity.
- If it predicts observables well but not latent maps, the missing part is fine morphology.
- If it predicts none well, the LR conditioning is fundamentally weak.

This gives a more diagnostic and scientific pathway than repeatedly training direct LR-to-HR image models.

## Important Conceptual Point

Although HR rain and LR meteorology come from the same underlying nature run, their learned latent dynamics do not need to be identical.

A useful conceptual model is:

```text
full atmospheric state S_t evolves by physical dynamics

LR meteorology = P_met(S_t)
HR rain        = P_rain(S_t)
```

`z_met` and `z_rain` are different projections of the same underlying system. They may share information, but precipitation is likely a more diagnostic and lossy projection.

So if:

```text
z_met dynamics > z_rain dynamics
```

that would be physically reasonable, not a failure.

## Questions for Expert Review

We would like expert feedback on the following:

1. Is `A5-O 1x10x10 beta=1e-2` a reasonable latent representation to use for short-horizon rain-latent dynamics?
2. Would a tiny FNO, ConvGRU, temporal CNN, or transformer be the best first neural model for `10 x 10` latent dynamics?
3. Are there lightweight open-source repos or reference implementations for small FNO/transformer/ConvGRU weather dynamics that would be appropriate to adapt?
4. Should LR meteorology autoencoding use a single shared multivariable latent field, or separate variable-specific encoders with a fused latent?
5. Should LR rain be included in the meteorology latent, or excluded initially to avoid leakage and better test atmospheric-state predictability?
6. What would be a good minimal baseline hierarchy for latent dynamics?
7. Is cross-latent prediction:

```text
z_met history -> z_rain
```

a scientifically reasonable way to revisit the GeoSciAI downscaling task?

## Recommended Immediate Next Step

Before implementing a complex model, the recommended next steps are:

1. Select the best HR-rain latent checkpoint among:

```text
A5-O 1x10x10 beta=1e-3
A5-O 1x10x10 beta=1e-2
A5-O 1x10x10 beta=5e-2
```

using:

- reconstruction snapshots
- posterior sample decode
- latent histograms and Q-Q plots
- observable prediction metrics
- temporal smoothness diagnostics

2. Encode the full HR rain sequence into `z_rain(t)`.

3. Train simple rain-latent dynamics baselines:

```text
persistence
linear
MLP
ConvGRU or tiny temporal CNN
```

4. In parallel, design the LR meteorology autoencoder.

Only after those diagnostics should we decide whether to use FNO or transformer architectures.

## Bottom Line

The new representation-learning direction is now producing meaningful results.

The `1 x 10 x 10` observable-augmented beta-VAE appears to provide a compact, interpretable, and increasingly regular HR-rain latent representation.

This does not automatically solve LR-to-HR downscaling. But it gives us a much better way to ask the next questions:

```text
Can rain latents evolve autonomously?
Can meteorology latents evolve more cleanly?
Can meteorology latents predict rain latents or rain observables?
```

That is a scientifically stronger and more diagnostic route than returning directly to pixel-space downscaling.

