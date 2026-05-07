# New Direction: GeoSciAI2026 as a Latent-Compression Playground

## Executive Summary

After the rainfall downscaling experiments, the most productive direction for this codebase is to stop treating the dataset primarily as a high-stakes HR-rain prediction benchmark and instead use it as a compact geophysical representation-learning playground.

This reframing is important.

The downscaling branch was frustrating because the LR-to-HR mapping appears underdetermined with the current inputs. But the autoencoder branch produced a real positive result:

> HR precipitation fields are highly compressible, and meaningful structure can be reconstructed from compact latent representations.

That makes this dataset valuable for a different class of questions:

- How aggressively can geophysical fields be compressed?
- What latent geometries preserve physical morphology?
- When does a latent tensor become more useful than a latent vector?
- Can small latent spaces become interpretable?
- Can latent trajectories be modeled dynamically?
- Which autoencoding methods produce useful state representations for future surrogate modeling and data assimilation?

This is a healthier and more transferable research direction. The insights can inform future work on richer datasets, including idealized barotropic jets, urban micrometeorology, and other high-dimensional dynamical systems.

## Why This Reframing Makes Sense

The rainfall downscaling experiments taught two different things.

The first lesson was negative:

> LR meteorology, as currently represented, did not provide enough usable information for the tested models to reconstruct localized HR rain morphology.

The second lesson was positive:

> HR rain itself can be compressed and reconstructed surprisingly well.

The positive result is the more reusable one.

Autoencoders, beta-VAEs, VQ-VAEs, latent neural fields, and latent dynamical models are not only relevant to precipitation. They are broadly relevant to scientific ML because many geophysical systems are high-dimensional but structured.

If a model can learn a compact state representation:

```text
field y_t -> latent z_t
```

then later models can operate on:

```text
z_t -> z_{t+1}
```

or:

```text
z_t + observations -> updated z_t
```

instead of operating directly on huge physical grids.

This is directly connected to scalable surrogate modeling and latent-space data assimilation.

## New Core Research Question

The new core question should be:

> What is the smallest, most structured latent representation that still preserves physically meaningful morphology?

This is different from:

> Can LR meteorology reconstruct HR rain?

The new question is cleaner, more controllable, and more transferable.

It can be tested with direct reconstruction experiments, latent diagnostics, and simple downstream tasks without needing the LR inputs to contain enough information to solve an ill-posed downscaling problem.

## Existing Positive Foundation

The Stage-1 autoencoder experiments already give a strong starting point.

### A0: deterministic autoencoder

`A0` showed the best reconstruction quality. It established the upper-end reconstruction ceiling for the existing architecture family.

Interpretation:

> The architecture can represent HR rain morphology when no regularization pressure is imposed.

### A1: gentle beta-VAE

`A1` showed that a small KL term can be introduced without destroying reconstruction.

Interpretation:

> Mild probabilistic structure is possible, but the model remains mostly reconstruction-driven.

### A2: topo-aware beta-VAE

`A2` was one of the most scientifically interesting runs. It reconstructed nearly as well as `A1`, and some latent channels appeared more spatially organized, plausibly because decoder-side HR topography helped factor out static terrain effects.

Interpretation:

> Static physical context can change the burden placed on the latent representation.

### A3: capacity VAE

`A3` pushed regularization much harder. Its posterior samples were closer to Gaussian, but reconstruction quality suffered.

Interpretation:

> Latent regularity alone is not enough. A useful geophysical latent must also preserve morphology.

### A4: topo beta-VAE with `4 x 10 x 10` latent

`A4` tested a more compressed topo-aware latent grid with stronger beta regularization. It produced recognizable posterior-mean reconstructions but had problematic posterior-sample behavior and heavy-tailed latent diagnostics.

Interpretation:

> Compression and regularization need to be explored systematically, not assumed to improve monotonically.

## Principle: Build a Compression Frontier

The next phase should map the tradeoff between latent capacity and reconstruction quality.

Instead of testing one latent size and hoping it works, we should deliberately build a compression frontier:

```text
latent capacity -> reconstruction quality -> latent regularity -> interpretability
```

The key is to evaluate each latent representation using more than one criterion.

Good latent representations should be judged by:

- reconstruction RMSE
- visual morphology
- posterior sample stability
- latent distribution diagnostics
- temporal smoothness
- correlation with physical quantities
- usefulness for simple downstream predictors

This avoids the trap of selecting a model only because it reconstructs well or only because it looks Gaussian.

## Immediate Experiment Family: Extreme Compression

The next family should reduce latent capacity step by step.

### A5: single latent image

Suggested first run:

```text
A5: topo beta-VAE
latent shape: 1 x 10 x 10
beta: 1e-4 or 3e-4
decoder-side HR topography: true
```

Scientific purpose:

> Test whether a single spatial latent channel can preserve most HR rain morphology.

Why this is a good next experiment:

- It is a large compression jump from `4 x 10 x 10`.
- The latent remains spatial, so maps are easy to visualize.
- A single channel may become more interpretable.
- It can reveal whether the multiple-channel latent tensor was mostly redundant.

Expected outcomes:

- If reconstruction remains good, HR rain has a very low-dimensional spatial code.
- If reconstruction collapses, the lost information identifies the minimum required channel capacity.

### A5b/A5c: one-channel spatial size sweep

After `1 x 10 x 10`, test:

```text
1 x 7 x 7
1 x 5 x 5
1 x 13 x 13
```

This answers:

> Is spatial resolution or channel count more important for reconstructing HR rain?

Possible hypothesis:

- Sparse precipitation morphology may benefit more from spatial latent resolution than from multiple channels.
- A `1 x 10 x 10` latent could outperform a lower-resolution multi-channel latent in interpretability.

## Vector Latent Experiments

The next major step should test vector bottlenecks.

Suggested family:

```text
A6: topo beta-VAE, latent_dim = 50
A7: topo beta-VAE, latent_dim = 20
A8: topo beta-VAE, latent_dim = 10
A9: topo beta-VAE, latent_dim = 4 or 2
```

Scientific purpose:

> Determine whether HR rain morphology can be represented by a small global latent vector rather than a spatial latent image.

This is especially relevant to future dynamical modeling.

For a transformer or sequence model, vector latents are attractive:

```text
z_t in R^d
z_t, forcing_t -> z_{t+1}
```

This is much simpler than modeling a latent image:

```text
z_t in R^{C x H x W}
```

But vector latents may lose spatial localization unless the decoder is strong and topography-conditioned.

### Why vector latents matter for future research

The user’s intended future work includes high-dimensional dynamical systems such as:

- idealized barotropic jet trajectory prediction
- urban micrometeorology
- latent-space data assimilation
- scalable surrogate models

For those problems, a compact vector latent can act like a learned reduced-order state.

This connects directly to the idea used in beta-VAE surrogate dynamics papers:

```text
full physical state -> disentangled latent vector -> transformer/dynamics model -> future latent -> decoded state
```

If such a workflow works on this small rainfall dataset, it becomes a useful prototype for larger, more serious datasets.

## Regularity and Disentanglement Sweeps

Compression alone is not enough. Each bottleneck should be tested under different regularization strengths.

For each latent size, compare:

- deterministic AE
- mild beta-VAE
- stronger beta-VAE
- capacity VAE

Suggested beta values:

```text
0
1e-5
1e-4
3e-4
1e-3
3e-3
```

The goal is not to maximize beta. The goal is to find the useful knee:

> the strongest regularization that does not destroy morphology.

For capacity VAEs, use gentler schedules than `A3`.

The previous `A3` result suggests:

> high regularization can produce Gaussian-looking latents at the cost of losing the physical structures we care about.

So regularization should be treated as a controlled axis, not a moral virtue.

## Latent Diagnostics to Standardize

Every new autoencoder experiment should produce a consistent diagnostic suite.

### Reconstruction diagnostics

Use:

- full-1998 RMSE
- JJA-1998 RMSE
- occurrence F1
- wet-fraction bias
- max-rain bias
- p95/p99/p99.5 bias
- side-by-side reconstruction windows

Visual inspection should remain central.

### Latent distribution diagnostics

For VAE-style models:

- per-channel or per-dimension `mu` mean/std
- posterior std distribution
- KL per channel/dimension
- total KL per sample
- Q-Q plot for posterior-sampled `z`
- histograms of `mu`, sampled `z`, and posterior std

### Latent structure diagnostics

For spatial latents:

- latent channel maps
- correlation between latent maps and rain fields
- latent maps across time windows
- latent channel correlation matrices
- spatial smoothness statistics

For vector latents:

- latent dimension histograms
- latent dimension correlation matrix
- pair plots or PCA/UMAP projections
- correlation with physical summary variables

### Physical correlation diagnostics

Compute correlations between latent dimensions and:

- total rain mass
- max rain
- wet fraction
- rain centroid x/y
- rain spread
- dominant orientation
- season/day-of-year
- topographic summary under wet pixels

These diagnostics can reveal whether latents are physically meaningful rather than merely numerically compact.

## Temporal Latent Diagnostics

Because future research may involve trajectory prediction, temporal behavior matters.

For each trained autoencoder, inspect:

- `z_t` time series for fixed years/windows
- latent autocorrelation
- latent step differences `||z_{t+1} - z_t||`
- smoothness during event onset/decay
- whether latent trajectories cluster by storm type

This can answer:

> Is the latent space dynamically learnable?

A reconstruction-good latent that jumps chaotically over time may be poor for surrogate dynamics. A slightly blurrier but temporally smooth latent may be better for forecasting.

## Downstream Probe Tasks

A useful latent should support simple downstream learning.

Before training large transformers, use small probes:

### Probe 1: one-step latent persistence

Baseline:

```text
z_hat_{t+1} = z_t
```

This gives a trivial dynamical baseline.

### Probe 2: linear transition

Train:

```text
z_{t+1} = A z_t + b
```

If this works surprisingly well, the latent is dynamically organized.

### Probe 3: MLP transition

Train:

```text
z_t, forcing_t -> z_{t+1}
```

This tests whether a simple nonlinear model can learn latent evolution.

### Probe 4: transformer transition

Only after the simple probes:

```text
z_{t-k:t}, forcing_{t-k:t} -> z_{t+1:t+h}
```

This connects directly to the long-term vision of latent surrogate modeling.

## Possible Future Model Families

Once the basic compression frontier is mapped, several richer representation families become interesting.

### VQ-VAE

VQ-VAE may be especially useful because it creates a discrete latent codebook.

Potential advantages:

- avoids continuous Gaussian posterior issues
- codebook entries may correspond to recurring rain patterns
- discrete tokens can be modeled with transformers
- useful bridge to tokenized geophysical foundation models

Questions to test:

- Does a small codebook reconstruct HR rain?
- Are codebook tokens spatially/physically interpretable?
- Do event types map to consistent tokens?

### Conditional autoencoders

Given the positive signal from A2, decoder-side physical conditioning is worth keeping.

Possible conditioning:

- HR topography
- static land/terrain masks if available
- seasonal embeddings
- coarse meteorological summaries

The idea:

```text
latent = only what cannot be explained by static/known conditioning
```

This can make the latent representation more compact and interpretable.

### Latent neural fields

Another direction is to decode from a compact latent vector plus coordinates:

```text
z, x, y, topo(x, y) -> rain(x, y)
```

This may be useful for variable-resolution fields and for future datasets where spatial resolution changes.

### Sparse/event-aware autoencoders

Since rain is sparse, the autoencoder objective itself could become event-aware:

- stronger wet-pixel losses
- object-aware losses
- peak-preserving losses
- soft morphology losses
- rain-mass conservation penalties

The goal would not be downscaling. It would be better compression of sparse physical structures.

## Suggested Experiment Roadmap

### Phase 1: Spatial latent compression frontier

Implement and train:

```text
A5: 1 x 10 x 10 topo beta-VAE
A5b: 1 x 7 x 7 topo beta-VAE
A5c: 1 x 5 x 5 topo beta-VAE
```

Keep beta mild first. Prioritize reconstruction and interpretability.

### Phase 2: Vector latent frontier

Implement and train:

```text
A6: latent_dim = 50
A7: latent_dim = 20
A8: latent_dim = 10
A9: latent_dim = 4
```

Use topo-aware decoders. Compare deterministic AE and beta-VAE versions.

### Phase 3: Latent diagnostics and physical meaning

Build notebook utilities for:

- latent distributions
- physical correlations
- temporal latent trajectories
- PCA/UMAP projections
- event-conditioned latent visualization

### Phase 4: Simple latent dynamics

Train simple transition models:

- persistence
- linear model
- MLP
- small transformer

Evaluate by decoding predicted latents back to HR rain.

### Phase 5: VQ-VAE and tokenization

If vector/spatial continuous latents are useful, try:

- VQ-VAE with spatial tokens
- small codebook
- token transition models
- codebook interpretability analysis

## How This Helps Future Research

This playground can support the user's larger research agenda.

For high-dimensional dynamical systems such as a 3D barotropic jet or urban micrometeorology, the central scaling problem is:

```text
full state dimension is too large for direct sequence modeling
```

A good autoencoder gives:

```text
high-dimensional state -> compact latent state
```

Then the forecasting or assimilation model can work in latent space:

```text
latent dynamics
latent observations
latent uncertainty
```

This is precisely where representation learning becomes useful for scientific ML.

The rainfall dataset is small and imperfect, but that is a feature for prototyping:

- experiments train quickly
- failures are cheap
- diagnostics are easy to inspect
- ideas can be tested before moving to more serious datasets

## What Success Looks Like Now

The success criteria should change.

Old success criterion:

> Given LR meteorology, predict HR rain accurately.

New success criteria:

- Find the smallest latent that preserves recognizable rain morphology.
- Identify whether spatial or vector latents are more efficient.
- Learn which regularization regimes produce useful structure.
- Discover physically interpretable latent dimensions.
- Build simple latent trajectory models.
- Transfer the representation-learning lessons to larger geophysical datasets.

This is a more forgiving and more scientifically productive setup.

## Recommended Immediate Next Step

The best immediate next experiment is:

```text
A5: topo beta-VAE
latent shape: 1 x 10 x 10
beta: 1e-4 or 3e-4
decoder-side HR topography: true
epochs: 150
early-stop patience: 50
```

Why this first:

- It is extreme enough to be informative.
- It keeps spatial interpretability.
- It tests whether the previous multi-channel latent spaces were overcomplete.
- It is directly comparable to A2 and A4.

After A5:

- if reconstruction is good, compress harder
- if reconstruction collapses, increase latent capacity slightly
- if latent maps are interpretable, begin temporal and physical correlation diagnostics

## Final Perspective

The project is not "failed rainfall downscaling" anymore.

It is now a compact experimental laboratory for representation learning in geophysical fields.

That shift matters. It turns frustration into a useful research asset.

The codebase now contains:

- data pipelines
- precipitation-aware losses
- autoencoder variants
- VAE diagnostics
- latent diffusion lessons
- pixel diffusion lessons
- event filtering tools
- notebook visualization workflows

Those are not wasted artifacts. They are the scaffolding for a better question:

> How should scientific fields be compressed so that the latent space is compact, interpretable, dynamically learnable, and physically meaningful?

That is a serious and reusable research direction.

