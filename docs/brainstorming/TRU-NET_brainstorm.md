# TRU-NET Adaptation Report for GeoSciAI2026

## Purpose

This note explains what TRU-NET is doing in the original paper and how to adapt its core ideas to the GeoSciAI2026 precipitation downscaling problem.

The main goal is **not** to port the TensorFlow code line-by-line.
The goal is to extract the scientifically important ideas and implement a **GeoSciAI-specific PyTorch version** that addresses the current failure mode:

- current GAN-based models improved RMSE modestly
- but they still produce overly smooth, spatially diffuse precipitation fields
- the next model should therefore prioritize:
  - temporal context
  - explicit occurrence vs amount modelling
  - better localization inductive bias
  - challenge-aligned evaluation

---

# 1. What TRU-NET is actually doing in the paper

## 1.1 Problem setting in the paper

TRU-NET was designed for **high-resolution daily rainfall prediction** over the UK from **coarse-resolution meteorological fields**, not from coarse precipitation super-resolution alone.

Key points:

- input = coarse meteorological variables from reanalysis / climate-model-like fields
- target = fine-resolution observed precipitation
- they **exclude precipitation from the input**
- they treat rainfall as a **zero-skewed** variable
- they build temporal modelling directly into the network
- they show that temporal modelling matters a lot relative to plain U-Net

This is conceptually very relevant to GeoSciAI because our data also show that:
- precipitation is sparse and hard
- non-rain meteorological fields may contain important predictive information
- LR rain is only partially aligned with HR rain
- plain spatial upscaling logic is insufficient

---

## 1.2 Core architecture of TRU-NET

TRU-NET = **Temporal Recurrent U-Net**

Its important ingredients are:

### A. Upsample-first strategy
They first map the coarse meteorological input to the fine grid using bilinear upsampling.

This is important:
- the recurrent encoder/decoder then operates on the fine-grid representation
- the network learns to localize rainfall on the HR grid using fine-grid hidden states

### B. Multi-scale temporal encoder
The encoder has 3 stacked **bidirectional ConvGRU** layers.

These do **not** reduce spatial resolution like a standard U-Net encoder.
Instead, they reduce the **temporal resolution / sequence length** between layers.

In the paper, this builds temporal scales like:
- six-hourly
- daily
- weekly

So the encoder is “U-Net-like” in the temporal scale dimension, not the spatial dimension.

### C. Fused Temporal Cross Attention (FTCA)
The key novelty is FTCA.

When moving from a finer temporal layer to a coarser temporal layer, the next layer does **not** simply average the inputs.
Instead, it computes a weighted aggregation using a cross-attention mechanism:

- previous hidden state provides the **query**
- the aligned finer-scale inputs provide **keys** and **values**
- attention weights decide which finer temporal slices matter most

This is how the network learns which parts of the recent temporal evolution matter most for the coarser representation.

### D. Decoder with dual-state ConvGRU
The decoder reconstructs the target temporal scale using a ConvGRU-based decoder.
In the original paper it outputs a sequence of rainfall maps.

### E. Two output heads under the CC formulation
In the conditional-continuous (CC) version, the decoder branches into two heads:
- rainfall probability head
- rainfall amount head

This is one of the most important ideas for our adaptation.

---

## 1.3 Conditional-Continuous (CC) formulation

This is central.

The paper treats rainfall as a mixed variable:
- one component for **whether it rains**
- one component for **how much it rains if wet**

In practice, their network outputs:
- `r_hat`: rain probability
- `Y_hat`: predicted rainfall amount / intensity

Their training objective combines:
- a binary cross-entropy term for wet vs dry occurrence
- a squared-error term for rainfall intensity

This is the most directly relevant idea for GeoSciAI2026.

Why it matters for us:
- our HR target is very sparse
- current models are producing soft diffuse rain
- a one-head raw regression target is too mean-seeking
- the current v2 occurrence-amount idea is already moving in the TRU-NET direction

So TRU-NET strongly supports continuing in that direction.

---

## 1.4 Stochasticity in TRU-NET

TRU-NET itself is not a GAN.

Their repo supports stochastic prediction via **dropout at inference time**:
- train with dropout
- keep dropout active at test time
- run multiple stochastic forward passes
- average the predictions

This is Monte Carlo model averaging / MC dropout.

Important interpretation for us:
- the paper’s main strength is **temporal modelling + zero-skew-aware dual-head output**
- not adversarial training
- not explicit diffusion
- not fancy image SR tricks

For our immediate next step, the main thing to borrow is:
- recurrent temporal encoder/decoder
- CC-style output structure

The dropout-based uncertainty is optional and can be added later.

---

## 1.5 What the paper found experimentally

The paper found:

- TRU-NET CC outperformed their plain U-Net baselines on RMSE and MAE
- the CC version improved heavy-rain metrics relative to non-CC variants
- temporal information mattered strongly
- the poor relative performance of U-Net was interpreted as evidence that rainfall prediction requires explicit temporal modelling

This is very relevant to our current situation because our current models are mainly single-time-step models and are failing to localize sparse HR rain structures.

---

# 2. What should be borrowed for GeoSciAI2026

The following ideas are high-value and should be borrowed.

## 2.1 Must borrow

### (1) Explicit occurrence + amount decomposition
This should be retained and strengthened.

TRU-NET strongly supports a two-head formulation:
- `occurrence_logits`
- `amount_head`

This directly addresses zero inflation.

### (2) Temporal context
This is probably the biggest missing ingredient in our current framework.

The paper’s main message is not just “use recurrence.”
It is:
> rainfall prediction improves when the model sees temporally structured meteorological evolution rather than one isolated time slice.

For GeoSciAI, this is highly plausible because:
- LR→HR rain mapping is underdetermined at one instant
- neighboring time steps can provide dynamic context for organized precipitation
- temporal context may help distinguish transient drizzle-like situations from coherent evolving rain bands

### (3) Upsample-first conditioning
This is still a good idea.

For our small domain:
- upsample each LR time slice from `10x10` to `50x50`
- then perform HR-grid sequence modelling

This gives the recurrent core access to fine-grid topography and fine-grid hidden states.

### (4) Gradient clipping and dropout
The original paper found training was sensitive to clip norm and dropout.
Even if our PyTorch implementation differs, we should keep:
- gradient clipping
- moderate dropout
- clean logging

---

## 2.2 Useful but optional initially

### (5) FTCA
FTCA is scientifically elegant and potentially valuable.

However, for our first PyTorch adaptation, FTCA should be treated as:
- desirable
- but not absolutely required for v1

Reason:
- implementing the whole TRU-NET stack exactly is more involved
- we want to get a strong spatiotemporal occurrence-amount baseline working quickly
- ConvGRU + multiscale temporal pooling may already be a strong step beyond the current models

So the recommended order is:
- first build a **TRU-NET-inspired baseline**
- then add FTCA
- then compare

### (6) MC-dropout uncertainty
Useful later, not necessary for the first pass.

Right now the priority is:
- sparse localization
- challenge RMSE
- morphology improvement

---

# 3. What should NOT be copied blindly from the original paper

## 3.1 Do not copy the exact sequence formulation
The original paper predicts **28 consecutive daily outputs** from **28 days of input** aggregated from 6-hourly data.

That is not our task.

GeoSciAI is:
- 6-hourly snapshots
- fixed domain
- single HR target map per time step
- no daily accumulation target in the challenge setup

So we should **not** port the original 28-day sequence-to-sequence formulation directly.

## 3.2 Do not copy the exact patch/stencil strategy
TRU-NET used stencils because the UK domain was large.

Our domain is tiny:
- LR = `10x10`
- HR = `50x50`

So for GeoSciAI:
- use full-field training by default
- no need for 16x16→4x4 stencil extraction

## 3.3 Do not copy the exact input-variable policy without testing
The paper excludes precipitation from the input because precipitation itself is less reliable in their climate-model setting than meteorological state variables.

In GeoSciAI, this is an important design question.

Because our LR rain is imperfectly aligned with HR rain, we should test both:

- **Variant A:** exclude LR rain, TRU-NET-style
- **Variant B:** include LR rain as an extra predictor

This is a key ablation.

Do not hard-code one choice without testing.

---

# 4. Recommended GeoSciAI adaptation: "GeoTRUNET"

This is the recommended first implementation target.

## 4.1 Input variants: should LR rain be included?

This is an important design choice and should be handled as a **controlled ablation**, not as a fixed assumption.

### Recommendation
For the **first TRU-NET-style run**, start with **excluding LR rain**, and then make **including LR rain the very first ablation**.

### Why start by excluding LR rain?

This is the cleaner and more faithful TRU-NET experiment.

In the original TRU-NET paper, precipitation is **not** used as an input predictor. Instead, the model conditions on large-scale meteorological state variables such as winds, humidity, temperature, and geopotential. The underlying idea is that coarse precipitation can be noisy, biased, or too poorly aligned with fine precipitation to be the most informative driver of HR rainfall localization.

That logic is relevant here because our own dataset analysis shows:

- LR and HR temperature are extremely well aligned across scales
- LR and HR precipitation are only **moderately aligned**
- yearly block-mean LR–HR precipitation correlations are only about `0.37–0.44`

This suggests that LR rain is **not** simply a clean degraded version of HR rain, and it may inject mismatch rather than purely helpful information.

So the first scientifically clean question should be:

> Can temporal context + meteorological state variables + topography + occurrence/amount decomposition recover HR rain better **without** relying on LR rain?

### Why still test including LR rain immediately after?

Because GeoSciAI2026 is not identical to the TRU-NET paper setting.

For this challenge:

- the evaluation metric is raw-space precipitation RMSE
- LR rain may still contain useful coarse event-location information
- even if imperfectly aligned, LR rain might help the model numerically
- but it also risks encouraging coarse-rain smoothing or copying

So after the first no-LR-rain run, the **first ablation** should be:

- same architecture
- same temporal window
- same losses
- same training schedule
- but with `LR rain` added as an extra input channel

### Practical implementation instruction

Codex should implement this as a config switch from the beginning, e.g.:

```yaml
model:
  use_lr_rain: false


---

## 4.2 Output design

Predict only the HR rain target for the **current time step** first.

Use two heads:
- `occ_logits`: `(B, 1, 50, 50)`
- `amount_log`: `(B, 1, 50, 50)`

Derived fields:
- `occ_prob = sigmoid(occ_logits)`
- `amount_log = softplus(amount_head)`
- `amount_raw = expm1(amount_log)`
- `rain_pred = occ_prob * amount_raw`

This is the natural GeoSciAI analogue of the CC formulation.

---

## 4.3 Architecture recommendation

## Phase 1 model: TRU-NET-inspired, not yet full FTCA

### Step 1: Upsample-first
For each time step in the LR sequence:
- bilinearly upsample `10x10 -> 50x50`

### Step 2: Inject HR topography
Concatenate `zs_hr` to each time step after upsampling.

So the recurrent stack sees HR-grid inputs.

### Step 3: Temporal recurrent encoder
Use a stack of ConvGRU or ConvLSTM blocks over the sequence.

Suggested first design:
- 3 recurrent blocks
- feature widths e.g. `32 -> 64 -> 64`
- recurrent processing on `(T, C, 50, 50)`

To imitate TRU-NET’s temporal multiscale idea, reduce sequence length between stages.

Recommended first simple scheme:
- input length `8`
- stage 1: operate at length `8`
- temporal downsample / group to length `4`
- stage 2: operate at length `4`
- temporal downsample / group to length `2`
- stage 3: operate at length `2`

For v1, the temporal grouping can be:
- average pooling
- learned 1D temporal conv
- or attention-lite aggregation

FTCA can be added later.

### Step 4: Decoder
Instead of reconstructing a full output sequence like the original paper, decode only the representation for the target current time step.

Recommended first decoder:
- use the final hidden state from each encoder level
- fuse with skip connections
- apply a few HR residual or conv blocks
- output the two heads

### Step 5: Skip connections
Include skip connections between encoder features and decoder features.
This is one of the main U-Net ideas worth keeping.

---

## 4.4 Optional FTCA implementation plan

After the baseline works, add FTCA.

How to adapt FTCA to our setting:
- when compressing from sequence length `8 -> 4`, each target step attends over a group of 2 source steps
- when compressing from `4 -> 2`, each target step attends over another grouped subset
- query comes from the previous hidden state
- keys/values come from the grouped fine-scale temporal tensors

This preserves the paper’s main idea:
- do not average blindly across time
- let the model learn which recent steps matter

But again:
- this should be phase 2
- not blocking phase 1

---

# 5. Loss design for GeoSciAI TRU-NET

The exact paper loss should not be copied literally.
Borrow the principle, but adapt it to our metric and dataset.

## 5.1 Recommended loss components

### A. Occurrence loss
Use weighted BCE or focal BCE on wet/dry occurrence.

- target: `rain >= 0.1 mm/hr`
- positive class weighting is important because the dataset is sparse

### B. Amount loss
Use masked loss on wet pixels only:
- masked L1 or masked Huber on `log1p(rain)` amount
- mask only where target is wet

This is better than forcing amount regression everywhere.

### C. Final field reconstruction loss
Use a challenge-aligned loss on the reconstructed rain field:
- raw-space RMSE / MSE or Huber
- plus optional smaller `log1p` loss

### D. Optional event-aware auxiliary term
Later, consider:
- threshold-weighted losses
- wet-area penalty
- false-wet-area penalty
- gradient loss on wet regions

But not for the first implementation.

---

## 5.2 Recommended first total loss

A good first total loss is:

\[
L =
\lambda_{occ} L_{occ}
+ \lambda_{amt} L_{amt,wet}
+ \lambda_{raw} L_{raw}
+ \lambda_{log} L_{log}
\]

Suggested initial priorities:
- `lambda_raw` strong
- `lambda_occ` strong
- `lambda_amt` moderate
- `lambda_log` smaller helper term

Reason:
- raw RMSE matters for the challenge
- occurrence quality matters for sparse structure
- masked amount learning prevents the network from softening everything

---

# 6. Training strategy

## 6.1 First model should be deterministic
Do **not** add GAN training here.

The entire point of this branch is:
- fix the sparse localization problem
- test whether temporal context + CC-style output solves the smoothing issue better than the current GANs

So:
- train a deterministic GeoTRUNET first
- no adversarial critic
- no diffusion
- no stochastic head yet

## 6.2 Sequence construction
Use a sliding window over time.

Recommended first choice:
- causal
- `T_in = 8`
- predict HR rain at current time `t`

So each training example uses:
- LR sequence from `t-7` to `t`
- HR topography
- HR rain target at `t`

Later ablations:
- `T_in = 4`
- `T_in = 12`
- symmetric windows if challenge rules and workflow allow

## 6.3 Validation
Use:
- full 1998 validation
- JJA 1998 validation

Primary checkpoint criterion:
- raw-space RMSE on JJA 1998

Secondary diagnostics:
- wet-area fraction
- heavy-rain subset RMSE
- visual morphology
- max-rain bias

## 6.4 Optimizer / stability
Borrow the stability lessons from the paper:
- learning rate around `1e-4`
- gradient clipping
- dropout in recurrent layers
- careful logging

PyTorch choices:
- AdamW or RAdam are both acceptable
- gradient clip norm around `4` to `5` is a sensible starting point

---

# 7. Recommended ablation order

This is important. Codex should not scatter effort randomly.

## Ablation 1: temporal context vs no temporal context
Compare:
- current single-step occurrence-amount model
- GeoTRUNET with `T_in=8`

This tells us whether temporal context is the key missing ingredient.

## Ablation 2: exclude vs include LR rain
Compare:
- meteorological-only input
- meteorology + LR rain input

This is a scientifically important question for this dataset.

## Ablation 3: no-occurrence head vs occurrence head
This confirms whether the TRU-NET-style CC structure is really helping.

## Ablation 4: with vs without HR topography
This checks how much terrain is guiding localization.

## Ablation 5: FTCA vs simpler temporal pooling
Only after the simpler temporal recurrent version works.

---

# 8. Concrete instructions for Codex agent

## 8.1 What to inspect in the local TRUNET repo
Please inspect the local TRUNET repository and identify:

- the main model definition for TRU-NET
- the ConvGRU implementation
- the FTCA implementation
- the conditional-continuous dual-head output logic
- the training flags controlling:
  - `discrete_continuous`
  - `stochastic`
  - `stochastic_f_pass`
  - `var_model_type`
- the inference logic for MC-dropout averaging
- the normalization / data formatting assumptions
- how sequence windows are built

## 8.2 What NOT to do
Do not attempt a direct TensorFlow-to-PyTorch line-by-line port.

Instead:
- read the repo for scientific intent and implementation clues
- then write a clean PyTorch implementation tailored to GeoSciAI

## 8.3 PyTorch implementation target
Create a new PyTorch model family, e.g.:
- `GeoTRUNET`
- `GeoTRUNET_FTCA`
- optionally `GeoConvGRUOccAmt`

Suggested modules:
- `src/geosci/models/trunet_blocks.py`
- `src/geosci/models/convgru.py`
- `src/geosci/models/ftca.py`
- `src/geosci/models/geotrunet.py`
- `src/geosci/losses/precip_cc.py`

## 8.4 First milestone
First implement:
- deterministic GeoTRUNET without FTCA
- temporal ConvGRU encoder-decoder
- occurrence + amount heads
- challenge-aligned evaluation

Only after that:
- add FTCA
- add MC-dropout inference if desired

---

# 9. Recommended concrete v1 specification

## GeoTRUNET-v1

### Inputs
- LR sequence length: `8`
- channels:
  - start with config switch:
    - `use_lr_rain = False` or `True`
- HR topography included

### Model
- upsample each LR time slice to `50x50`
- concatenate HR topography
- 3 ConvGRU encoder stages
- temporal scale reduction between stages
- skip/fusion connections
- current-time decoder only
- two output heads:
  - occurrence logits
  - amount log

### Loss
- weighted BCE / focal BCE for occurrence
- masked Huber on wet-pixel amount in log space
- raw-space reconstruction loss on final rain
- smaller log-space reconstruction loss

### Training
- deterministic
- no GAN
- no diffusion
- AdamW or RAdam
- gradient clipping
- dropout in recurrent blocks

### Validation
- full-1998 RMSE
- JJA-1998 RMSE
- save best by JJA RMSE

---

# 10. Final scientific interpretation

The reason to implement TRU-NET next is not that the original paper magically solves our dataset.
It is because TRU-NET addresses exactly the failure modes that our current experiments exposed:

- lack of temporal context
- zero-skewed rainfall
- poor localization from plain spatial models
- inadequacy of a plain U-Net-style baseline

The most important ideas to borrow are:

1. **temporal recurrent modelling**
2. **occurrence + amount decomposition**
3. **fine-grid processing after LR upsampling**
4. **careful regularized training with gradient clipping/dropout**

The least important thing to borrow immediately is:
- the exact original long-sequence UK-specific formulation

So the correct strategy is:

> build a **GeoSciAI-tailored TRU-NET-inspired model**,  
> not a literal reproduction of the original code.

That should be the next serious experiment line.