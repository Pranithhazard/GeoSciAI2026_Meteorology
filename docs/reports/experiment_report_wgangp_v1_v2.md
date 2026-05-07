# GeoSciAI2026 Experiment Report: cWGAN-GP v1 and Sparse-Rain v2

## Purpose

This report summarizes the repository state and the first two implemented PyTorch precipitation downscaling experiments:

- `wgangp_v1`
- `wgangp_v2_occurrence_amount`

It is intended as a technical handoff for further expert review. The focus is on:

- dataset and task characteristics that materially affect modeling
- exact input/output formulation
- architecture and parameter counts
- preprocessing, splits, losses, and training schedules
- quantitative results and qualitative failure modes
- evidence-backed hypotheses for why the current approaches did not recover realistic HR precipitation morphology

The dataset itself is documented separately in [dataset_characteristics.md](../context/dataset_characteristics.md).

## Executive Summary

The current models are **not useless**, but they are also **not solving the core scientific problem yet**.

What they did achieve:

- both learned models improved the official validation RMSE over a simple bilinear-upsampled LR-rain baseline
- `wgangp_v2_occurrence_amount` improved RMSE further over `wgangp_v1`
- the data pipeline, normalization, split logic, checkpointing, and evaluation stack appear technically sound

What they did not achieve:

- neither model produced visually realistic HR rain morphology
- both tend to produce overly smooth, spatially spread rain fields rather than sparse, thin, localized structures
- in both experiments, the best checkpoints occurred **before adversarial training became useful**
- the GAN phase did not deliver convincing stochastic fine structure and mostly failed to improve the validation objective

High-level interpretation:

- the current models are learning a metric-friendly conditional mean or softened wet-probability field
- they are not learning the sparse and localized structure that dominates the true HR target
- the problem appears to be deeper than simply "GAN instability"; it is likely a combination of target sparsity, metric mismatch, underdetermined conditional mapping, and an architecture that is too smoothing-oriented

## Relevant Local Artifacts

### Dataset and context

- [docs/context/dataset_characteristics.md](../context/dataset_characteristics.md)
- [docs/context/project_context.md](../context/project_context.md)

### Experiment configs

- [configs/wgangp_v1.yaml](../../configs/wgangp_v1.yaml)
- [configs/wgangp_v2_occurrence_amount.yaml](../../configs/wgangp_v2_occurrence_amount.yaml)

### v1 outputs

- [work/experiments/wgangp_v1/metrics.csv](../../work/experiments/wgangp_v1/metrics.csv)
- [work/experiments/wgangp_v1/metrics.png](../../work/experiments/wgangp_v1/metrics.png)
- [work/experiments/wgangp_v1/model_summary.json](../../work/experiments/wgangp_v1/model_summary.json)
- [saved_models/wgangp_v1](../../saved_models/wgangp_v1)
- [notebooks/wgangp_v1/evaluate_wgangp_v1.ipynb](../../notebooks/wgangp_v1/evaluate_wgangp_v1.ipynb)

### v2 outputs

- [work/experiments/wgangp_v2_occurrence_amount/metrics.csv](../../work/experiments/wgangp_v2_occurrence_amount/metrics.csv)
- [work/experiments/wgangp_v2_occurrence_amount/metrics.png](../../work/experiments/wgangp_v2_occurrence_amount/metrics.png)
- [work/experiments/wgangp_v2_occurrence_amount/model_summary.json](../../work/experiments/wgangp_v2_occurrence_amount/model_summary.json)
- [work/experiments/wgangp_v2_occurrence_amount/smoke_summary.json](../../work/experiments/wgangp_v2_occurrence_amount/smoke_summary.json)
- [work/experiments/wgangp_v2_occurrence_amount/logs/train_20260413T012535Z.log](../../work/experiments/wgangp_v2_occurrence_amount/logs/train_20260413T012535Z.log)
- [saved_models/wgangp_v2_occurrence_amount](../../saved_models/wgangp_v2_occurrence_amount)
- [notebooks/wgangp_v2/evaluate_wgangp_v2_occurrence_amount.ipynb](../../notebooks/wgangp_v2/evaluate_wgangp_v2_occurrence_amount.ipynb)

## Task and Dataset Context

### Task definition

The target task is precipitation downscaling over a fixed domain:

- input: LR meteorology on `10 x 10`
- target: HR precipitation on `50 x 50`
- spatial scale factor: `5 x` in each dimension
- official score: raw-space RMSE in `mm/hr`

The implemented models used:

- LR dynamic channels: `rain`, `temp`, `slp`, `ua850`, `va850`, `ta850`, `hus850`
- LR static channel: `zs`
- HR conditioning field: `zs`
- HR target in all experiments so far: `rain`

So the main model input was always:

- `x_lr`: `(8, 10, 10)` with channel order `rain,temp,slp,ua850,va850,ta850,hus850,zs`
- `z_hr`: `(1, 50, 50)` HR topography

and the main prediction target was:

- `y_hr`: `(1, 50, 50)` HR rain

### Temporal structure and split

The yearly sample counts strongly indicate 6-hourly sequential time series:

- most years: `1460 = 365 x 4`
- 1996: `1464 = 366 x 4`
- JJA 2003 hidden period: `368 = 92 x 4`

The training/validation split used in both experiments was:

- train years: `1994, 1995, 1996, 1997`
- validation year: `1998`
- JJA validation subset: indices `604:972` within `1998`

Sample counts:

- paired training snapshots: `7304`
- train split: `5844`
- full validation split: `1460`
- JJA validation split: `368`

### Data properties most relevant to modeling

The most important facts from [dataset_characteristics.md](../context/dataset_characteristics.md) are:

- HR rain is sparse in both space and time
- HR extremes are much stronger than LR extremes
- LR rain is only moderately aligned with HR block-mean rain
- topography is likely an important conditioning variable
- the mapping from LR meteorology to HR rain appears underdetermined

Important local statistics already established during repository analysis:

- fraction of HR cells with rain `> 0.1 mm/hr`: roughly `10.6%` to `13.3%`
- fraction of HR cells with rain `> 1 mm/hr`: roughly `4.4%` to `6.3%`
- fraction of timesteps with at least one HR cell `> 10 mm/hr`: roughly `9.6%` to `12.5%`
- HR yearly maxima are much larger than LR yearly maxima

Interpretation:

- this is not a simple texture-super-resolution problem
- it is a sparse conditional precipitation-generation problem
- any global RMSE-driven model has a strong incentive to smooth uncertainty into diffuse moderate rain

## Common Preprocessing and Evaluation Pipeline

### Loading and normalization

The PyTorch pipeline loads all arrays into memory up front because the dataset is small enough.

Implemented preprocessing:

- all arrays cast to native `float32`
- big-endian LR variables (`hus850`, `ta850`, `ua850`, `va850`) are converted safely
- LR dynamic normalization is computed using train years only
- LR `rain` is transformed with `log1p` before standardization
- other LR dynamic variables are standardized directly
- LR `zs` and HR `zs` are min-max normalized separately to `[0, 1]`
- HR rain target is left in raw `mm/hr`

This means the model sees normalized LR conditioning, but predicts HR precipitation in raw units.

### Validation metric

Both experiments selected checkpoints using the challenge-aligned metric:

- raw-space RMSE of the model prediction against HR rain

Validation was computed for:

- full `1998`
- JJA `1998[604:972]`

For stochastic models, validation used an ensemble mean over multiple sampled outputs.

## Baseline Reference

Before discussing the learned models, the main reference point is a simple bilinear LR-rain upsampling baseline measured earlier in the project analysis:

- bilinear LR rain -> `50 x 50`, full-1998 RMSE: about `1.537`
- bilinear LR rain -> `50 x 50`, JJA-1998 RMSE: about `2.430`

This baseline is crude, but useful:

- it gives a lower bar than the learned models should beat
- it is also visually informative because it shows how much mere interpolation smears rain structure

## Experiment 1: `wgangp_v1`

### Goal

The first serious model direction was a PyTorch conditional WGAN-GP inspired conceptually by the bundled Harris TensorFlow/Keras code, but adapted to this dataset and kept deliberately compact.

### Architecture

Implemented generator backbone:

- input: LR channels plus LR-scale noise
- stem: `3 x 3` conv
- LR trunk: `4` residual blocks at `10 x 10`
- bilinear upsample directly from `10 x 10` to `50 x 50`
- concatenate HR topography
- HR fusion: `3 x 3` conv + ReLU
- HR trunk: `4` residual blocks at `50 x 50`
- output head: `1 x 1` conv
- final activation: `Softplus`

This produces one nonnegative HR rain field.

Implemented critic:

- bilinear upsample LR conditioning to `50 x 50`
- concatenate candidate HR rain, upsampled LR conditioning, and HR topography
- conv-downsample tower with widths `[32, 64, 128, 128]`
- global average pool
- MLP head to a scalar score

The critic is a WGAN critic rather than a probability discriminator.

### Parameter counts

From [work/experiments/wgangp_v1/model_summary.json](../../work/experiments/wgangp_v1/model_summary.json):

- generator parameters: `359,041`
- critic parameters: `592,513`
- total parameters: `951,554`

So this was already a relatively compact model, not a very large SR network.

### Training schedule and hyperparameters

From [configs/wgangp_v1.yaml](../../configs/wgangp_v1.yaml):

- warm-start epochs: `5`
- GAN epochs: `100`
- warm-start batch size: `64`
- GAN batch size: `32`
- validation batch size: `32`
- learning rate for generator and critic: `1e-4`
- Adam betas: `(0.5, 0.9)`
- critic steps per generator step: `5`
- gradient penalty weight: `10.0`
- train ensemble size: `4`
- validation ensemble size: `8`

Sampler behavior:

- aggressive rain-weighted timestep oversampling was enabled
- thresholds: `[0.1, 1.0, 10.0]`
- target bin probabilities: `[0.10, 0.20, 0.35, 0.35]`

### Objective function

Warm start:

- raw MSE on rain
- plus small log-space MSE on rain

GAN phase:

- adversarial term from WGAN critic
- content term on the ensemble-mean rain field
- raw content weight: `100`
- log content weight: `10`

Important note:

The large absolute generator loss values in v1 were not themselves alarming because the total loss was dominated by `100 * raw_loss + 10 * log_loss`.

### v1 quantitative outcome

Best saved checkpoints:

- `best_full1998_rmse.pt`
  - epoch: `4`
  - phase: `warmstart`
  - evaluated full RMSE: `1.4369`
  - evaluated JJA RMSE: `2.2954`
- `best_jja_rmse.pt`
  - epoch: `7`
  - phase: `gan`
  - evaluated full RMSE: `1.4502`
  - evaluated JJA RMSE: `2.2857`

Interpretation:

- v1 improved over the bilinear baseline numerically
- the best full-field checkpoint occurred before GAN training had really matured
- GAN training did not produce a robust improvement trend
- after the early best epochs, validation generally drifted worse

### v1 qualitative outcome

Notebook inspection showed:

- predictions were smoother than the target
- rain occupied too much area
- localized thin HR structures were not reproduced well
- outputs often looked like a softened, spatially diffused version of coarse rain rather than realistic HR localization

So v1 achieved some RMSE improvement, but not convincing HR precipitation structure.

## Experiment 2: `wgangp_v2_occurrence_amount`

### Motivation

The main hypothesis after v1 was that the model formulation itself was encouraging drizzle-like dense outputs because:

- the generator always predicted a strictly positive field through `Softplus`
- the target is highly sparse
- global mean-based losses reward spatial spreading under uncertainty
- oversampling rainy scenes may have pushed the model toward predicting too much rain too often

So v2 changed the precipitation parameterization rather than simply scaling up the network.

### Architecture changes relative to v1

The backbone remained almost the same in size and topology:

- same LR stem and residual trunk
- same bilinear upsample to HR grid
- same HR topography fusion
- same HR residual trunk

The major change was the output head.

Instead of one rain head, v2 used two heads:

- `occurrence_logits`: wet/dry structure
- `amount_log`: transformed precipitation amount

Derived fields:

- `occ_prob = sigmoid(occurrence_logits)`
- `amount_log = Softplus(amount_head)` clamped to `[0, 6]`
- `amount_raw = expm1(amount_log)`
- `rain_final = occ_prob * amount_raw`

So the final rain field is gated by the wet-probability estimate.

The critic also changed slightly:

- it still ingests candidate rain, upsampled LR conditioning, and HR topography
- it can additionally ingest `occ_prob` as an extra candidate occurrence channel

### Parameter counts

From [work/experiments/wgangp_v2_occurrence_amount/model_summary.json](../../work/experiments/wgangp_v2_occurrence_amount/model_summary.json):

- generator parameters: `359,090`
- critic parameters: `592,801`
- total parameters: `951,891`
- automatically estimated occurrence positive weight: `7.1838`

So v2 was essentially the same size as v1. This was intentional: the experiment isolated target formulation and losses rather than capacity.

### Training schedule and hyperparameters

From [configs/wgangp_v2_occurrence_amount.yaml](../../configs/wgangp_v2_occurrence_amount.yaml):

- content pretrain epochs: `20`
- GAN finetune epochs: `40`
- GAN early-stop patience: `8`
- content batch size: `64`
- GAN batch size: `32`
- validation batch size: `32`
- learning rates: `1e-4` for both generator and critic
- Adam betas: `(0.5, 0.9)`
- critic steps: `5`
- gradient penalty weight: `10.0`
- train ensemble size: `4`
- validation ensemble size: `8`

Sampler behavior:

- aggressive rain oversampling was disabled
- standard shuffled minibatches were used

### Target construction

Additional targets were derived from HR rain using wet threshold `0.1 mm/hr`:

- `wet_target = 1` where `rain >= 0.1`
- `amount_target_log = log1p(rain)`

### Objective function

Content phase loss had four parts:

- occurrence loss: weighted BCE on `occurrence_logits`
- amount loss: masked L1 on `amount_log`, only where target is wet
- raw field loss: MSE on reconstructed `rain_final`
- log field loss: MSE on `log1p(rain_final)`

Loss weights:

- occurrence: `4.0`
- amount: `2.0`
- raw: `100.0`
- log: `10.0`
- adversarial: `0.05`

GAN phase used the same content losses plus a weak adversarial term.

### v2 quantitative outcome

From [work/experiments/wgangp_v2_occurrence_amount/metrics.csv](../../work/experiments/wgangp_v2_occurrence_amount/metrics.csv):

- best validation epoch was `15`
- phase at best epoch was still `content`
- best CSV row at epoch `15`:
  - full RMSE: `1.4060`
  - JJA RMSE: `2.2183`

Saved checkpoints validated after training:

- `best_full1998_rmse.pt`
  - epoch: `15`
  - phase: `content`
  - evaluated full RMSE: `1.4068`
  - evaluated JJA RMSE: `2.2196`
- `best_jja_rmse.pt`
  - epoch: `15`
  - phase: `content`
  - evaluated full RMSE: `1.4083`
  - evaluated JJA RMSE: `2.2223`

GAN fine-tuning behavior:

- GAN phase began at epoch `20`
- it did not produce an improved best checkpoint
- early stopping was triggered at epoch `27`
- log message in [train_20260413T012535Z.log](../../work/experiments/wgangp_v2_occurrence_amount/logs/train_20260413T012535Z.log) confirms `gan_bad_epochs = 8` with patience `8`

Interpretation:

- v2 improved numerically over v1
- removing oversampling and adding occurrence/amount structure helped the validation RMSE
- however, the best result still came from the deterministic content phase, not from adversarial fine-tuning
- once again, the GAN phase did not unlock realistic high-frequency rain structure

### v2 qualitative outcome

Notebook inspection again showed that predictions remained:

- too smooth
- too spatially dense
- too spread out relative to the HR target
- still much less localized than true HR precipitation

The outputs may have been somewhat less pathological than v1, but visually they were still not close to the HR ground truth morphology.

## Comparison Across Baseline, v1, and v2

Approximate validation ranking so far:

| Method | Best full-1998 RMSE | Best JJA-1998 RMSE | Best phase |
| --- | ---: | ---: | --- |
| Bilinear LR rain baseline | ~1.537 | ~2.430 | n/a |
| `wgangp_v1` best full checkpoint | 1.4369 | 2.2954 | warmstart |
| `wgangp_v1` best JJA checkpoint | 1.4502 | 2.2857 | early GAN |
| `wgangp_v2_occurrence_amount` best full checkpoint | 1.4068 | 2.2196 | content |
| `wgangp_v2_occurrence_amount` best JJA checkpoint | 1.4083 | 2.2223 | content |

The pattern is consistent:

- learned models beat bilinear interpolation
- v2 beats v1 on RMSE
- adversarial training is not delivering the main gain
- the metric improves modestly while the morphology remains unsatisfactory

## Why the Current Frameworks Likely Failed

The points below are not guesses in the abstract; they are grounded in the dataset properties and in the observed training behavior.

### 1. The official RMSE objective strongly rewards smoothing

Evidence:

- target rain is sparse and localized
- the mapping from LR inputs to HR rain is underdetermined
- best checkpoints come from content-only stages, not from GAN stages
- outputs look like spatially spread conditional averages

Interpretation:

When many HR outcomes are plausible for similar LR states, minimizing raw-field RMSE pushes the predictor toward a conservative conditional mean. For precipitation, that conditional mean is often a broadened low-to-moderate rain field rather than a thin intense structure.

This is likely the single most important reason the models look too smooth even when RMSE improves.

### 2. The conditional information is insufficient to uniquely determine HR rain structure

Evidence:

- LR-to-HR block-mean precipitation correlation is only moderate
- HR extremes are much larger and sharper than LR extremes
- even strong HR events may not be cleanly localized from LR rain alone

Interpretation:

The problem is not classical image restoration from a deterministic degradation operator. There is genuine ambiguity. Without additional temporal context or richer physical constraints, the model can only infer a likely distribution, not a unique HR realization.

### 3. The current backbone is smoothing-oriented

Evidence:

- shallow residual backbone
- direct bilinear upsampling from `10 x 10` to `50 x 50`
- no multiscale skip structure
- no explicit edge-preserving or localization-preserving pathway

Interpretation:

The generator architecture is compact and stable, but it is not especially well suited to reconstructing thin elongated precipitation structures. Bilinear upsampling followed by a small HR residual stack naturally biases toward smooth fields.

### 4. The stochastic mechanism is weak relative to the content losses

Evidence:

- both v1 and v2 use strong raw/log content terms
- validation and many training decisions use ensemble means
- in v2 the best epoch is still content-only
- the GAN stage never becomes the decisive source of improvement

Interpretation:

Even though noise is present, the optimization pressure is dominated by mean-field accuracy. That can cause the model to ignore stochastic degrees of freedom or use them only weakly. The resulting ensemble mean then behaves like a deterministic smoother.

### 5. v1 oversampling likely encouraged too much rain coverage

Evidence:

- v1 used aggressive rainy-scene sampling
- v1 outputs were notably dense and widespread
- v2 disabled oversampling and improved RMSE somewhat

Interpretation:

Oversampling severe rain scenes can be helpful for event learning, but in a very sparse target regime it can also distort the implicit class prior and encourage false wet area. The v2 improvement after removing it supports that concern.

### 6. The v2 gating still remains too soft

Evidence:

- v2 predicts `occ_prob` and multiplies it by amount
- predicted fields still look fuzzy and spread out
- the model is not clearly learning sharply sparse wet masks

Interpretation:

A continuous sigmoid probability multiplied by continuous amount is still easy for the network to use as a soft drizzle field. If occurrence probabilities remain broad rather than near-binary, the final rain field remains spatially diffuse.

### 7. The adversarial phase appears misaligned with the actual optimization goal

Evidence:

- v1 best full-field checkpoint was in warmstart
- v2 best checkpoint was in content pretrain
- GAN phases in both experiments failed to improve the best validation RMSE
- early stopping in v2 was triggered specifically during GAN fine-tuning

Interpretation:

At least in the current formulation, the adversarial term is either too weak to help structure, or it is pushing in a direction that does not improve the challenge metric. The current critic/generator game is not recovering the desired precipitation morphology.

## Additional Observations Worth Highlighting to an Expert Reviewer

### The models are not obviously under-parameterized in the simplest sense

Both models are under 1 million trainable parameters total, which is modest but not trivially tiny for this domain size. The failure mode does not look like classic underfitting alone. The models do learn something useful and beat bilinear interpolation.

### The visual failure is more severe than the RMSE failure

This distinction matters. Numerically, v2 is better than v1. Visually, both are still unsatisfactory. This suggests that RMSE is hiding structural deficiencies that matter scientifically, even if they matter less to the competition score.

### The main problem may no longer be "GAN vs not GAN"

The evidence now suggests that the bigger issue is how sparse precipitation is represented and optimized, not merely whether the model is adversarial, deterministic, or stochastic.

## Plausible Next Research Directions to Discuss with an Expert Agent

The points below are intentionally framed as research questions rather than commitments.

### 1. Stronger deterministic occurrence-plus-amount architecture

The most natural next step is likely a stronger deterministic model before returning to stochastic generation.

Candidate direction:

- encoder-decoder or U-Net-style multiscale architecture
- separate occurrence and amount pathways or heads
- stronger localization-preserving skip connections
- continued use of HR topography as conditioning

Reason:

The current experiments suggest the main missing ingredient may be structural inductive bias for sparse localization rather than stochastic sampling alone.

### 2. Sharper precipitation-aware output parameterization

Potential questions:

- should occurrence be encouraged toward near-binary masks more explicitly?
- should the final field be modeled as a mixture with a point mass at zero?
- should the amount head be trained only on wet pixels with stronger masking logic?

Reason:

The v2 sigmoid-gated formulation helped RMSE but still produced soft wet areas.

### 3. Better precipitation-aware auxiliary losses

Potential directions to investigate:

- wet/dry skill losses or thresholded event losses
- boundary or gradient losses focused on wet regions
- asymmetric penalties for false wet area vs false dry area
- multi-threshold precipitation skill losses

Reason:

Uniform global MSE-style field losses likely underweight the structure that distinguishes HR precipitation from blurred drizzle.

### 4. Temporal context

Potential direction:

- condition on neighboring 6-hourly frames rather than a single timestep only

Reason:

Localized precipitation evolution may be much easier to infer with short-range temporal context, especially for organized events.

### 5. Reconsider whether adversarial training is the right next stochastic framework

The current evidence does not support simply iterating the present GAN recipe.

A more fundamental stochastic framework could be considered later, but the current results do not yet prove that diffusion is the immediate best next step. The report to an expert reviewer should explicitly ask whether the next move should be:

- a stronger deterministic sparse-rain model first
- a latent-variable conditional model
- a diffusion-style conditional generative model
- or a hybrid two-stage deterministic-plus-stochastic approach

## Bottom-Line Assessment

### What succeeded

- data handling and experiment infrastructure are in place and working
- the models learned nontrivial skill over bilinear interpolation
- v2 improved over v1 numerically
- the sparse-rain reformulation was directionally helpful

### What failed

- neither experiment reproduced realistic HR precipitation morphology
- the current adversarial training setup did not deliver the intended benefit
- the models still generate overly diffuse precipitation fields
- the best checkpoints came from content-driven training rather than from the GAN game

### Practical conclusion

The project has **not stalled technically**, but it **has stalled scientifically at the level of precipitation structure**. The next modeling step should probably not be a small hyperparameter tweak. The evidence now points toward a more substantive redesign of the predictive framework, with special attention to:

- sparse occurrence/intensity decomposition
- structural inductive bias for localization
- losses that better reflect sparse precipitation morphology
- possibly temporal context

