# GeoSciAI2026 Dataset Characteristics

## Scope

This note summarizes the local dataset structure and the main practical characteristics that matter for modeling.

## File inventory

### Low-resolution inputs: `data/lr_data/`

Dynamic yearly variables on a `10 x 10` grid:

- `rain`
- `temp`
- `slp`
- `ua850`
- `va850`
- `ta850`
- `hus850`

Static variable on the same LR grid:

- `zs`

Training years available:

- `1994`
- `1995`
- `1996`
- `1997`
- `1998`

Hidden-evaluation LR inputs available for JJA 2003:

- `rain_JJA2003_10x10.npz`
- `temp_JJA2003_10x10.npz`
- `slp_JJA2003_10x10.npz`
- `ua850_JJA2003_10x10.npz`
- `va850_JJA2003_10x10.npz`
- `ta850_JJA2003_10x10.npz`
- `hus850_JJA2003_10x10.npz`

### High-resolution targets/conditioning: `data/hr_data/`

Dynamic yearly variables on a `50 x 50` grid:

- `rain`
- `t`

Static variable on the HR grid:

- `zs`

Training years available:

- `1994`
- `1995`
- `1996`
- `1997`
- `1998`

## Shapes and snapshot counts

### LR shapes

- Most yearly dynamic LR arrays have shape `(1460, 10, 10)`
- `1996` arrays have shape `(1464, 10, 10)`
- Hidden-evaluation JJA 2003 LR arrays have shape `(368, 10, 10)`
- Static LR topography has shape `(10, 10)`

### HR shapes

- Most yearly dynamic HR arrays have shape `(1460, 50, 50)`
- `1996` arrays have shape `(1464, 50, 50)`
- Static HR topography has shape `(1, 50, 50)`

### Totals

- LR files: `43`
- HR files: `11`
- LR training snapshots across 1994-1998: `7304`
- HR training snapshots across 1994-1998: `7304`
- LR hidden-evaluation snapshots for JJA 2003: `368`
- Total available LR snapshots including hidden eval: `7672`
- Total paired training snapshots: `7304`

## Most likely temporal arrangement

The yearly snapshot counts strongly indicate that each yearly tensor is a full-calendar-year time series at 6-hourly cadence:

- `365 x 4 = 1460`
- `366 x 4 = 1464`
- JJA 2003 has `92 x 4 = 368`

This matches the challenge statement that the data cadence is 6-hourly and that the hidden evaluation period is JJA 2003.

So the most likely interpretation is:

- index `0` is the first 6-hour slot of the year
- indices then proceed sequentially through the calendar year
- `1996` has 4 extra snapshots because it is a leap year
- JJA 2003 contains all 6-hourly slots for June, July, and August 2003 only

Important caveat:

- the local files do not include explicit timestamp arrays, so this interpretation is extremely plausible from the counts and challenge description, but the tensors themselves do not expose per-snapshot datetimes directly.

## Grid relationship

- LR domain size: `10 x 10`
- HR domain size: `50 x 50`
- Upscaling factor: `5` in each spatial direction
- Each LR cell corresponds spatially to a `5 x 5` block on the HR grid

## Data types

The dataset mixes native float32 and big-endian float32.

### Native float32

- LR `rain`, `temp`, `slp`, `zs`
- HR `rain`, `t`, `zs`

### Big-endian float32 (`>f4`)

- LR `hus850`
- LR `ta850`
- LR `ua850`
- LR `va850`

Practical implication:

- loaders should cast all arrays to native `float32` before model use.

## Pairing and physical relationship across scales

The LR and HR training data look time-paired, but the relationship is variable-dependent.

### Temperature pairing

Block-mean HR temperature compared against LR temperature is extremely well aligned:

- yearly correlation is about `0.986` to `0.988`

This strongly supports the idea that LR and HR yearly tensors are synchronized in time.

### Precipitation pairing

Block-mean HR precipitation compared against LR precipitation is only moderately aligned:

- yearly correlation is about `0.367` to `0.437`

This is still consistent with temporal pairing, but it shows that HR rain is not simply a downsampled or sharpened version of LR rain.

## Precipitation sparsity and intermittency

HR precipitation is sparse.

Across training years:

- fraction of HR cells with rain `> 0`: about `0.219` to `0.258`
- fraction of HR cells with rain `> 0.1 mm/hr`: about `0.106` to `0.133`
- fraction of HR cells with rain `> 1 mm/hr`: about `0.044` to `0.063`

At the scene level:

- fraction of timesteps with at least one HR cell above `0.1 mm/hr`: about `0.543` to `0.601`
- fraction of timesteps with at least one HR cell above `10 mm/hr`: about `0.096` to `0.125`

Interpretation:

- many timesteps are mostly dry or weakly rainy
- even rainy timesteps often contain only localized active regions
- rare intense events exist and are important because they dominate visual structure and can affect RMSE disproportionately

## Extremes and mismatch between LR and HR rain

HR extremes are substantially larger than LR extremes.

Examples from the local statistics:

- LR yearly rain maxima are roughly `30` to `40 mm/hr`
- HR yearly rain maxima are roughly `92` to `161 mm/hr`

Representative heavy-rain cases show that:

- HR rain can contain localized strong peaks even when LR rain is weak or spatially diffuse
- LR rain alone is therefore not sufficient to reconstruct the HR target faithfully

This supports treating the task as conditional stochastic downscaling rather than classical deterministic super-resolution.

## Topography

Topography is likely a key conditioning signal.

Summary:

- LR `zs` has shape `(10, 10)`
- HR `zs` has shape `(1, 50, 50)`
- LR `zs` and HR block-mean `zs` are strongly correlated, but not identical
- HR `zs` contains substantially richer local structure than bilinearly upsampled LR `zs`

Practical implication:

- use both LR `zs` and HR `zs` in the model conditioning
- do not treat topography as a prediction target

## Suggested mental picture of the dataset

A good working mental model is:

- each year is a sequential 6-hourly atmospheric time series over one fixed region
- LR inputs describe the large-scale meteorological state on a coarse `10 x 10` grid
- HR outputs provide precipitation truth and surface temperature on a much finer `50 x 50` grid
- topography is fixed in time and likely crucial for explaining where rain localizes on the HR grid
- the learning problem is paired in time but not a simple synthetic degradation-reconstruction setup
- precipitation is sparse, intermittent, and spatially localized, so the conditional mapping from LR state to HR rain is underdetermined in many cases

## Modeling implications

- train/validation splitting should preserve the year structure
- normalization should be computed on training years only
- precipitation losses and metrics must pay attention to raw-space behavior because the official score is RMSE in mm/hr
- full-field training is natural because the domain is small
- rainy-sample imbalance is real and likely worth addressing during training
- stochastic conditional models are well motivated because HR rain structure is often not uniquely determined by LR rain alone
