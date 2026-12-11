# Chlorophyll Prediction Model in the Monterey Bay Area

This model aims to predict chlorophyll values and fill in missing data in the Monterey Bay Area using earthaccess wind, sea surface temperature, and chlorophyll data products.

**Pipeline Order:**
```
tools/stack_ccmp_wind.py ─► configs/*.json ─► run.py ─► chlgap/config.py
   ─► chlgap/data.py ─► chlgap/preprocess.py ─► chlgap/dataset.py ─► chlgap/models/
   ─► chlgap/losses.py ─► chlgap/train.py ─► chlgap/evaluate.py      (training)
   ─► chlgap/predict.py ─► tools/plot_chl_distribution.py, tools/visualization.py   (prediction)
```

Below is a summary of important files present in this project for quick reference:

| File | Required | Role |
|---|---|---|
| [`run.py`](#runpy) | yes | Command-line entry point |
| [`configs/monterey_unet_ccmp.json`](#configsmonterey_unet_ccmpjson) | yes | Settings for one experiment |
| [`chlgap/__init__.py`](#chlgap__init__py) | yes | Marks the package |
| [`chlgap/config.py`](#chlgapconfigpy) | yes | Defaults, JSON, overrides, day windows |
| [`chlgap/data.py`](#chlgapdatapy) | yes | Read and align NetCDF stacks |
| [`chlgap/preprocess.py`](#chlgappreprocesspy) | yes | log10, reference map, standardization |
| [`chlgap/dataset.py`](#chlgapdatasetpy) | yes | Per-day input layers, pixel hiding |
| [`chlgap/models/__init__.py`](#chlgapmodels__init__py) | yes | Loads the model named in the config |
| [`chlgap/models/unet.py`](#chlgapmodelsunetpy) | yes | The U-Net |
| [`chlgap/losses.py`](#chlgaplossespy) | yes | Loss function |
| [`chlgap/train.py`](#chlgaptrainpy) | yes | Training loop |
| [`chlgap/evaluate.py`](#chlgapevaluatepy) | yes | Held-out scoring vs. baselines |
| [`chlgap/predict.py`](#chlgappredictpy) | yes | Gap filling, NetCDF output |
| [`chlgap/utils.py`](#chlgaputilspy) | yes | Device selection |
| [`tools/stack_ccmp_wind.py`](#toolsstack_ccmp_windpy) | before training | Builds the wind stack |
| [`tools/plot_chl_distribution.py`](#toolsplot_chl_distributionpy) | optional | Distribution plot |
| [`tools/visualization.py`](#toolsvisualizationpy) | optional | Daily before/after images |
| [Optional model and config files](#optional-files) | no | Alternative models and old configs |

## `run.py`

This file is the entry point for the system.  It reads the commands and loads settings, calling training or prediction.
**Usage**
```bash
python model/run.py config  --config model/configs/monterey_unet_ccmp.json [--set KEY=VALUE ...]
python model/run.py train   --config model/configs/monterey_unet_ccmp.json [--set KEY=VALUE ...]
python model/run.py predict --config model/configs/monterey_unet_ccmp.json [--ckpt FILE] [--files A B C] [--out FILE]
python model/run.py models
```

Important commands and options with their meanings are listed:

| Command | Does |
|---|---|
| `config` | Prints the full merged settings (defaults + JSON + `--set`) |
| `train` | Calls `chlgap.train.train(cfg)` |
| `predict` | Calls `chlgap.predict.predict(checkpoint, files, out)` |
| `models` | Lists model files in `chlgap/models/` |
 
| Option | Meaning |
|---|---|
| `--config FILE` | JSON settings file |
| `--set KEY=VALUE ...` | One-off overrides, e.g. `training.epochs=30`. In zsh, quote values containing `[ ]`: `--set 'inputs.chl_days=[-3,3]'` |
| `--ckpt FILE` | (predict) Checkpoint to use; default `output.checkpoint` |
| `--files A B C` | (predict) Input stacks; default: the files used in training |
| `--out FILE` | (predict) Output NetCDF; default `output.filled` |

## `configs/monterey_unet_ccmp.json`

This file may be used to store all settings for a single run.  The file can be altered to change the settings without modifying the code itself.
Note that any key without a value in the JSON will be defaulted to whichever value is set in config.py.

## `chlgap/__init__.py`

This file marks the chlgap/ folder as a Python package.  There is no code present, but the docstring lists modules in the order they are present in the pipeline.

## `chlgap/config.py`

This file builds the settings dictionary with defaults and the JSON values.  The `--set` overrides. The main functions of this file are:

| Function | Does |
|---|---|
| `load_config(path, overrides)` | Returns the merged settings; validates the windows |
| `day_ranges(inputs)` | Returns `{'chl': (first, last), 'sst': (...), 'wind': (...)}` day offsets. Also reads old `window`/`forcing_window`/`future` keys. |
| `_upgrade_inputs(new)` | Converts old window keys in a JSON file to the new ones, with a printed note |
| `_merge(base, new)` | Lays JSON over defaults; unknown keys raise an error |
| `_parse_value(text)` | Reads a `--set` value as JSON (numbers, lists, `null`, `true`), otherwise as text |

And finally, the default values:

| Setting | Default |
|---|---|
| `data.files` | `[]` |
| `data.chl` / `data.sst` | `chlor_a` / `sst` |
| `data.u`, `data.v`, `data.wspd`, `data.bbox` | `null` |
| `split.val_years`, `split.test_years`, `split.val_dates`, `split.test_dates` | `[]` |
| `inputs.chl_days` / `inputs.sst_days` / `inputs.wind_days` | `[-2, 2]` / `[-5, 0]` / `[-5, 0]` |
| `inputs.clim` | `auto` |
| `model.name` / `model.params` | `unet` / `{}` |
| `training.epochs`, `batch`, `lr`, `weight_decay` | `60`, `8`, `0.002`, `0.0001` |
| `training.patience`, `vis_weight`, `patch`, `workers`, `seed` | `10`, `0.1`, `null`, `0`, `0` |
| `output.checkpoint` | `model/checkpoints/monterey_bay_chl_gapfill_unet.pt` |
| `output.filled` | `data/output/monterey_bay_chl_gapfilled.nc` |
 
**Rules enforced**
- A window's first day must not be after its last day.
- `chl_days` must include 0, the day being filled.
- Setting `model.name` with `--set` (without `model.params`) resets `model.params` to `{}`.
- Old conversion: `window: 7, forcing_window: 10, future: 0` becomes chl `[-6, 0]`, SST and wind `[-9, 0]`.

## `chlgap/data.py`

This file reads any NetCDF files and stacks and aligns them onto a single grid and one calendar.  The chlorophyll stack defines both.

The main functions are:
| Function | Does |
|---|---|
| `_std_coords(ds)` | Renames coordinates (`latitude`→`lat`, `longitude`→`lon`, `valid_time`→`time`), makes `time` the dimension when it is stored along `day`, drops missing times, converts 0–360° longitudes, sorts 1-D axes |
| `load_stack(paths, chl, sst, u, v, wspd, bbox)` | Finds each variable by name across all files, averages to daily, interpolates SST and wind onto the chlorophyll grid and calendar, returns arrays |
| `fill_dynamic(x, sea)` | Fills SST/wind gaps: linear in time, then nearest pixel in space, then the overall mean |

The inputs are file paths and variable names from config.data.  The outputs from `load_stack` are of form:

| Key | Shape | Content |
|---|---|---|
| `time` | T | Daily dates, first to last chlorophyll date |
| `lat`, `lon` | H, W | Chlorophyll grid |
| `chl` | T × H × W | Raw chlorophyll, NaN in gaps |
| `sst` | T × H × W | SST in °C |
| `wind` | T × C × H × W | C = 2 for u/v, 1 for speed |

## `chlgap/preprocess.py `

This file turns the raw values into the network's values.  Standardizes log10 departures from the reference map, uses training-day statistics only.

The main components are:

| Name | Does |
|---|---|
| `Prep` | Holds the normalization numbers: chlorophyll log mean/std, SST mean/std, wind mean/std per component, reference-map mode. Saved in the checkpoint. |
| `doy_climatology(logc, doy, train_idx, smooth, mode)` | Builds the reference map (366 × H × W) from training days. `mean`: one per-pixel average for every day. `seasonal`: one map per day of year, smoothed over 31 days. |
| `Cube(raw, prep, train_idx, clim, sea, clim_mode)` | Holds every preprocessed array: `logc`, `obs` (observed mask), `sea` (ocean mask), `anom` (standardized anomaly, 0 where missing), `clim_t`, `sst`, `wind` |

## `chlgap/dataset.py`

This file builds one training or prediction sample for each day.  It hides some observed pixels behind cloud shapes during training.

**Class `GapDataset(cube, idx, days, train, patch, min_obs_frac, seed)`**
 
| Method | Does |
|---|---|
| `__init__` | Keeps days with a full input window; in training, also requires at least 5% of the ocean observed. Collects cloud-mask donor days (2–95% coverage). |
| `n_channels(days, n_wind)` | Input channel count: `2 × chl days + SST days + wind days × n_wind + 4` |
| `_inputs(t, hide)` | Stacks the layers for day t; `hide` erases those pixels on day t only |
| `__getitem__(i)` | Returns `(x, y, m_hid, m_vis, t)` |
 
**Input layers for day t (current windows: 32 channels)**
 
| Channels | Content |
|---|---|
| 0–4 | Chlorophyll anomaly, t−2 … t+2 |
| 5–9 | Observed masks, same days |
| 10–15 | SST, t−5 … t |
| 16–27 | Wind u and v, t−5 … t |
| 28 | Reference map |
| 29 | Sea mask |
| 30–31 | Sine and cosine of day of year |
 
## `chlgap/models/__init__.py`

This file loads the model in `config.model` and ensures the output format of every model is the same.

| Name | Does |
|---|---|
| `build_model(spec, in_channels)` | Loads the model file, checks that `params` are accepted by its `build()`, returns it wrapped in `ModelAdapter` |
| `ModelAdapter` | Converts any model output (`(mu, log_sigma)`, a 2-channel tensor, or a 1-channel mean) to `(mu, log_sigma)`, each `[B, 1, H, W]`; clamps log σ to [−5, 3]; checks output size = input size |
| `_load_module(name)` | A name loads `chlgap/models/<name>.py`; a path loads any `.py` file |
| `available()` | Lists model files not starting with `_` |

## `chlgap/models/unet.py`

This is the default residual U-net model.

| Name | Does |
|---|---|
| `ConvBlock(cin, cout, groups, drop)` | conv 3×3 → GroupNorm → SiLU → (dropout) → conv 3×3 → GroupNorm → SiLU, plus a residual shortcut. Replicate padding at edges. |
| `UNet(cin, base, depth, drop)` | Encoder (max-pool, ConvBlock) × depth; decoder (transposed conv, skip concatenation, ConvBlock) × depth; 1×1 head to μ and log σ |
| `build(in_channels, base=32, depth=3, dropout=0.1)` | Entry point used by the loader |

## `chlgap/losses.py`

This file calculates training loss.

`nll_loss(mu, logsig, y, w)`: the Gaussian negative log-likelihood,
`½((y − μ)/σ)² + log σ`, averaged with per-pixel weights `w`.
 
| Pixel | Weight |
|---|---|
| Observed and hidden | 1 |
| Observed and visible | `training.vis_weight` (0.1) |
| Not observed | 0 |

## `chlgap/train.py`

This file splits days by time, trains, and keeps the best epoch after scoring it on held-out periods.  It also saves checkpoints and metrics.

| Function | Does |
|---|---|
| `split_indices(time, val_years, test_years, val_dates, test_dates)` | Marks validation and test days; everything else trains. Overlap is an error. |
| `run_epoch(model, loader, opt, sched, dev, vis_weight)` | One pass; returns mean loss and mean squared error on hidden pixels. Clips gradients to norm 1.0 when training. |
| `train(cfg)` | The full run (steps below) |
 
**Steps in `train`**
1. Set seeds; load data; split; build `Cube` with training-only statistics.
2. Drop training days whose future window reaches into a held-out block (2 days with `chl_days [-2, 2]`).
3. Build datasets and the model.
4. AdamW (`lr`, `weight_decay`) with a one-cycle schedule, 10% warm-up.
5. Each epoch: train; validate with fixed clouds; print loss and hidden-pixel RMSE.
6. Save the checkpoint only when validation RMSE improves; stop after `patience` epochs without improvement, never during warm-up.
7. Reload the best checkpoint, run `evaluate` on validation and test, write metrics.
 
**Outputs**
 
| File | Content |
|---|---|
| `output.checkpoint` (`.pt`) | Weights, full config, `Prep` statistics, channel count, whether σ is predicted, reference map, sea mask |
| `<checkpoint>.metrics.json` | `val` and `test` scores per method, plus the config |

## `chlgap/evaluate.py`

This file scores the model and baselines on hidden pixels in the periods held out.

| Function | Does |
|---|---|
| `evaluate(model, cube, ds, dev, tag)` | Hides pixels with a fixed seed, scores every method, prints and returns the results |
| `_carry(cube, reverse, max_age)` | Last (or next) valid value at each pixel and its age, up to 10 days |
| `_persistence_field(cube)` | Last valid value carried forward up to 10 days |

## `chlgap/predict.py`

This file fills in every day's gaps with the checkpoint that was trained and writes a single NetCDF file output.

Edge days are missed (the first 5 days and last 2 days of record).

## `chlgap/utils.py`

This is where the network run location is selected - NVIDIA GPUs, Apply GPU, or CPU.  Used in `train.py` and `predict.py`.
