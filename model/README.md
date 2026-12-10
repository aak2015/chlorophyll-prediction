# chlgap: chlorophyll gap filling for Monterey Bay

Fills cloud gaps in daily satellite chlorophyll maps with a U-Net. For each day
it uses that day's clear pixels, chlorophyll from nearby days, and recent sea
surface temperature (SST) and wind. Observed pixels are never changed.

All commands are run from the **project root** (the `Oceanography` folder).
Paths in configs are relative to that folder unless they are absolute.

---

## Quick start

```bash
source venv/bin/activate
python model/run.py config  --config model/configs/monterey_unet_ccmp.json
python model/run.py train   --config model/configs/monterey_unet_ccmp.json
python model/run.py predict --config model/configs/monterey_unet_ccmp.json
python model/tools/plot_chl_distribution.py data/output/monterey_bay_chl_gapfilled_ccmp_twosided.nc
```

1. `config` prints every setting, so you can check files, windows and output names before a long run.
2. `train` trains, scores the model on held-out months, and saves the checkpoint and its metrics.
3. `predict` writes the gap-filled NetCDF.
4. The last line plots observed vs. filled chlorophyll.

---

## Folder layout

```
model/
├── run.py                       entry point: train | predict | models | config
├── configs/
│   └── monterey_unet_ccmp.json  main config: CCMP wind, current windows
├── tools/
│   ├── stack_ccmp_wind.py       raw CCMP files -> daily wind stack on the chl grid
│   └── plot_chl_distribution.py observed vs. filled chlorophyll histogram
└── chlgap/
    ├── config.py                defaults, JSON loading, --set overrides, day windows
    ├── data.py                  read .nc stacks, align on the chl grid + daily calendar
    ├── preprocess.py            log10, reference map, standardization
    ├── dataset.py               input layers per day; hides pixels during training
    ├── models/__init__.py       loads the model named in the config
    ├── models/unet.py           the U-Net (default model)
    ├── losses.py                Gaussian negative log-likelihood
    ├── train.py                 time split, training loop, best-epoch selection
    ├── evaluate.py              held-out skill vs. baselines
    ├── predict.py               fill gaps with a checkpoint, write NetCDF
    └── utils.py                 picks GPU (NVIDIA or Apple) or CPU
```

Other files in `configs/` or `chlgap/models/` are optional examples. Nothing
depends on them.

---

## Step-by-step workflow

### 0. Environment (once)

```bash
cd ~/Downloads/Research/Oceanography
source venv/bin/activate
pip install torch xarray netCDF4 scipy pandas matplotlib
```

### 1. Build the wind stack from raw CCMP files

CCMP V3.1 L4 files are one per day, named `CCMP_Wind_Analysis_YYYYMMDD_V03.1_L4.nc`.
The tool:

- takes the grid and the date range from your chlorophyll stack;
- averages the four 6-hourly steps of each day;
- interpolates onto the chlorophyll grid;
- lists any days with no file.

```bash
python model/tools/stack_ccmp_wind.py \
    --raw "data/raw/ccmp/CCMP_Wind_Analysis_*_V03.1_L4.nc" \
    --grid data/datastacks/stacked_chlorophyll.nc \
    --out data/datastacks/stacked_wind_ccmp.nc
```

Keep the quotes around `--raw`, so the tool, not the shell, expands the `*`.
Output variables: `wind_u`, `wind_v`, `wind_speed` (m/s), `n_obs`.
Check two numbers in its output: `missing 0` on the first line, and
`empty days 0` on the last.

Stack chlorophyll and SST first with your own scripts. All three stacks must
cover the same dates and use the same grid.

### 2. Point the config at your data

Edit `data.files` in `model/configs/monterey_unet_ccmp.json`. Data on an
external drive is fine; use full paths (`ls /Volumes` shows the drive name):

```json
"files": [
  "/Volumes/Ocean Drive/stacks/stacked_chlorophyll.nc",
  "/Volumes/Ocean Drive/stacks/stacked_sst.nc",
  "/Volumes/Ocean Drive/stacks/stacked_wind_ccmp.nc"
]
```

Do not list two files that contain the same variable, for example an old
`stacked_wind.nc` next to `stacked_wind_ccmp.nc`. Both contain `wind_speed`,
and overlapping days would be averaged; a warning is printed if this happens.

If the record length changed, update `split.val_dates` and `split.test_dates`.

### 3. Check the settings

```bash
python model/run.py config --config model/configs/monterey_unet_ccmp.json
```

### 4. Train

```bash
python model/run.py train --config model/configs/monterey_unet_ccmp.json
```

What it prints, in order:

| Line | Meaning |
|---|---|
| `grid 40x50, N days (...); sea pixels ..., mean chl coverage ..; train/val/test days ...; climatology: mean` | Data loaded and split. `climatology: mean` is expected for records under 3 years. |
| `input days relative to t: chl (-2, 2), sst (-5, 0), wind (-5, 0)` | The input windows in use |
| `dropped 2 training days next to held-out periods` | Training days whose future window would reach into validation/test |
| `model 'unet': 32 input channels, 2.02M params, device mps` | Model size and device (`cuda`, `mps` or `cpu`) |
| `ep  1  NLL train ... val ...  \|  hidden-pixel RMSE log10 train ... val ...` | One line per epoch. Validation RMSE should fall over the first epochs. |
| `early stop` | Printed if 10 epochs passed without validation improvement; otherwise training runs all epochs |
| `[val]` and `[test]` tables | Final scores (step 5) |
| `saved <checkpoint> (+ .metrics.json)` | Done |

Training runs up to 60 epochs and stops after 10 epochs without validation
improvement (never during the first 10% warm-up). The checkpoint kept is the
epoch with the lowest validation RMSE on hidden pixels.

### 5. Read the scores

Scores are in `<checkpoint>.metrics.json`, also printed at the end of
training. They are computed on observed pixels that were deliberately hidden
in the held-out months. Every method is scored on the same pixels.

| Method | Prediction |
|---|---|
| `model` | The U-Net |
| `clim` | Anomaly 0: "a normal day" |
| `persist` | Last clear value at that pixel within 10 days, never day t itself |
| `interp` | Straight line in time between the nearest clear values before and after day t. Reported when `chl_days` includes later days. |

| Score | Meaning |
|---|---|
| `rmse_log10` | Typical error in log10 units. 0.1 ≈ ±26%, 0.3 ≈ ×/÷ 2, 0.45 ≈ ×/÷ 2.8 |
| `bias_log10` | Average signed error. Positive = model runs high. |
| `r2_anom` | Share of departures from normal explained. 1 perfect, 0 = climatology level. |
| `n` | Number of pixels scored. Persistence can be slightly lower: no clear value in the last 10 days. |
| `z_std`, `cover_68` | Uncertainty check. About 1.0 and 0.68 = honest σ; `z_std` above ~1.3 = overconfident. |

**The model is useful only if its `rmse_log10` is below every baseline on
the test period.** With the current windows, the baseline that matters is
`interp`.

### 6. Fill the gaps

```bash
python model/run.py predict --config model/configs/monterey_unet_ccmp.json
```

Writes `output.filled`, currently `data/output/monterey_bay_chl_gapfilled_ccmp_twosided.nc`:

| Variable | Meaning |
|---|---|
| `chl_filled` | Satellite value where observed, model value elsewhere (mg m⁻³). The main product. |
| `chl_model` | Model estimate everywhere, for comparison with observations |
| `log10_chl_sigma` | 1-σ uncertainty in log10 units: chlorophyll is likely within ×/÷ 10^σ |
| `fill_flag` | 1 observed, 2 filled, 0 no value (land, or an edge day) |

Edge days: the first 5 and the last 2 days of the record have no full input
window and are not filled. The file attributes `input_days` and
`edge_days_note` record this.

`chl_model` and filled values are medians, not means, because the model works
in log10 space.

Settings come from the checkpoint, not from the current config. Each checkpoint
predicts with the windows and variables it was trained with. Options:
`--ckpt FILE` (another checkpoint), `--files A B C` (other input files on the
same grid), `--out FILE`.

### 7. Plot the distribution

```bash
python model/tools/plot_chl_distribution.py data/output/monterey_bay_chl_gapfilled_ccmp_twosided.nc
```

The plot compares observed pixels (solid line) with filled pixels (dashed), on
a log axis. It prints the median and 5th–95th percentiles of each group, and
saves `chl_distribution.png` next to the input file.

**Always pass the file path:** without one, the script reads the old default
name `monterey_bay_chl_gapfilled.nc`.

Filled values are usually narrower than observed ones. This describes the
output; it does not validate it.

### 8. Daily images (if you use `tools/visualization.py`)

Set its `AFTER` path to the new output file before running it:
`data/output/monterey_bay_chl_gapfilled_ccmp_twosided.nc`.

---

## Overwriting

- Training overwrites `output.checkpoint` and its `.metrics.json` if a file of
  that name already exists.
- Prediction overwrites `output.filled`.
- Nothing else is deleted, and old runs never affect new ones.

Give each experiment its own output names, either in the config or on the
command line:

```bash
python model/run.py train --config model/configs/monterey_unet_ccmp.json \
    --set 'inputs.sst_days=[-2,2]' \
          output.checkpoint=model/checkpoints/sst_pm2.pt \
          output.filled=data/output/sst_pm2.nc
```

---

## Settings reference

Set a value in the JSON, or override it for one run with `--set section.key=value`.

**On a Mac (zsh), quote any value containing `[ ]`, spaces or quotes:**
`--set 'inputs.chl_days=[-3,3]'`. Unquoted brackets make zsh stop with
"no matches found".

| Setting | Default | Meaning |
|---|---|---|
| `data.files` | `[]` | Input stacks. Any mix of files; variables are found by name. |
| `data.chl` | `chlor_a` | Chlorophyll variable: raw mg m⁻³, not log10 or standardized |
| `data.sst` | `sst` | SST variable (°C or K; Kelvin is detected) |
| `data.u`, `data.v` | `null` | Wind components (`wind_u`, `wind_v` for CCMP) |
| `data.wspd` | `null` | Wind speed. Set to `null` when u/v are used. |
| `data.bbox` | `null` | Optional crop `[lon0, lon1, lat0, lat1]` |
| `split.val_dates`, `split.test_dates` | `[]` | Held-out periods, e.g. `[["2026-03-01","2026-04-30"]]` |
| `split.val_years`, `split.test_years` | `[]` | Held-out whole years, e.g. `[2023]` |
| `inputs.chl_days` | `[-2, 2]` | Chlorophyll days `[first, last]` relative to day t. Must include 0. |
| `inputs.sst_days` | `[-5, 0]` | SST days relative to day t |
| `inputs.wind_days` | `[-5, 0]` | Wind days relative to day t |
| `inputs.clim` | `auto` | Reference map: `mean` (one per-pixel average), `seasonal` (per day of year), `auto` = seasonal if training spans 3+ years |
| `model.name` | `unet` | File in `chlgap/models/`, or a path to a `.py` file |
| `model.params` | `{}` | Passed to the model. For `unet`: `base` 32, `depth` 3, `dropout` 0.1 |
| `training.epochs` | `60` | Maximum epochs |
| `training.batch` | `8` | Days per weight update |
| `training.lr` | `0.002` | Peak learning rate (AdamW, one-cycle schedule, 10% warm-up) |
| `training.weight_decay` | `0.0001` | AdamW weight decay |
| `training.patience` | `10` | Epochs without improvement before stopping |
| `training.vis_weight` | `0.1` | Loss weight on observed pixels that were not hidden |
| `training.patch` | `null` | Random crop size; only useful for much larger grids |
| `training.workers` | `0` | Keep at 0 (data-loading processes would repeat the same hidden pixels) |
| `training.seed` | `0` | Random seed, for reproducible runs |
| `output.checkpoint` | `model/checkpoints/monterey_bay_chl_gapfill_unet.pt` | Saved model; folders are created |
| `output.filled` | `data/output/monterey_bay_chl_gapfilled.nc` | Prediction output |

The main config overrides the two output names with `..._ccmp_twosided`.

### Input windows

Day offsets are relative to the filled day t and include both ends:

```
             t-5  t-4  t-3  t-2  t-1   t   t+1  t+2
chlorophyll                  ■    ■    ■    ■    ■     [-2, 2]  5 days
SST          ■    ■    ■    ■    ■    ■                [-5, 0]  6 days
wind (u, v)  ■    ■    ■    ■    ■    ■                [-5, 0]  6 days
```

- **Channel count:** each chlorophyll day adds a map and an observed mask; each
  wind day adds u and v; 4 context layers are always added (reference map, sea
  mask, sine and cosine of day of year). Current total:
  5×2 + 6 + 6×2 + 4 = 32.
- **Days after t (positive offsets):** the model can fill past records but
  cannot run in real time, and the last days of the record are not filled.
- **Changing any window or wind variable changes the network:** retrain.
- **Old configs and checkpoints are converted automatically:**
  `window: 7, forcing_window: 10, future: 0` becomes chl `[-6, 0]`, SST and
  wind `[-9, 0]`.

---

## Swapping the model

```bash
python model/run.py models
```

This lists the files in `chlgap/models/`. To use another one, set
`"model": {"name": "<file name without .py>", "params": {...}}`, or give a
path to any `.py` file.

A model file needs one function, `build(in_channels, **params)`, returning a
PyTorch module. Its output may be `(mu, log_sigma)`, a 2-channel tensor, or a
1-channel mean; with a mean only, no uncertainty is written. Changing
`model.name` with `--set` resets `model.params` to that model's defaults.

---

## Command reference

```
python model/run.py train   --config FILE [--set KEY=VALUE ...]
python model/run.py predict --config FILE [--ckpt FILE] [--files A B C] [--out FILE]
python model/run.py config  --config FILE [--set KEY=VALUE ...]
python model/run.py models
python model/tools/stack_ccmp_wind.py --raw "PATTERN" --grid CHL_STACK --out OUT.nc
python model/tools/plot_chl_distribution.py OUTPUT.nc
```

---

## Data requirements

- Regular lat/lon grid with 1-D `lat`/`lon` coordinates. `latitude`,
  `longitude` and 0–360° longitudes are handled.
- Time either as a dimension or as a `time` variable along another dimension,
  such as `day`.
- Daily or finer; sub-daily data is averaged to daily (UTC days).
- Chlorophyll in raw mg m⁻³. Values ≤ 0 or NaN count as missing.
- SST and wind are put on the chlorophyll grid and calendar automatically. A
  warning is printed if either is missing on more than 10% of days; those
  days are filled in time.
- Prediction must use the same grid as training.
- Checkpoints are Python pickles: load only checkpoints you made yourself.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `zsh: no matches found: inputs.chl_days=[...]` | Quote the value: `--set 'inputs.chl_days=[-3,3]'` |
| `FileNotFoundError` for a data file | Check the path; external drive mounted? (`ls /Volumes`) |
| `unknown config key '...'` | Typo in the JSON or `--set` key; see the settings reference |
| `inputs.chl_days must include 0` | The chlorophyll window must contain day t |
| `grid differs from training grid` | Predict on stacks with the training grid, or retrain |
| `this checkpoint was made by the old single-file script` | Retrain with `run.py` |
| Error mentioning `MPS` or "not implemented" | Prefix the command with `PYTORCH_ENABLE_MPS_FALLBACK=1` |
| `WARNING: 'sst' is missing on N of M chlorophyll days` | Informational: those days are interpolated in time. Check the stack's date range if N is large. |
| `WARNING: 'wind_speed' appears in 2 files` | Two files hold the same variable; remove one from `data.files` |
| Model scores tie `clim` exactly | The model did not learn; check the epoch lines and the reference map setting |