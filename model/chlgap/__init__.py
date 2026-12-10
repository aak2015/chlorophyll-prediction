"""chlgap: U-Net-style gap filling of satellite chlorophyll with SST and wind.

Modules, in the order data flows through them:
    data.py        read NetCDF stacks, align on the chlorophyll grid + daily calendar
    preprocess.py  log10, reference map (climatology), standardization  -> Cube
    dataset.py     one input stack per day; hide pixels behind real clouds -> GapDataset
    models/        the networks; pick one with "model": {"name": ...} in the config
    losses.py      Gaussian negative log-likelihood
    train.py       time split, training loop, checkpoint selection
    evaluate.py    held-out skill vs. climatology and persistence
    predict.py     fill gaps with a checkpoint, write NetCDF
    config.py      defaults + JSON config + command-line overrides
"""
