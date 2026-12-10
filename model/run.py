#!/usr/bin/env python3
"""Entry point. Run from the project root:

  python model/run.py train   --config model/configs/monterey_unet.json
  python model/run.py predict --config model/configs/monterey_unet.json
  python model/run.py models                    # list the swappable models
  python model/run.py config  --config ...      # print the full merged config

Override any config value without editing the file:
  python model/run.py train --config model/configs/monterey_unet.json \
      --set training.epochs=5 model.name=unet_basic output.checkpoint=model/checkpoints/try.pt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chlgap.config import load_config          # noqa: E402
from chlgap.models import available            # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "predict", "models", "config"])
    p.add_argument("--config", help="JSON config file")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config values, e.g. training.epochs=5")
    p.add_argument("--ckpt", help="predict: checkpoint (default: output.checkpoint in config)")
    p.add_argument("--files", nargs="+", help="predict: input files (default: those used in training)")
    p.add_argument("--out", help="predict: output NetCDF (default: output.filled in config)")
    a = p.parse_args()

    if a.command == "models":
        print("models in chlgap/models/:", ", ".join(available()))
        return
    cfg = load_config(a.config, a.set)
    if a.command == "config":
        print(json.dumps(cfg, indent=2))
    elif a.command == "train":
        from chlgap.train import train
        train(cfg)
    else:
        from chlgap.predict import predict
        predict(a.ckpt or cfg["output"]["checkpoint"], a.files,
                a.out or (cfg["output"]["filled"] if a.config else None))


if __name__ == "__main__":
    main()
