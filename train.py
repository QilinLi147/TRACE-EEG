import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from features import extract
from model import fit_predict


def main():
    parser = argparse.ArgumentParser(
        description="Train TRACE and explain unseen EEG recordings."
    )
    parser.add_argument("source", type=Path, help="NPZ with epochs and binary labels y")
    parser.add_argument("target", type=Path, help="NPZ with unlabelled epochs")
    parser.add_argument(
        "output", type=Path, help="New NPZ file for predictions and explanations"
    )
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        with np.load(args.source, allow_pickle=False) as data:
            y = data["y"]
            source = extract(data["epochs"])
        with np.load(args.target, allow_pickle=False) as data:
            target = extract(data["epochs"])
        result = fit_predict(source, y, target)

    with args.output.open("xb") as file:
        np.savez_compressed(file, **result)


if __name__ == "__main__":
    main()
