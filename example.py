"""Build two small synthetic inputs and test the public command line."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent


def waveform(row):
    rng = np.random.default_rng(int(row["seed"]))
    t = np.arange(7680) / 128
    phase = rng.uniform(-np.pi, np.pi, (2, 12, 1))
    beta = float(row["beta_uv"]) * np.sin(2 * np.pi * 23 * t + phase)
    alpha = 4 * np.cos(2 * np.pi * 10 * t + phase)
    return (alpha + beta + rng.normal(0, 3, (2, 12, len(t)))).astype("float32")


def run(folder):
    with (ROOT / "example.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    source = [r for r in records if r["split"] == "source"]
    target = [r for r in records if r["split"] == "target"]
    np.savez(
        folder / "source.npz",
        epochs=np.stack(list(map(waveform, source))),
        y=[int(r["y"]) for r in source],
    )
    query = np.stack(list(map(waveform, target)))

    def predict(name, x):
        np.savez(folder / f"{name}.npz", epochs=x)
        output = folder / f"{name}_predictions.npz"
        subprocess.run(
            [
                sys.executable,
                "-B",
                ROOT / "train.py",
                folder / "source.npz",
                folder / f"{name}.npz",
                output,
            ],
            check=True,
        )
        with np.load(output, allow_pickle=False) as archive:
            return dict(archive)

    batch = predict("target", query)
    first = predict("single", query[:1])
    c = batch["contributions"]
    assert c.shape == (len(target), 69) and len(set(batch["groups"])) == 69
    np.testing.assert_allclose(
        batch["intercept"] + c.sum(axis=1), batch["score"], rtol=0, atol=1e-9
    )
    np.testing.assert_array_equal(batch["decision"], batch["score"] >= 0)
    p, r = batch["joint"], batch["recurrence"]
    assert ((0 <= p) & (p <= r + 1e-12) & (r <= 1)).all()
    selected = batch["selected"]
    assert (selected.sum(axis=1) == 3).all()
    for sign in (-1, 1):
        side = sign * c > 1e-12
        np.testing.assert_array_equal((selected & side).any(1), side.any(1))
    for key in ("score", "decision", "recurrence", "joint", "contributions", "selected"):
        np.testing.assert_allclose(first[key][0], batch[key][0], rtol=0, atol=1e-9)
    print("Synthetic scores", batch["score"].round(6))
    print("Reconstruction, probabilities, selection and single-query checks passed.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
    elif len(sys.argv) == 2:
        directory = Path(sys.argv[1])
        directory.mkdir(parents=True, exist_ok=False)
        run(directory)
    else:
        raise SystemExit("Usage: python example.py [new-output-directory]")
