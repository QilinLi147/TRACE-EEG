"""Prepare TRACE inputs from local eyes-closed MAT or EDF recordings."""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import loadmat

from features import CHANNELS

MODMA = np.array([22, 9, 24, 124, 33, 122, 36, 104, 52, 92, 70, 83]) - 1
# Inferred from the Gülhane release scripts.
GULHANE = np.array([1, 5, 9, 13, 2, 6, 10, 14, 11, 15, 12, 16]) - 1
EDF_ORDER = "Fp1 F3 C3 P3 O1 F7 T3 T5 Fz Fp2 F4 C4 P4 O2 F8 T4 T6 Cz Pz".split()
MUMTAZ = [EDF_ORDER.index(c) for c in CHANNELS]


def epochs(eeg, fs, starts):
    pair = np.stack([eeg[:, t * fs : (t + 60) * fs] for t in starts]).astype(np.float32)
    if pair.shape != (2, 12, 60 * fs) or not np.isfinite(pair).all():
        raise ValueError("Expected two finite 60 s epochs on 12 channels")
    x = signal.filtfilt(*signal.iirnotch(50, 22, fs=fs), pair.astype(float))
    sos = signal.butter(6, [0.8, 40], fs=fs, btype="bandpass", output="sos")
    x = signal.sosfiltfilt(sos, x)
    return signal.resample_poly(x, 128, fs, axis=-1, padtype="line").astype(np.float32)


def read_mat(path, cohort):
    if cohort == "gulhane":
        x = loadmat(path, variable_names=["y"])["y"]
        if x.ndim != 2 or x.shape[0] != 23:
            raise ValueError("Expected Gülhane's 23-row signal matrix y")
        return x[GULHANE], 200
    mat = loadmat(path)
    arrays = [
        a
        for a in mat.values()
        if isinstance(a, np.ndarray) and a.ndim == 2 and a.shape[0] == 129 and a.shape[1] >= 75000
    ]
    if mat["samplingRate"].item() != 250 or len(arrays) != 1 or np.ptp(arrays[0][-1]):
        raise ValueError("Expected MODMA resting EEG at 250 Hz with a constant final row")
    return arrays[0][MODMA], 250


def read_edf(path):
    """Read only the two EDF layouts in Mumtaz nm000114 v1.0.0."""
    with path.open("rb") as file:
        header = file.read(256)
        offset, seconds, n = (int(header[i:j]) for i, j in [(184, 192), (236, 244), (252, 256)])
        if n not in (21, 23) or offset != (n + 1) * 256 or float(header[244:252]) != 1:
            raise ValueError("Unexpected EDF layout or record duration")
        fields = file.read(n * 256)

    def column(start, width):
        data = fields[start * n : (start + width) * n]
        return [data[i : i + width].decode("latin1").strip() for i in range(0, len(data), width)]

    labels = column(0, 16)
    scale = [(96, "uV"), (104, "-3277"), (112, "3277"), (120, "-32768"), (128, "32767")]
    if (
        labels[:19] != [f"EEG {c}-LE" for c in EDF_ORDER]
        or labels[-1] != "EDF Annotations"
        or set(column(216, 8)) != {"256"}
        or seconds < 150
        or any(set(column(i, 8)[:19]) != {v} for i, v in scale)
        or path.stat().st_size != offset + 512 * n * seconds
    ):
        raise ValueError("Unexpected Mumtaz montage, units, scaling or duration")
    raw = np.memmap(path, mode="r", dtype="<i2", offset=offset, shape=(seconds, n, 256))
    return raw[:, :19], n - 1, header[168:176].decode("ascii").strip()


def mumtaz(rows, cohort):
    records = [read_edf(p) for p, _ in rows]
    # Exclude every member of a duplicate set before splitting by acquisition format.
    duplicates = set()
    for i, (x, _, _) in enumerate(records):
        for j in range(i):
            y = records[j][0]
            if x.shape == y.shape and np.array_equal(x[0], y[0]) and np.array_equal(x, y):
                duplicates.update((i, j))
    keep = [
        i
        for i, (_, n, _) in enumerate(records)
        if i not in duplicates and n == (22 if cohort == "m22" else 20)
    ]
    if cohort == "m20star":
        month = {i: datetime.strptime(records[i][2], "%d.%m.%y").strftime("%Y-%m") for i in keep}
        shared = set.intersection(*({month[i] for i in keep if rows[i][1] == y} for y in (0, 1)))
        keep = [i for i in keep if month[i] in shared]
    for i in keep:
        raw = records[i][0][:, MUMTAZ].transpose(1, 0, 2).reshape(12, -1).astype(float)
        yield (raw + 32768) * (6554 / 65535) - 3277, 256, rows[i][1]


def prepare(cohort, manifest, source=False, later=False):
    if source and later or cohort == "m20star" and not source:
        raise ValueError("Use m20star for source fitting only and later epochs for evaluation only")
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != (["path", "y"] if source else ["path"]):
            raise ValueError("CSV header must be path,y for sources or path for targets")
        rows = []
        for r in reader:
            if None in r or not r["path"] or (source and r["y"] not in ("0", "1")):
                raise ValueError(f"Invalid CSV row {reader.line_num}")
            rows.append(((manifest.parent / r["path"]).resolve(), int(r["y"]) if source else None))
    if len({p for p, _ in rows}) != len(rows):
        raise ValueError("Each file path must occur only once")
    edf = cohort in ("m20", "m20star", "m22")
    recordings = mumtaz(rows, cohort) if edf else ((*read_mat(p, cohort), y) for p, y in rows)
    starts = ((155, 225) if edf else (165, 240)) if later else (15, 90)
    pairs, labels, index = [], [], []
    for i, (eeg, fs, y) in enumerate(recordings):
        if later and edf and eeg.shape[1] < 285 * fs:
            continue
        if eeg.shape[1] < (starts[-1] + 60) * fs:
            raise ValueError(f"Incomplete recording at cohort row {i}")
        pairs.append(epochs(eeg, fs, starts))
        labels.append(y)
        index.append(i)
    if not pairs:
        raise ValueError("No eligible recording")
    data = {"epochs": np.stack(pairs)}
    if source:
        data["y"] = np.asarray(labels, dtype=int)
    if later:
        data["index"] = np.asarray(index, dtype=int)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["modma", "m20", "m22", "m20star", "gulhane"])
    parser.add_argument("manifest", type=Path, help="Local CSV with path or path,y columns")
    parser.add_argument("output", type=Path, help="New NPZ file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", action="store_true", help="Read training labels")
    mode.add_argument("--later", action="store_true", help="Prepare C and D for evaluation")
    args = parser.parse_args()
    data = prepare(args.cohort, args.manifest, args.source, args.later)
    with args.output.open("xb") as file:
        np.savez_compressed(file, **data)
    print(args.cohort, data["epochs"].shape)


if __name__ == "__main__":
    main()
