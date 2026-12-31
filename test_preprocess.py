"""Synthetic checks for the three acquisition formats. No downloads required."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import savemat

from preprocess import epochs, prepare


def write_edf(path, data, count, date):
    h = bytearray(b" " * 256)
    for start, width, value in [
        (168, 8, date),
        (184, 8, (count + 1) * 256),
        (236, 8, len(data)),
        (244, 8, 1),
        (252, 4, count),
    ]:
        h[start : start + width] = str(value).ljust(width).encode()
    channels = "Fp1 F3 C3 P3 O1 F7 T3 T5 Fz Fp2 F4 C4 P4 O2 F8 T4 T6 Cz Pz".split()
    names = [f"EEG {c}-LE" for c in channels] + ["aux"] * (count - 20) + ["EDF Annotations"]
    fields = bytearray(b" " * (256 * count))
    fields[: 16 * count] = "".join(s.ljust(16) for s in names).encode()
    for offset, v in [
        (96, "uV"),
        (104, "-3277"),
        (112, "3277"),
        (120, "-32768"),
        (128, "32767"),
        (216, "256"),
    ]:
        fields[offset * count : (offset + 8) * count] = v.ljust(8).encode() * count
    with path.open("wb") as f:
        f.write(h + fields)
        np.pad(data, ((0, 0), (0, count - 19), (0, 0))).astype("<i2").tofile(f)


def check(base):
    rng = np.random.default_rng(47)
    csv = base / "target.csv"
    src = base / "source.csv"
    for site, n, fs, indices in [
        ("modma", 129, 250, [21, 8, 23, 123, 32, 121, 35, 103, 51, 91, 69, 82]),
        ("gulhane", 23, 200, [0, 4, 8, 12, 1, 5, 9, 13, 10, 14, 11, 15]),
    ]:
        x = rng.normal(size=(n, 300 * fs)).astype("f4")
        x[-1] = 0
        savemat(base / "raw.mat", {"rest": x, "samplingRate": fs} if n == 129 else {"y": x})
        csv.write_text("path\nraw.mat\n")
        src.write_text("path,y\nraw.mat,1\n")
        a = prepare(site, csv)
        b = prepare(site, src, source=True)
        c = prepare(site, csv, later=True)
        assert list(a) == ["epochs"] and a["epochs"].shape == (1, 2, 12, 7680)
        np.testing.assert_array_equal(a["epochs"], b["epochs"])
        np.testing.assert_array_equal(b["y"], [1])
        np.testing.assert_array_equal(a["epochs"][0], epochs(x[indices], fs, (15, 90)))
        np.testing.assert_array_equal(c["epochs"][0], epochs(x[indices], fs, (165, 240)))
    raw = rng.integers(-300, 301, size=(285, 19, 256), dtype=np.int16)
    for i, (offset, seconds, count, date) in enumerate(
        [
            (0, 285, 21, "01.03.15"),
            (1, 284, 21, "02.03.15"),
            (2, 285, 21, "04.04.15"),
            (3, 285, 21, "01.03.15"),
            (3, 285, 23, "01.03.15"),
            (4, 285, 23, "01.03.15"),
        ]
    ):
        write_edf(base / f"{i}.edf", raw[:seconds] + offset, count, date)
    csv.write_text("path\n" + "".join(f"{i}.edf\n" for i in range(6)))
    src.write_text("path,y\n" + "".join(f"{i}.edf,{i % 2}\n" for i in range(6)))
    a = prepare("m20", csv)
    b = prepare("m20star", src, source=True)
    c = prepare("m20", csv, later=True)
    assert len(a["epochs"]) == 3 and len(prepare("m22", csv)["epochs"]) == 1
    np.testing.assert_array_equal(b["y"], [0, 1])
    np.testing.assert_array_equal(b["epochs"], a["epochs"][:2])
    np.testing.assert_array_equal(c["index"], [0, 2])
    x = raw.transpose(1, 0, 2).reshape(19, -1).astype(float)
    x = ((x + 32768) * (6554 / 65535) - 3277)[[0, 9, 1, 10, 5, 14, 2, 11, 3, 12, 4, 13]]
    np.testing.assert_array_equal(a["epochs"][0], epochs(x, 256, (15, 90)))
    np.testing.assert_array_equal(c["epochs"][0], epochs(x, 256, (155, 225)))
    try:
        prepare("m20", src)
    except ValueError:
        pass
    else:
        raise AssertionError("A labelled target manifest was accepted")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        check(Path(folder))
    print("Synthetic preprocessing checks passed.")
