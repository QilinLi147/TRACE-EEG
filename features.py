"""TRACE features for pairs of 60 s EEG epochs sampled at 128 Hz."""

import numpy as np
from scipy import signal

CHANNELS = ("Fp1", "Fp2", "F3", "F4", "F7", "F8", "C3", "C4", "P3", "P4", "O1", "O2")
SLOW = ((1, 4), (4, 8), (8, 10.5), (10.5, 13), (13, 20), (20, 30), (8, 13))
LAG = ((8, 13), (30, 40))
SHAPE = ((2, 4), (4, 8), (8, 13), (13, 20), (20, 30))
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 40))
K = (
    "clean_slow",
    "clean_lag",
    "beta",
    "shape",
    "smooth_slow",
    "smooth_lag",
    "excessNative",
    "excessBip",
)


def _groups():
    names, index = [], {}

    def links(key, channels, bands, prefix):
        # F denotes the frontal half of the montage, X the remaining channels.
        i, j = np.triu_indices(channels, 1)
        region = (i >= channels // 2).astype(int) + (j >= channels // 2)
        offsets = len(names) + 3 * np.arange(len(bands))
        index[key] = (offsets[:, None] + region).ravel()
        names.extend(
            f"{prefix}_{lo}-{hi}_{edge}" for lo, hi in bands for edge in ("FF", "FX", "XX")
        )

    links("clean_slow", 12, SLOW, "fluct")
    links("clean_lag", 6, LAG, "lag")
    index["smooth_slow"] = index["clean_slow"]
    index["smooth_lag"] = index["clean_lag"]
    region = np.arange(6) // 3
    index["beta"] = len(names) + region
    names.extend(("power_20-30_F", "power_20-30_X"))
    band = np.searchsorted([hi for _, hi in SHAPE], np.arange(2, 30, 0.25), side="right")
    index["shape"] = (len(names) + 2 * band + region[:, None]).ravel()
    names.extend(f"shape_{lo}-{hi}_{site}" for lo, hi in SHAPE for site in ("F", "X"))
    links("excessNative", 12, BANDS, "coupling")
    links("excessBip", 6, BANDS, "coupling_bip")
    return names, index


GROUPS, INDEX = _groups()
WIDTHS = {key: len(INDEX[key]) for key in K}


def _clip(x):
    centre = np.median(x, axis=-1, keepdims=True)
    scale = 1.4826 * np.median(abs(x - centre), axis=-1, keepdims=True)
    limit = 8 * np.maximum(scale, 0.01 * np.median(scale) + 1e-9)
    return centre + np.clip(x - centre, -limit, limit)


def _edges(matrix):
    i, j = np.triu_indices(matrix.shape[-1], 1)
    return matrix[..., i, j]


def _summary(edges, seconds):
    if seconds == 6:
        return abs(edges.real - np.median(edges.real, axis=0)).mean(0)
    return abs(edges.imag).mean(0)


def _connectivity(x, seconds, bands):
    n = seconds * 128
    frames = x.reshape(len(x), -1, n).transpose(1, 0, 2)
    time = np.linspace(-1, 1, n)
    frames = frames - frames.mean(-1, keepdims=True)
    frames -= ((frames @ time) / (time @ time))[..., None] * time
    spectrum = np.fft.rfft(frames * np.hanning(n + 1)[:-1])
    result = []
    for lo, hi in bands:
        z = spectrum[..., int(np.ceil(lo * seconds)) : int(np.ceil(hi * seconds))]
        z = z / np.maximum(np.sqrt(np.sum(abs(z) ** 2, axis=-1, keepdims=True)), 1e-12)
        result.append(_summary(_edges(z @ z.swapaxes(1, 2).conj()), seconds))
    return result


def _analytic(x, bands):
    padded = np.pad(x, ((0, 0), (384, 384)), mode="reflect")
    freq = np.fft.fftfreq(padded.shape[-1], 1 / 128)
    spectrum = np.fft.fft(padded)
    waves = {}
    for lo, hi in dict.fromkeys((*bands, *BANDS)):
        width = min(0.75, lo / 2, (hi - lo) / 4)
        slope = np.clip(np.minimum(freq - lo, hi - freq) / width, -1, 1)
        gate = np.sin(np.pi / 4 * (1 + slope)) ** 2
        waves[lo, hi] = np.fft.ifft(spectrum * gate * 2)[:, 384:-384]
    return waves


def _sliding(z, seconds):
    # A 250 ms stride preserves cross-products inside each window.
    frames = z.reshape(len(z), -1, 32).transpose(1, 0, 2)
    gram = frames @ frames.conj().swapaxes(1, 2) / 32
    sums = np.cumsum(np.concatenate([np.zeros_like(gram[:1]), gram]), axis=0)
    width = seconds * 4
    gram = (sums[width:] - sums[:-width]) / width
    sd = np.sqrt(np.diagonal(gram.real, axis1=1, axis2=2).clip(min=1e-9))
    return _summary(_edges(gram / sd[:, None, :] / sd[:, :, None]), seconds)


def _coupling(z):
    def cov(v):
        return _edges(v @ v.conj().swapaxes(-1, -2)) / 512

    frames = z.reshape(len(z), 15, 512).transpose(1, 0, 2)
    mag = abs(frames)
    phase = frames / np.maximum(mag, 1e-12)
    amplitude = mag / np.maximum(np.sqrt(np.mean(mag**2, axis=2, keepdims=True)), 1e-12)
    base = cov(amplitude) * cov(phase)
    observed = abs(cov(amplitude * phase) - base).mean(0)
    shifted = [abs(cov(np.roll(amplitude, i, axis=2) * phase) - base) for i in (128, 256, 384)]
    return observed - np.mean(shifted, axis=0).mean(0)


def _spectral(x):
    pairs = (x[::2] - x[1::2]).reshape(6, 15, 512).transpose(1, 0, 2)
    taper = signal.windows.hann(512, sym=False)
    spectrum = np.fft.rfft(signal.detrend(pairs, axis=-1) * taper)
    power = abs(spectrum / np.sqrt(128 * np.sum(taper * taper) / 2)) ** 2
    beta = np.median(np.log(np.maximum(power[:, :, 80:120].sum(2), 1e-12)), axis=0)
    shape = np.median(np.log(np.maximum(power[:, :, 8:120], 1e-12)), axis=0)
    return beta, (shape - shape.mean(1, keepdims=True)).ravel()


def _epoch(x):
    x = x.astype(float)
    result = {}
    for raw, seconds, bands, kind, excess in (
        (x, 6, SLOW, "slow", "excessNative"),
        (x[::2] - x[1::2], 2, LAG, "lag", "excessBip"),
    ):
        clipped = _clip(raw)
        waves = _analytic(clipped, bands)
        result["clean_" + kind] = _connectivity(clipped, seconds, bands)
        result["smooth_" + kind] = [_sliding(waves[b], seconds) for b in bands]
        result[excess] = [_coupling(waves[b]) for b in BANDS]
    result = {
        k: np.asarray(v, dtype=np.float32).astype(float).ravel() for k, v in result.items()
    }
    result["beta"], result["shape"] = _spectral(_clip(x))
    return result


def extract(epochs):
    """Map (participants, 2, 12, 7680) in µV to eight feature blocks."""
    x = np.asarray(epochs, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:] != (2, 12, 7680) or len(x) == 0:
        raise ValueError("Expected EEG of shape (participants, 2, 12, 7680)")
    if not np.isfinite(x).all() or (np.ptp(x, axis=-1) == 0).any():
        raise ValueError("Every channel must be finite and non-constant in both epochs")
    rows = [_epoch(epoch) for pair in x for epoch in pair]
    return {k: np.stack([row[k] for row in rows]).reshape(len(x), 2, -1) for k in K}
