"""Testing the Recurrence of Attributions in Cross-cohort EEG (TRACE)."""

from itertools import product

import numpy as np
from scipy.special import expit, logit, logsumexp
from sklearn.svm import SVC

from explanation import fit_noise, forecast
from features import GROUPS, INDEX, WIDTHS, K

PENALTIES = (0.01, 0.1, 1.0, 10.0, 100.0)
GROUP_INDEX = np.concatenate([INDEX[key] for key in K])


def _markers(x):
    shape = x["shape"].reshape(-1, 2, 6, 112)
    low = logsumexp(shape[..., :24], axis=-1) - np.log(24)
    high = logsumexp(shape[..., 72:], axis=-1) - np.log(40)
    return np.column_stack(((x["beta"] + low - high).mean((1, 2)), (low - high).mean((1, 2))))


def _correct(source, y, target):
    cloud = _markers(source)
    centre = np.maximum(*[np.median(cloud[y == label], axis=0) for label in (0, 1)])
    level = _markers(target)
    cutoff = np.minimum(level[:, 1], cloud[:, 1].max())
    upper = np.where(cloud[:, 1] >= cutoff[:, None], cloud[:, 0], -np.inf).max(1)
    offset = np.maximum(0, np.minimum((level - centre).min(1), level[:, 0] - upper))
    return {**target, "beta": target["beta"] - offset[:, None, None]}


def _mirror():
    i, j = np.triu_indices(12, 1)
    edges = np.zeros((12, 12), int)
    edges[i, j] = edges[j, i] = np.arange(len(i))
    return {
        key: (edges[i ^ 1, j ^ 1] + 66 * np.arange(WIDTHS[key] // 66)[:, None]).ravel()
        for key in ("clean_slow", "smooth_slow", "excessNative")
    }


MIRROR = _mirror()


def _block(key, values, train, paired):
    if paired and key in MIRROR:
        values = 0.75 * values + 0.25 * values[..., MIRROR[key]]
    delta = values - values[train].mean((0, 1))
    sd = np.sqrt(np.mean(delta[train].mean(1) ** 2, axis=0))
    z = np.clip(delta / np.maximum(sd, 0.02 * np.median(sd) + 1e-9), -4, 4)
    z -= z[train].mean((0, 1))
    weight = np.ones_like(sd)
    if paired:
        local = z[train]
        variance = np.mean(local.mean(1) ** 2, axis=0)
        noise = np.mean((local[:, 1] - local[:, 0]) ** 2, axis=0) / 4
        ratio = (noise + 0.25 * noise.mean()) / (variance + 0.25 * variance.mean() + 1e-9)
        weight = np.sqrt(0.2 + 0.8 * np.clip(1 - ratio, 0, 1))
    weight[sd < 1e-10] = 0
    return z * (weight / np.sqrt(len(sd)))


def _rbf(points, anchors, width):
    distances = (points**2).sum(1)[:, None] + (anchors**2).sum(1) - 2 * points @ anchors.T
    return -np.maximum(distances, 0) / width


def _design(x, train, branch):
    keys = K[:4] if branch == 2 else K
    blocks = [_block(key, x[key], train, branch == 1) for key in keys]
    features = np.concatenate(blocks, axis=2) / np.sqrt(len(keys))
    if branch == 2:
        return features, None, None
    # Accumulate the Gram matrix by block to keep SVM fitting reproducible.
    gram = np.zeros((len(train), len(train)))
    for block in blocks:
        mean = block[train].mean(1)
        gram += mean @ mean.T
    gram /= len(keys)
    radius = gram.diagonal()
    width = max(radius.mean(), 1e-8)
    kernel = np.exp(-np.maximum(radius[:, None] + radius - 2 * gram, 0) / width)
    return features, width, kernel


def _dual(kernel, y, penalty):
    svm = SVC(C=penalty, kernel="precomputed", tol=1e-6).fit(kernel, y)
    alpha = np.zeros(len(y))
    alpha[svm.support_] = svm.dual_coef_[0]
    return alpha


def _ridge(anchors, y, penalties):
    gram = anchors @ anchors.T
    rhs = 2 * (y - y.mean())
    return np.column_stack([np.linalg.solve(gram + np.eye(len(y)) / c, rhs) for c in penalties])


def _calibrate(source, y, branch):
    rng = np.random.default_rng(41823)
    folds = np.empty(len(y), int)
    for label in (0, 1):
        indices = rng.permutation(np.flatnonzero(y == label))
        folds[indices] = np.arange(len(indices)) % min(3, np.bincount(y).min())
    oof = np.empty((len(y), len(PENALTIES)))
    for fold in np.unique(folds):
        train = np.flatnonzero(folds != fold)
        hold = folds == fold
        features, width, kernel = _design(source, train, branch)
        anchors = features[train].mean(1)
        query = features[hold].mean(1)
        if branch == 2:
            oof[hold] = query @ anchors.T @ _ridge(anchors, y[train], PENALTIES)
        else:
            similarity = np.exp(_rbf(query, anchors, width))
            for i, c in enumerate(PENALTIES):
                alpha = _dual(kernel, y[train], c)
                oof[hold, i] = similarity @ alpha - (kernel @ alpha).mean()
    if branch == 2:
        oof = logit(expit(oof).clip(1e-14, 1 - 1e-14))
    else:
        oof[abs(oof) < 1e-11] = 0
        oof = logit(expit(oof))
    midpoint = 0.5 * (oof[y == 0].mean(0) + oof[y == 1].mean(0))
    best = ((oof >= midpoint) == y[:, None]).sum(0).argmax()
    diff = oof[:, best] - midpoint[best]
    scale = np.sqrt(0.5 * sum(np.mean(diff[y == label] ** 2) for label in (0, 1)))
    return PENALTIES[best], max(scale, 1e-8)


def _group(values):
    flat = values.reshape(-1, values.shape[-1])
    index = GROUP_INDEX[: flat.shape[1]]
    totals = [np.bincount(index, weights=row, minlength=len(GROUPS)) for row in flat]
    return np.reshape(totals, (*values.shape[:-1], len(GROUPS)))


def _pair(x, y, pair, penalties, scales):
    train = np.delete(np.arange(len(y)), pair)
    margins = np.empty((2, 3))
    uncentred = np.empty((2, 2))
    bias = np.empty(3)
    terms, scores = [], []
    for branch in (0, 1):
        features, width, kernel = _design(x, train, branch)
        anchors = features[train].mean(1)
        alpha = _dual(kernel, y[train], penalties[branch])
        centre = (kernel @ alpha).mean()
        z = features.mean(1)
        u = _rbf(z, anchors, width)
        raw = np.exp(u) @ alpha - centre
        margins[:, branch] = raw[pair]
        scale = scales[branch]
        uncentred[branch] = (raw[pair] + centre) / scale
        mid = raw[pair].mean()
        scores.append((raw - mid) / scale)

        # Split the kernel difference from zero by its exponential secant slope.
        u0 = -(anchors**2).sum(1) / width
        delta = u - u0
        change = np.exp(np.maximum(u, u0)) * (-np.expm1(-abs(delta))) * np.sign(delta)
        ratio = np.divide(change, delta, out=np.exp(u), where=abs(delta) > 1e-13) * alpha
        slope = (2 * (ratio @ anchors) - z * ratio.sum(1)[:, None]) / width
        terms.append(_group(features * slope[:, None, :]) / scale)
        bias[branch] = (np.exp(u0) @ alpha - centre - mid) / scale

    features, _, _ = _design(x, train, 2)
    anchors = features[train].mean(1)
    coef = (anchors.T @ _ridge(anchors, y[train], [penalties[2]]))[:, 0]
    margins[:, 2] = features[pair].mean(1) @ coef
    bias[2] = -margins[:, 2].mean() / scales[2]
    linear = features * coef / scales[2]
    terms.append(_group(linear))
    scores.append(linear.mean(1).sum(1) + bias[2])
    return margins, uncentred, np.column_stack(scores), bias, np.stack(terms, axis=-1)


def _weights(odds, gate):
    local = 0.5 * (1 - gate)
    weights = np.column_stack((local, local, gate)) * odds
    return weights / weights.sum(1, keepdims=True)


def _combine(x, y, penalties, scales):
    controls, cases = [np.flatnonzero(y == label) for label in (0, 1)]
    counts = np.array([len(controls), len(cases)])
    n0, n1 = counts
    balance = 4 * y.mean() * (1 - y.mean())
    parts = []
    for branch in (0, 1):
        features, width, _ = _design(x, np.arange(len(y)), branch)
        parts.append(_group(features.mean(1) ** 2) / width)
    parts = np.mean(parts, axis=0)
    radius = parts.sum(1)
    gate = -balance * np.expm1(-np.maximum(radius - 1, 0))

    margins, uncentred, scores, biases = [], [], [], []
    terms = np.zeros((len(radius), 2, len(GROUPS), 3))
    for pair in product(controls, cases):
        raw, levels, score, bias, credit = _pair(x, y, list(pair), penalties, scales)
        margins.append(raw)
        uncentred.append(levels)
        scores.append(score)
        biases.append(bias)
        terms += credit
    terms /= len(margins)
    margins = np.stack(margins)
    scores = np.stack(scores)
    biases = np.stack(biases)

    # Shrink a kernel midpoint only if its majority class lies on the wrong side.
    means = np.mean(uncentred, axis=0)
    majority = counts.argmax()
    flagged = (2 * majority - 1) * means[:, majority] < 0
    shift = means.mean(1) * flagged * (1 - counts.min() / counts.max())
    scores[:, :, :2] += shift
    biases[:, :2] += shift

    differences = margins[:, 1] - margins[:, 0]
    wins = (differences > 0).sum(0) + 0.5 * (differences == 0).sum(0)
    odds = (wins + 0.5) / (len(margins) - wins + 0.5)
    weights = _weights(odds, gate)
    paired = (scores * weights).sum(-1)
    total = paired.mean(0)

    base = biases.mean(0)
    intercept = _weights(odds, np.zeros(1))[0] @ base
    offset = (weights @ base - intercept)[:, None] * parts / np.maximum(radius[:, None], 1e-12)
    terms = (terms * weights[:, None, None, :]).sum(-1) + offset[:, None, :]

    grid = paired.reshape(n0, n1, -1)
    variance = grid.mean(1).var(0, ddof=1) / n0 + grid.mean(0).var(0, ddof=1) / n1
    votes = differences / (2 * scales)
    spread = np.mean((votes @ weights.T) ** 2, axis=0)
    sd = np.sqrt(np.maximum(variance + (1 / balance - 1) * spread, 1e-16))
    return total, intercept, terms, sd, balance, weights[:, :2] @ (shift != 0)


def fit_predict(source, y, target):
    """Fit the three branches on source features and explain each target participant."""
    y = np.asarray(y)
    if y.shape != (len(source["beta"]),) or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected one binary label per source participant")
    y = y.astype(int)
    if np.bincount(y, minlength=2).min() < 2:
        raise ValueError("Training requires at least two cases and two controls")
    source = {k: np.asarray(source[k], dtype=float) for k in K}
    target = {k: np.asarray(target[k], dtype=float) for k in K}
    penalties, scales = zip(*(_calibrate(source, y, branch) for branch in range(3)))
    target = _correct(source, y, target)
    # Only source indices enter fitting. Both cohorts need the same signed decomposition.
    x = {k: np.concatenate((source[k], target[k])) for k in K}
    score, intercept, terms, sd, balance, flagged = _combine(x, y, penalties, np.array(scales))
    n = len(y)
    stats = fit_noise(terms[:n])
    recurrence, joint, selected = forecast(
        stats, terms[n:], score[n:], sd[n:], balance, flagged[n:]
    )
    return {
        "score": score[n:],
        "decision": (score[n:] >= 0).astype(int),
        "intercept": intercept,
        "groups": np.asarray(GROUPS),
        "contributions": terms[n:].mean(1),
        "recurrence": recurrence,
        "joint": joint,
        "selected": selected,
    }
