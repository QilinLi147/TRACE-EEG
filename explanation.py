"""Forecast sign recurrence and agreement with the class for each EEG contribution."""

import numpy as np
from scipy.special import gammaincinv, logsumexp, ndtr, ndtri, softmax, stdtr

FAMILIES = (slice(0, 21), slice(21, 27), slice(27, 39), slice(39, 69))
STATES = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
QUANTILES = (np.arange(12) + 0.5) / 12


def _quadrature(n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return (nodes + 1) / 2, weights / 2


def _moments(x, u):
    families = []
    for part in FAMILIES:
        idx = np.arange(69)[part]
        idx = idx[(u[:, idx] ** 2).mean(0) > 0.5]
        if len(idx) < 2:
            continue
        z = u[:, idx]
        corr = z.T @ z / len(z)
        dim = np.trace(corr) ** 2 / (corr * corr).sum()
        energy = (z * z).mean(1)
        families.append((idx, dim, energy))
    groups = []
    for idx, dim, energy in families:
        g = {"idx": idx, "dim": dim, "links": []}
        excess = (energy.var(ddof=1) - 2 / dim) / (1 + 2 / dim)
        if excess > 1e-8:
            g["shape"] = 2 + 1 / excess
            for ids, other_dim, e in families:
                if ids is idx:
                    continue
                cap = np.quantile(e, 0.95)
                mean = np.minimum(e, cap).mean()
                if mean < 1e-12:
                    continue
                # Remove the energy covariance expected from correlated Gaussian noise.
                corr = 2 * ((u[:, idx].T @ u[:, ids] / len(u)) ** 2).mean()
                gain = (np.cov(energy, e)[0, 1] - corr) / (1 + corr)
                if gain > 0:
                    beta = gain / (e.var(ddof=1) + 2 / other_dim)
                    g["links"].append((ids, cap, mean, beta))
        if len(u) >= 20 and len(idx) >= 3 and dim >= 2:
            g["weight"] = dim / len(idx)
            g["mean"] = x[:, idx].mean(0)
            g["tau"] = np.maximum(0, x[:, idx].var(0, ddof=1) - 1)
            nodes, w = _quadrature(32)
            p = nodes / 2
            logp = _evidence(x, u, g, p, exclude=False)[0]
            mass = np.log(w) + 8 * np.log1p(-p) + logsumexp(logp[:, 0], axis=-1).sum(0)
            g["pi"] = softmax(mass) @ p
        groups.append(g)
    return groups


def fit_noise(own):
    """Fit the noise model from source contributions of shape (subjects, 2, 69)."""
    own = np.asarray(own, dtype=float)
    x, u = own.mean(1), (own[:, 0] - own[:, 1]) / 2
    rms = np.sqrt((u * u).mean(0))
    norm = np.where(rms > 1e-12, rms, 1)
    groups = _moments(x / norm, u / norm)
    ssx = ((x - x.mean(0)) ** 2).sum(0)
    return len(x), ssx, (u * u).sum(0), norm, groups


def _cross_mean(u, group):
    total, mass = np.ones(len(u)), 1.0
    for ids, cap, mean, beta in group["links"]:
        total += beta * np.minimum((u[:, ids] ** 2).mean(1), cap) / mean
        mass += beta
    return total / mass


def _states(p):
    # Independent transient states in the two epochs, each with fourfold variance.
    p = np.atleast_1d(p)[:, None]
    a, b = [(1 + 3 * v) / (1 + 3 * p) for v in STATES.T]
    h = (a + b) / 2
    count = STATES.sum(1)
    logp = count * np.log(p) + (2 - count) * np.log1p(-p)
    return h, (a - b) / (a + b), a * b / h, logp


def _evidence(x, u, g, p, exclude=True):
    idx, weight = g["idx"], g["weight"]
    h, delta, k, logp = _states(p)
    # Exclude a term when estimating its own noise from the other family members.
    mask = ~np.eye(len(idx), dtype=bool) if exclude else np.ones((1, len(idx)), bool)
    dof = mask.sum(1)[0] * weight
    energy = ((u[:, idx] ** 2) @ mask.astype(float).T * weight)[:, :, None, None]
    if "shape" in g:
        a = g["shape"]
        prior = ((a - 1) * _cross_mean(u, g))[:, None, None, None]
        shape = a + 0.5 * dof
        excess = 0.5 * energy / h
        rate = prior + excess
        scale = rate / (shape - 1)
        logu = -0.5 * dof * np.log(h) - shape * np.log1p(excess / prior)
    else:
        shape = rate = None
        logu = -0.5 * (dof * np.log(h) + energy / h)
        scale = np.ones_like(logu)
    var = g["tau"] + (scale * k)[..., None]
    residual = (x[:, idx] - g["mean"])[:, None, None, None, :] - delta[..., None] * u[
        :, None, None, None, idx
    ]
    loss = np.log(var) + residual**2 / var
    logx = -0.5 * weight * np.where(mask[None, :, None, None, :], loss, 0).sum(-1)
    return logp + logu + logx, shape, rate


def _spread(u, groups):
    result = np.ones((*u.shape, len(QUANTILES)))
    for g in groups:
        if "shape" not in g:
            continue
        idx, a = g["idx"], g["shape"]
        square = u[:, idx] ** 2
        rest = (square.sum(1, keepdims=True) - square) / (len(idx) - 1)
        eff = g["dim"] * (len(idx) - 1) / len(idx)
        rate = (a - 1) * _cross_mean(u, g)[:, None] + 0.5 * eff * rest
        result[:, idx] = rate[..., None] / gammaincinv(a + 0.5 * eff, QUANTILES)
    return result


def _transient(x, u, g, total, common, r, df, logp, shape, rate):
    p = g["pi"]
    prior = logp[:, :, 0]
    prior = prior - logsumexp(prior, axis=-1, keepdims=True)
    lam = (
        np.ones((*prior.shape, 1))
        if shape is None
        else rate[:, :, 0, :, None] / gammaincinv(shape, QUANTILES)
    )
    h, delta, k, _ = (v[0] for v in _states(p))
    future = ((h[0], (1 - p) ** 2), (h[1], 2 * p * (1 - p)), (h[3], p * p))
    probs, masses = [], []
    for s in range(4):
        z = x - delta[s] * u
        noise = (1 - r) * lam[:, :, s, :, None]
        var, diff = r + k[s] * noise, h[s] * noise
        coef = r / var
        ss = total + (z * z)[..., None, None] / var + (u * u)[..., None, None] / diff
        lw = common - 0.5 * (np.log(var) + np.log(diff) + df * np.log(ss))
        root = (np.sign(x) * z)[..., None, None] * coef * np.sqrt(df / (noise * ss))
        pr = sum(
            prob * stdtr(df, root / np.sqrt(scale + k[s] * coef)) for scale, prob in future
        )
        mass = logsumexp(lw, axis=(-1, -2))
        probs.append((pr * np.exp(lw - mass[..., None, None])).sum(axis=(-1, -2)))
        masses.append(prior[:, :, s] + mass)
    weights = softmax(np.stack(masses, axis=-1), axis=-1)
    return (weights * np.stack(probs, axis=-1)).sum(-1).clip(0, 1)


def _recurrence(stats, x, u):
    n, ssx, ssu, norm, groups = stats
    df = 2 * n + 1
    r, w = _quadrature(64)
    floor = np.maximum(1e-12 * (ssx + ssu + x * x + u * u), 1e-60)
    total = ssx[:, None] + ssu[:, None] / (1 - r)
    total = total[None, :, None, :] + floor[..., None, None] * (1 + 1 / (1 - r))
    noise = (1 - r) * _spread(u / norm, groups)[..., None]
    var = r + noise
    coef = r / var
    ss = total + x[..., None, None] ** 2 / var + u[..., None, None] ** 2 / noise
    lw = np.log(w) - 0.5 * (n * np.log1p(-r) + np.log(noise * var) + df * np.log(ss))
    scale = np.sqrt(noise * (1 + coef) * ss / df)
    prob = stdtr(df, np.abs(x)[..., None, None] * coef / scale)
    cross = np.sum(prob * softmax(lw, axis=(-1, -2)), axis=(-1, -2))
    transient = cross.copy()
    common = np.log(w) - 0.5 * n * np.log1p(-r)
    for g in groups:
        if "pi" in g:
            idx = g["idx"]
            posterior = _evidence(x / norm, u / norm, g, g["pi"])
            transient[:, idx] = _transient(
                x[:, idx], u[:, idx], g, total[:, idx], common, r, df, *posterior
            )
    return cross, transient


def _joint(r, t, rho):
    # Integrate the Plackett derivative on the arc from zero to arcsin(rho).
    z = ndtri(np.clip(r, 1e-15, 1 - 1e-15))
    length = np.arcsin(rho)
    add = np.zeros_like(r)
    for node, weight in zip(*np.polynomial.legendre.leggauss(48)):
        h = np.sin(length * (node + 1) / 2)
        add += weight * np.exp(-0.25 * ((z + t) ** 2 / (1 + h) + (z - t) ** 2 / (1 - h)))
    q = ndtr(t)
    return np.clip(
        r * q + length * add / (4 * np.pi), np.maximum(0, r + q - 1), np.minimum(r, q)
    )


def _choose(x, h):
    # Keep both signs when available, then fill the remaining slots by joint probability.
    selected = np.zeros_like(x, bool)
    for sign in (1, -1):
        allowed = sign * x > 1e-12
        col = np.argmax(np.where(allowed, h, -np.inf), axis=1)
        selected[np.arange(len(x)), col] |= allowed.any(1)
    rest = (np.abs(x) > 1e-12) & ~selected
    order = np.argsort(-np.where(rest, h, -np.inf), axis=1, kind="stable")
    return selected | (rest & (np.argsort(order, axis=1) < (3 - selected.sum(1))[:, None]))


def forecast(stats, terms, scores, scale, balance, flagged_weight):
    """Return recurrence, joint probabilities and the three-term selection mask."""
    terms = np.asarray(terms, dtype=float)
    x, u = terms.mean(1), (terms[:, 0] - terms[:, 1]) / 2
    cross, transient = np.empty_like(x), np.empty_like(x)
    for start in range(0, len(x), 16):
        batch = slice(start, start + 16)
        cross[batch], transient[batch] = _recurrence(stats, x[batch], u[batch])
    mixed = balance * transient + (1 - balance) * cross
    r = (mixed + flagged_weight[:, None] * (transient - mixed)).clip(0, 1)
    sd = np.minimum(scale, 1.0)
    rho = np.abs(u) / np.sqrt((u * u).sum(1) + sd * sd)[:, None]
    t = np.where(x > 0, 1, -1) * (scores / sd)[:, None]
    h = _joint(r, t, rho)
    return r, h, _choose(x, h)
