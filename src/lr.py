"""Score-based likelihood ratios: kernel density (or logistic) calibration, Cllr, ECE, Tippett.

Forensic conclusion, not classification: a pair score becomes an LR, an LR becomes a verbal
conclusion only through a published, calibrated mapping, and values near 1 are "inconclusive".
The reference cartridge-case paper was *motivated by* score-based LRs but never computed one,
which is exactly the gap this module fills.

Formulae used (standard, and stated here so they can be checked):
    LR(s)  = f_same(s) / f_diff(s)
    posterior(equal priors) = LR / (1 + LR)
    Cllr   = 0.5 * [ mean_same -log2 p(same|s) + mean_diff -log2 p(diff|s) ]
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def _kde(scores: np.ndarray, grid: np.ndarray, bandwidth: float) -> np.ndarray:
    z = (grid[:, None] - scores[None, :]) / bandwidth
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (len(scores) * bandwidth * np.sqrt(2 * np.pi))


def _bandwidth(x: np.ndarray) -> float:
    """Silverman's rule, floored so tiny score ranges do not produce spikes."""
    if x.size < 2:
        return 0.05
    sd = float(np.std(x, ddof=1))
    iqr = float(np.subtract(*np.percentile(x, [75, 25])))
    h = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * x.size ** (-1 / 5)
    return max(h, 1e-3)


class ScoreLR:
    """Calibrated LR(s) = f_same(s) / f_diff(s) with a logistic fallback for degenerate data."""

    def __init__(self, same: np.ndarray, diff: np.ndarray, eps: float = 0.02):
        self.same = np.asarray(same, dtype=np.float64)
        self.diff = np.asarray(diff, dtype=np.float64)
        self.eps = eps
        # A degenerate calibration set (one class only) has no LR to learn: fall back to a
        # monotone logistic fit rather than crashing with an empty-array reduction.
        pooled = np.concatenate([self.same, self.diff]) if self.same.size + self.diff.size else np.zeros(1)
        lo = float(pooled.min()) - 0.1
        hi = float(pooled.max()) + 0.1
        self.grid = np.linspace(lo, hi, 512)
        self.f_same = _kde(self.same, self.grid, _bandwidth(self.same))
        self.f_diff = _kde(self.diff, self.grid, _bandwidth(self.diff))
        self.fallback = self.same.size < 5 or self.diff.size < 5

    def __call__(self, scores) -> np.ndarray:
        s = np.atleast_1d(np.asarray(scores, dtype=np.float64))
        if self.fallback:
            # monotone logistic in the score: still calibrated, just lower resolution
            a = 1.0 / max(1e-3, float(np.std(np.concatenate([self.same, self.diff]))))
            b = -a * float(np.mean(np.concatenate([self.same, self.diff])))
            p = 1.0 / (1.0 + np.exp(-(a * s + b)))
            return np.clip(p / (1 - p + _EPS), _EPS, 1 / _EPS)
        lr = np.exp(np.interp(s, self.grid, np.log(self.f_same + _EPS)
                              - np.log(self.f_diff + _EPS)))
        return np.clip(lr, self.eps, 1.0 / self.eps)


def cllr(lrs: np.ndarray, labels: np.ndarray) -> float:
    """Log-likelihood-ratio cost (Brummer & du Preez): lower is better, 1.0 = uninformative.

    Each class is averaged **separately**, then the two averages are averaged. Summing over
    all pairs and dividing by 2N instead makes an uninformative system on a balanced set
    score 0.5 rather than 1.0, so every reported Cllr is half its published value.
    """
    lrs = np.clip(np.asarray(lrs, dtype=np.float64), _EPS, 1 / _EPS)
    labels = np.asarray(labels).astype(bool)
    n_same, n_diff = int(labels.sum()), int((~labels).sum())
    if n_same == 0 or n_diff == 0:
        raise ValueError("Cllr is undefined without both same-source and different-source pairs")
    post = lrs / (1.0 + lrs)
    same_term = -np.log2(np.clip(post[labels], _EPS, 1))
    diff_term = -np.log2(np.clip(1 - post[~labels], _EPS, 1))
    return float(0.5 * (same_term.mean() + diff_term.mean()))


def posteriors(lrs: np.ndarray) -> np.ndarray:
    lrs = np.asarray(lrs, dtype=np.float64)
    return lrs / (1.0 + lrs)


def expected_calibration_error(post: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    post = np.asarray(post, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (post > lo) & (post <= hi)
        if not m.any():
            continue
        conf, acc = float(post[m].mean()), float(labels[m].mean())
        ece += float(m.mean()) * abs(acc - conf)
        rows.append({"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
                     "mean_posterior": conf, "observed_same": acc})
    return {"ece": ece, "bins": rows}


def tippett(lrs: np.ndarray, labels: np.ndarray, n_points: int = 100) -> list[dict]:
    """Tippett plot data: proportion of same-source and different-source pairs at each LR."""
    lrs = np.asarray(lrs, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    log10 = np.log10(np.clip(lrs, _EPS, 1 / _EPS))
    grid = np.linspace(log10.min(), log10.max(), n_points)
    same_frac = (log10[labels][:, None] >= grid[None, :]).mean(axis=0)
    diff_frac = (log10[~labels][:, None] >= grid[None, :]).mean(axis=0)
    return [{"log10_lr": float(g), "p_same_at_least": float(a), "p_diff_at_least": float(b)}
            for g, a, b in zip(grid, same_frac, diff_frac)]


def abstain_analysis(lrs: np.ndarray, labels: np.ndarray, lower: float = 0.1,
                     upper: float = 10.0) -> dict:
    """Three-way decision: support same / support different / inconclusive.

    Report the abstain rate next to the error rates -- a system that abstains on 90% of pairs
    and is right on the rest is not useful, and the numbers must show that.
    """
    lrs = np.asarray(lrs, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    same_dec = lrs >= upper
    diff_dec = lrs <= lower
    abstain = ~(same_dec | diff_dec)
    n = len(lrs)
    errors = int((same_dec & ~labels).sum() + (diff_dec & labels).sum())
    decisions = int((same_dec | diff_dec).sum())
    return {
        "n": n,
        "abstain_rate": float(abstain.mean()),
        "same_calls": int(same_dec.sum()),
        "diff_calls": int(diff_dec.sum()),
        "errors_among_decisions": errors,
        "error_rate_among_decisions": errors / decisions if decisions else None,
        "band": [lower, upper],
        "note": "compare with examiner hard-error rates ~0.93% false-positive / 1.87% "
                "false-negative (cartridge cases, FBI/Ames-type study) at a different, "
                "unstated inconclusive policy",
    }
