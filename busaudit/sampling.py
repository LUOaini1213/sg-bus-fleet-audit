"""Attribute sampling for compliance testing: sample sizes, the chance of missing a deviation rate, upper limits.

Plain binomial and hypergeometric arithmetic with exact integer combinatorics; no statistics library is needed.
'Deviation' means a sampled record that fails the attribute being tested. The 'tolerable deviation rate' is the
rate the auditor is prepared to accept in the population; 'confidence' is one minus the risk of concluding the
rate is tolerable when it is not.
"""
from __future__ import annotations

from math import ceil, comb

EPS = 1e-12


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return float(sum(comb(n, i) * p ** i * (1.0 - p) ** (n - i) for i in range(k + 1)))


def hypergeom_cdf(k: int, population: int, deviants: int, n: int) -> float:
    """P(X <= k) when n records are drawn without replacement from a population containing `deviants` deviations."""
    if k < 0:
        return 0.0
    total = comb(population, n)
    return float(sum(comb(deviants, i) * comb(population - deviants, n - i) for i in range(min(k, n, deviants) + 1)) / total)


def prob_accept(n: int, true_rate: float, allowed: int = 0) -> float:
    """Chance that a sample of n shows no more than `allowed` deviations when the true rate is `true_rate`.

    Read at a rate above the tolerable rate, this is the chance the test misses the problem."""
    return binom_cdf(allowed, n, true_rate)


def sample_size(confidence: float, tolerable_rate: float, allowed: int = 0) -> int:
    """Smallest n such that, if the true rate were the tolerable rate, the sample would show more than `allowed`
    deviations with at least the stated confidence."""
    if not (0.0 < confidence < 1.0 and 0.0 < tolerable_rate < 1.0 and allowed >= 0):
        raise ValueError("confidence and tolerable_rate must be between 0 and 1, allowed must not be negative")
    n = allowed + 1
    while binom_cdf(allowed, n, tolerable_rate) > 1.0 - confidence + EPS:
        n += 1
    return n


def sample_size_finite(confidence: float, tolerable_rate: float, population: int, allowed: int = 0) -> int:
    """The same for a small population, drawing without replacement (hypergeometric)."""
    deviants = ceil(tolerable_rate * population - EPS)
    n = allowed + 1
    while n < population and hypergeom_cdf(allowed, population, deviants, n) > 1.0 - confidence + EPS:
        n += 1
    return n


def upper_limit(n: int, deviations: int, confidence: float) -> float:
    """One-sided exact (Clopper-Pearson) upper confidence limit for the population deviation rate."""
    if deviations >= n:
        return 1.0
    lo, hi = deviations / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if binom_cdf(deviations, n, mid) > 1.0 - confidence:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def evaluate(n: int, deviations: int, confidence: float, tolerable_rate: float) -> dict:
    """Sample result: observed rate, upper limit and whether 'the population rate is tolerable' is supported."""
    ucl = upper_limit(n, deviations, confidence)
    return {"n": n, "deviations": deviations, "sample_rate": deviations / n, "upper_limit": ucl,
            "supported": bool(ucl <= tolerable_rate + 1e-9)}
