"""Sampling arithmetic against values worked by hand or known from standard attribute-sampling tables."""
import math

import pytest

from busaudit import sampling as S


def test_binomial_cdf_hand_values():
    assert S.binom_cdf(0, 3, 0.5) == pytest.approx(0.125)
    assert S.binom_cdf(1, 3, 0.5) == pytest.approx(0.5)
    assert S.binom_cdf(2, 3, 0.5) == pytest.approx(0.875)
    assert S.binom_cdf(3, 3, 0.5) == 1.0
    assert S.binom_cdf(-1, 3, 0.5) == 0.0
    assert S.binom_cdf(1, 4, 0.1) == pytest.approx(0.9 ** 4 + 4 * 0.1 * 0.9 ** 3)


def test_hypergeometric_cdf_hand_values():
    # 10 records, 2 deviations, draw 3: P(none) = C(8,3)/C(10,3) = 56/120; P(at most one) = (56 + 2*28)/120
    assert S.hypergeom_cdf(0, 10, 2, 3) == pytest.approx(56 / 120)
    assert S.hypergeom_cdf(1, 10, 2, 3) == pytest.approx(112 / 120)
    assert S.hypergeom_cdf(2, 10, 2, 3) == pytest.approx(1.0)
    assert S.hypergeom_cdf(-1, 10, 2, 3) == 0.0


@pytest.mark.parametrize("conf,rate,allowed,n", [
    (0.95, 0.05, 0, 59), (0.95, 0.05, 1, 93), (0.90, 0.10, 0, 22), (0.90, 0.10, 1, 38),
    (0.95, 0.10, 0, 29), (0.90, 0.05, 0, 45), (0.95, 0.02, 0, 149), (0.95, 0.05, 2, 124)])
def test_sample_sizes_match_published_tables(conf, rate, allowed, n):
    assert S.sample_size(conf, rate, allowed) == n


def test_sample_size_is_the_smallest_that_meets_the_confidence():
    for conf, rate, allowed in [(0.95, 0.05, 0), (0.95, 0.05, 1), (0.90, 0.08, 2)]:
        n = S.sample_size(conf, rate, allowed)
        assert S.binom_cdf(allowed, n, rate) <= 1 - conf + 1e-12
        assert S.binom_cdf(allowed, n - 1, rate) > 1 - conf


def test_sample_size_zero_deviation_closed_form():
    for conf, rate in [(0.95, 0.05), (0.99, 0.01), (0.80, 0.20)]:
        assert S.sample_size(conf, rate) == math.ceil(math.log(1 - conf) / math.log(1 - rate))


def test_sample_size_rejects_nonsense():
    for args in [(1.0, 0.05), (0.95, 0.0), (0.95, 1.0), (0.0, 0.05), (0.95, 0.05, -1)]:
        with pytest.raises(ValueError):
            S.sample_size(*args)


def test_finite_population_needs_fewer_records():
    n = S.sample_size_finite(0.95, 0.05, 200)
    assert n == 51 and n < S.sample_size(0.95, 0.05)
    assert S.hypergeom_cdf(0, 200, 10, n) <= 0.05 < S.hypergeom_cdf(0, 200, 10, n - 1)
    assert S.sample_size_finite(0.95, 0.05, 100000) == 59          # a large population gives the binomial answer
    assert S.sample_size_finite(0.95, 0.05, 20) == 19              # one deviant in 20: only 19 of 20 gives 95%
    assert S.sample_size_finite(0.95, 0.05, 200, allowed=1) > n


def test_prob_accept_is_the_chance_of_missing():
    assert S.prob_accept(59, 0.05) == pytest.approx(0.95 ** 59)
    assert S.prob_accept(93, 0.05, 1) == pytest.approx(0.95 ** 93 + 93 * 0.05 * 0.95 ** 92)
    assert S.prob_accept(93, 0.05, 1) <= 0.05 < S.prob_accept(92, 0.05, 1)
    assert S.prob_accept(93, 0.01, 1) > 0.75 and S.prob_accept(93, 0.10, 1) < 0.001
    assert S.prob_accept(93, 0.0, 1) == 1.0


def test_upper_limit_closed_forms():
    assert S.upper_limit(59, 0, 0.95) == pytest.approx(1 - 0.05 ** (1 / 59), abs=1e-9)
    assert S.upper_limit(10, 10, 0.95) == 1.0
    # with all but one deviating, P(X <= n-1) = 1 - p^n = 1 - confidence  ->  p = confidence^(1/n)
    assert S.upper_limit(5, 4, 0.95) == pytest.approx(0.95 ** (1 / 5), abs=1e-9)
    u = S.upper_limit(93, 1, 0.95)
    assert S.binom_cdf(1, 93, u) == pytest.approx(0.05, abs=1e-9)


def test_upper_limit_moves_the_right_way():
    assert S.upper_limit(93, 0, 0.95) < S.upper_limit(93, 1, 0.95) < S.upper_limit(93, 2, 0.95)
    assert S.upper_limit(93, 1, 0.90) < S.upper_limit(93, 1, 0.95)
    assert S.upper_limit(200, 1, 0.95) < S.upper_limit(93, 1, 0.95)


def test_evaluate_conclusion():
    ok = S.evaluate(93, 1, 0.95, 0.05)
    assert ok["supported"] is True and ok["sample_rate"] == pytest.approx(1 / 93) and ok["upper_limit"] < 0.05
    bad = S.evaluate(93, 2, 0.95, 0.05)
    assert bad["supported"] is False and bad["upper_limit"] > 0.05 and bad["deviations"] == 2 and bad["n"] == 93


def test_finite_population_rounds_the_number_of_deviants_up():
    # 5% of 30 records is 1.5: the tolerable rate is exceeded from 2 deviants, not 1, so 2 is what the sample must detect
    n = S.sample_size_finite(0.95, 0.05, 30)
    assert S.hypergeom_cdf(0, 30, 2, n) <= 0.05 < S.hypergeom_cdf(0, 30, 2, n - 1)
    assert n == 23                                                   # C(28,23)/C(30,23) = 42/870 = 0.048
    assert n < 29                                                    # with a single deviant it would take 29 of 30
