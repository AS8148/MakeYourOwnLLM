from fractions import Fraction
from math import prod

import pytest

from scripts.data_audit.fineweb_audit_bounds import upper_errors


def test_zero_sample_census_and_all_adverse():
    alpha = Fraction(1, 20)
    assert upper_errors(10_000, 0, 0, alpha) == 10_000
    assert upper_errors(0, 0, 0, alpha) == 0
    assert upper_errors(10_000, 10_000, 473, alpha) == 473
    assert upper_errors(10_000, 8, 8, alpha) == 10_000


def test_exact_boundary_with_nonzero_errors():
    # For N=10, n=3, M=5, the lower-tail count at X<=1 is (10 + 50)/120.
    assert upper_errors(10, 3, 1, Fraction(1, 2)) == 4
    assert upper_errors(10, 3, 1, Fraction(59, 120)) == 5

    # For N=10, n=4, M=8, the complementary tail at X=4 is 70/210.
    assert upper_errors(10, 4, 3, Fraction(2, 3)) == 7
    assert upper_errors(10, 4, 3, Fraction(139, 210)) == 8


def test_bound_increases_with_observed_adverse_count():
    assert [upper_errors(10, 3, adverse, Fraction(1, 2)) for adverse in (0, 1, 2)] == [1, 4, 8]


def test_sparse_audit_uses_exact_finite_population_probability():
    population, sampled, expected = 10_000, 8, 4_998
    alpha = Fraction(1, 256)
    # A clean draw has probability given by the falling-factorial ratio for
    # drawing only nonadverse tokens. The two adjacent counts bracket alpha.
    total_ordered_draws = prod(range(population - sampled + 1, population + 1))
    good = population - expected
    assert prod(range(good - sampled, good)) * alpha.denominator <= total_ordered_draws
    assert total_ordered_draws < prod(range(good - sampled + 1, good + 1)) * alpha.denominator
    assert upper_errors(population, sampled, 0, alpha) == expected


def test_zero_alpha_only_rules_out_impossible_counts():
    assert upper_errors(10, 3, 1, Fraction(0)) == 8


@pytest.mark.parametrize("counts", [(-1, 0, 0), (10, 11, 0), (10, 3, -1), (10, 3, 4)])
def test_rejects_impossible_observation(counts):
    with pytest.raises(ValueError):
        upper_errors(*counts, Fraction(1, 20))


@pytest.mark.parametrize("alpha", [Fraction(-1, 20), Fraction(1)])
def test_rejects_alpha_outside_domain(alpha):
    with pytest.raises(ValueError):
        upper_errors(10, 3, 1, alpha)


def test_rejects_inexact_alpha():
    with pytest.raises(TypeError):
        upper_errors(10, 3, 1, 0.05)
