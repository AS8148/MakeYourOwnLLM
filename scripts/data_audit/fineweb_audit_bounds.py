"""Exact finite-population bounds for the FineWeb spot audit."""

from fractions import Fraction
from math import comb


def _tail_exceeds(population: int, marked: int, sampled: int, last: int, threshold: int) -> bool:
    """Compare the lower-tail subset count to an integer threshold."""
    unmarked = population - marked
    first = max(0, sampled - unmarked)
    term = comb(marked, first) * comb(unmarked, sampled - first)
    for k in range(first, last):
        if term > threshold:
            return True
        threshold -= term
        # Ratio of consecutive C(marked, k) * C(unmarked, sampled - k) terms.
        term = (term * (marked - k) * (sampled - k)) // ((k + 1) * (unmarked - sampled + k + 1))
    return term > threshold


def upper_errors(population: int, sampled: int, adverse: int, alpha: Fraction) -> int:
    """Return the largest feasible adverse count whose hypergeometric CDF exceeds alpha.

    The sample must be uniform without replacement, with
    0 <= adverse <= sampled <= population and 0 <= alpha < 1.
    A tail probability equal to alpha does not pass.
    """
    if type(population) is not int or type(sampled) is not int or type(adverse) is not int:
        raise TypeError("population, sampled and adverse must be integers")
    if not isinstance(alpha, Fraction):
        raise TypeError("alpha must be a Fraction")
    if not 0 <= adverse <= sampled <= population:
        raise ValueError("require 0 <= adverse <= sampled <= population")
    if not 0 <= alpha < 1:
        raise ValueError("require 0 <= alpha < 1")

    lo, hi = adverse, population - sampled + adverse
    if lo == hi or adverse == sampled or not alpha:
        # Census, no sampled nonadverse outcomes, or no positive tail can fail.
        return hi

    total = comb(population, sampled)
    cutoff = total * alpha.numerator // alpha.denominator
    # The CDF decreases as the population adverse count rises. At lo it is one.
    while lo < hi:
        marked = (lo + hi + 1) // 2
        first = max(0, sampled - (population - marked))
        last = min(marked, sampled)
        if adverse - first + 1 <= last - adverse:
            passes = _tail_exceeds(population, marked, sampled, adverse, cutoff)
        else:
            # If X counts adverse draws, use the shorter tail P(sampled - X < sampled - adverse).
            passes = not _tail_exceeds(
                population, population - marked, sampled, sampled - adverse - 1, total - cutoff - 1
            )
        if passes:
            lo = marked
        else:
            hi = marked - 1
    return lo
