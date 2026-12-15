"""Leaf TinyGSM dual-static return extractor shared by filters and check suites."""

from __future__ import annotations

import math
from fractions import Fraction

from scripts.data_audit.qwen_sft_selection import _number
from scripts.data_audit.reviewed_sft_tiny_returns import finite_concordant
from scripts.data_audit.tinygsm_static_other import (
    NumericReturn,
    extended_numeric_return,
)
from scripts.data_v1_filters import _tiny_entry

PY_OPEN = "```python\n"
PY_CLOSE = "\n```"


def extract_dual_static_return(response: str) -> Fraction | None:
    """Return exact static Fraction iff both bounded static evaluators concur."""
    if (
        not isinstance(response, str)
        or len(response) > 4096
        or not response.startswith(PY_OPEN)
        or not response.endswith(PY_CLOSE)
    ):
        return None
    source = response[len(PY_OPEN) : -len(PY_CLOSE)]
    entry = _tiny_entry(response)
    if entry is None or entry[0] != source + "\n":
        return None
    _, standalone, fn = entry
    runtime = finite_concordant(source, fn, standalone)
    if type(runtime) not in (int, float) or not math.isfinite(runtime):
        return None
    exact = extended_numeric_return(response)
    if not (
        isinstance(exact, NumericReturn)
        and type(exact.actual) is type(runtime)
        and exact.actual == runtime
        and math.isclose(runtime, float(exact.ideal), rel_tol=1e-10, abs_tol=1e-8)
    ):
        return None
    val = exact.ideal
    if _number(f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)) is None:
        return None
    return val
