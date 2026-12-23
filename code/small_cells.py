"""
small_cells.py

The small-cell rule for every file written to output/upload_to_box_<SITE>/ (02 / 04 / 05).

A count from 1 to MIN_CELL - 1 is never written, and neither is a denominator in that range
(a percentage and its denominator give the numerator back). 0 is written. A suppressed count
is left empty (NaN in a CSV, null in JSON), which the coordinating scripts already skip when
they pool. Ages are top-coded at AGE_TOPCODE before any summary.
"""

import numpy as np
import pandas as pd

MIN_CELL = 11      # smallest count that may be shown
AGE_TOPCODE = 89   # older ages are reported as this (HIPAA safe-harbor top-code)


def is_small(n):
    """True where a count is 1..MIN_CELL-1; 0 and NaN are not small. Scalar or array."""
    return (n >= 1) & (n < MIN_CELL)


def suppress(df: pd.DataFrame, counts, derived=()) -> pd.DataFrame:
    """Blank the small cells of `counts`. A row with any small count also loses its
    `derived` columns (percentages, means, ... computed from those patients)."""
    counts, derived = list(counts), list(derived)
    small = is_small(df[counts].apply(pd.to_numeric, errors="coerce"))
    out = df.copy()
    out[counts] = out[counts].mask(small)
    if derived:
        out[derived] = out[derived].mask(small.any(axis=1), axis=0)
    return out


def suppress_json(obj, keys=("n", "pos", "n1", "n2")):
    """The same rule for a nested JSON payload. A stats dict (no nested values) holding a small
    count under `keys` becomes None, the payload's existing "suppressed" value; in any other
    dict only that count is nulled."""
    if isinstance(obj, list):
        return [suppress_json(v, keys) for v in obj]
    if not isinstance(obj, dict):
        return obj
    small = {k for k in keys
             if isinstance(obj.get(k), (int, float)) and not isinstance(obj.get(k), bool)
             and is_small(obj[k])}
    if small and not any(isinstance(v, (dict, list)) for v in obj.values()):
        return None
    return {k: None if k in small else suppress_json(v, keys) for k, v in obj.items()}
