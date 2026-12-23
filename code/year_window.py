#!/usr/bin/env python3
"""
year_window.py

One place that decides which calendar years enter the MAIN analysis.

The extract scripts (01 / 01b) deliberately keep EVERY year of data they can see. The
restriction to the main-analysis window happens here, and is applied by every script that
reads output/patient_level_data_<SITE>/cohort_<cohort>.parquet:

    02_site_summary.py                  (site aggregates, Table 1/2/3, at-initiation stats)
    04_epi_analysis.py                  (site epi figures / KM curves)
    05_site_variation_analysis.py       (site hazard GLM / GLMM)
    08_cross_site_variation_analysis.py (pooled GLM, which re-reads patient-level data)
    13_table2_visualization.py          (Table 2 figures, which re-read patient-level data)

Keeping all years in the extract is what makes the secular-trend supplement possible:
02_site_summary.py computes `secular_trend_by_year.csv` from the UNFILTERED frames before
applying the window, so the supplement can show the whole record while the main analysis
reports only the window. See 10_supplement_year_trends.py.

The window is set in config/config.py:

    ANALYSIS_YEAR_MIN = 2019
    ANALYSIS_YEAR_MAX = 2025

Either bound may be None (open-ended); both None disables the restriction entirely.

Year source
-----------
The cohort column `anchor_year_group` carries the year of the NE start (t = 0):

  * CLIF sites (01_clif_extract.py)   - a single calendar year, e.g. "2019".
  * MIMIC      (01b_mimic_extract.py) - MIMIC-IV's de-identified 3-year band, e.g. "2017 - 2019".
    A band has no single year, so a band is KEPT when any year in it falls inside the window
    (the overlap rule). "2017 - 2019" therefore survives a 2019-2025 window even though two of
    its three years do not - MIMIC's date shifting makes anything finer impossible, and this is
    the same rule 01b already uses to define the MIMIC-anchoryears site.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

YEAR_COL = "anchor_year_group"
_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")


# ---------------------------------------------------------------------------
# Config access
# ---------------------------------------------------------------------------
def load_window(cfg=None, base_dir: Path | None = None) -> tuple[int | None, int | None]:
    """Return (year_min, year_max) from config/config.py; (None, None) when there is no
    config.py. Stops with an error when config.py lacks either bound.

    Pass `cfg` when the calling script has already exec'd config.py (all of 02/04/05 do);
    otherwise give `base_dir` (the repo root) and this loads it by path, the same way the
    analysis scripts do, so config/ is never mistaken for a namespace package.
    """
    if cfg is None:
        if base_dir is None:
            base_dir = Path(__file__).parent.parent
        cfg_path = Path(base_dir) / "config" / "config.py"
        if not cfg_path.exists():
            return (None, None)
        import importlib.util as _ilu
        spec = _ilu.spec_from_file_location("clif_site_config_yw", cfg_path)
        cfg = _ilu.module_from_spec(spec)
        spec.loader.exec_module(cfg)

    # A missing bound is not an open end: configs written before the bounds existed lack them,
    # and treating that as None silently ran all years. Only an explicit None opens the window.
    missing = [k for k in ("ANALYSIS_YEAR_MIN", "ANALYSIS_YEAR_MAX") if not hasattr(cfg, k)]
    if missing:
        raise SystemExit(
            f"ERROR: {' and '.join(missing)} not set in config/config.py.\n"
            "Copy the 'Main-analysis year window' block from config/config.example.py "
            "(ANALYSIS_YEAR_MIN = 2019, ANALYSIS_YEAR_MAX = 2025). Set a bound to None only "
            "for an open end on purpose."
        )
    ymin, ymax = cfg.ANALYSIS_YEAR_MIN, cfg.ANALYSIS_YEAR_MAX
    return (int(ymin) if ymin is not None else None,
            int(ymax) if ymax is not None else None)


def window_label(ymin: int | None, ymax: int | None) -> str:
    """Human-readable window: '2019-2025', '2019 onward', 'through 2025', or 'all years'."""
    if ymin is None and ymax is None:
        return "all years"
    if ymin is None:
        return f"through {ymax}"
    if ymax is None:
        return f"{ymin} onward"
    return f"{ymin}-{ymax}"


# ---------------------------------------------------------------------------
# Year parsing
# ---------------------------------------------------------------------------
def parse_years(value) -> list[int]:
    """Every 4-digit year in an anchor_year_group value.

    "2019" -> [2019];  "2017 - 2019" -> [2017, 2019].
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [int(y) for y in _YEAR_RE.findall(str(value))]


def year_point(value) -> float:
    """A single numeric x-position for a group label: the year itself, or a band's midpoint.

    NaN when no year can be parsed. Used only for plotting the supplement, never for filtering.
    """
    ys = parse_years(value)
    if not ys:
        return float("nan")
    return (min(ys) + max(ys)) / 2.0


def year_points(groups) -> pd.Series:
    """Vectorised `year_point` over a Series / list of anchor_year_group labels."""
    idx = getattr(groups, "index", None)
    return pd.Series([year_point(v) for v in groups], index=idx, dtype="float64")


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def in_window(value, ymin: int | None, ymax: int | None) -> bool:
    """True when any year parsed from `value` falls inside [ymin, ymax] (the overlap rule).

    A value with no parseable year is KEPT - a site that never populated anchor_year_group
    must not be silently emptied by a window it cannot be evaluated against.
    """
    ys = parse_years(value)
    if not ys:
        return True
    lo = ymin if ymin is not None else min(ys)
    hi = ymax if ymax is not None else max(ys)
    return any(lo <= y <= hi for y in ys)


def mask(groups, ymin: int | None, ymax: int | None) -> pd.Series:
    """Boolean keep-mask over a Series of anchor_year_group values."""
    s = pd.Series(groups)
    if ymin is None and ymax is None:
        return pd.Series(True, index=s.index)
    return s.map(lambda v: in_window(v, ymin, ymax))


def apply_window(
    cohort: pd.DataFrame,
    ymin: int | None,
    ymax: int | None,
    *,
    verbose: bool = True,
    site: str = "",
) -> tuple[pd.DataFrame, int, str]:
    """Restrict a cohort frame to the main-analysis year window.

    Returns (filtered_cohort, n_excluded, label). The frame is returned untouched (and
    n_excluded = 0) when the window is open on both ends or the site has no `anchor_year_group`
    column at all, so this is safe to call unconditionally.
    """
    label = window_label(ymin, ymax)
    open_window = ymin is None and ymax is None
    if open_window or YEAR_COL not in cohort.columns:
        if verbose and not open_window and YEAR_COL not in cohort.columns:
            suffix = f" for {site}" if site else ""
            print(f"  Year window {label}: SKIPPED - no '{YEAR_COL}' column{suffix}")
        return cohort, 0, label

    keep = mask(cohort[YEAR_COL], ymin, ymax).to_numpy()
    n_excl = int((~keep).sum())
    out = cohort.loc[keep].copy()

    if verbose:
        tag = f"[{site}] " if site else "  "
        print(f"{tag}Year window {label}: keeping {len(out):,} of {len(cohort):,} "
              f"patients (excluded {n_excl:,})")
        if n_excl:
            dropped = pd.Series(cohort.loc[~keep, YEAR_COL]).value_counts().sort_index()
            print(f"{tag}  excluded years: "
                  + ", ".join(f"{k}: {v:,}" for k, v in dropped.items()))
    return out, n_excl, label


def filter_cohort_and_features(
    cohort: pd.DataFrame,
    features: pd.DataFrame | None,
    ymin: int | None,
    ymax: int | None,
    *,
    verbose: bool = True,
    site: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame | None, int, str]:
    """apply_window on the cohort, then subset `features` to the surviving stay_ids."""
    coh, n_excl, label = apply_window(cohort, ymin, ymax, verbose=verbose, site=site)
    if features is not None and n_excl:
        features = features[features["stay_id"].isin(set(coh["stay_id"]))].copy()
    return coh, features, n_excl, label


def filter_count_row(n_retained: int, n_excluded: int, label: str) -> dict:
    """The cohort_filter_counts row recording the window.

    Written in the "Restricted to ... (excluded N)" form that 09_cohort_descriptives.py's
    `flow_stages` already understands: it is a retained-count STAGE, not an exclusion row, so
    the patient flow diagram reconciles without special-casing.
    """
    return {
        "step": f"Restricted to analysis years {label} (excluded {n_excluded:,})",
        "n_hospitalizations": int(n_retained),
    }
