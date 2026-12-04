"""
analysis_variants.py — the two analysis axes that produce parallel copies of the pipeline.

Everything in the pipeline is run once per (window, model arm) pair. Both axes are
orthogonal to the cohort definition (sepsis3 / rhee / rhee_clifpy), which already had its
own directory level, so they slot in around it:

    WINDOW AXIS  — which calendar years the analysis covers.
        "main"  ANALYSIS_YEAR_MIN..ANALYSIS_YEAR_MAX from config/config.py (2019-2025)
        "all"   every year the extract kept, with no restriction at all

      The window changes the cohort itself, so it has to separate *all* downstream
      output — tables, epi figures and models alike. It therefore tags the COHORT
      DIRECTORY, giving sibling trees that can coexist:

        output/upload_to_box_<SITE>/sepsis3/            window = main
        output/upload_to_box_<SITE>/sepsis3_allyears/   window = all

      Site discovery globs on `upload_to_box_*` keep working unchanged, and a
      coordinating script reads one tree or the other by cohort directory name.

    MODEL AXIS   — whether serum lactate is a covariate in the hazard model.
        "base"     the pre-lactate specification (SOFA components + NEE + ICU type)
        "lactate"  the same plus time-varying serum lactate

      The model arm changes only 05's fits and what 08/12 build from them; it leaves
      01/02/04 untouched (the cohort and the descriptive tables are identical across
      arms). It therefore nests INSIDE the cohort directory rather than beside it:

        output/upload_to_box_<SITE>/sepsis3/models/base/
        output/upload_to_box_<SITE>/sepsis3/models/lactate/

      and symmetrically for the cross-site outputs:

        output/cross_site_results/sepsis3/models/<arm>/
        output/cross_site_plots/sepsis3/models/<arm>/

Why lactate is an arm rather than a covariate that is simply always in: lactate is a
cohort-DEFINING variable for both Sepsis-3 and Rhee (both require >= 2 mmol/L at entry),
so its lower tail is truncated by construction and conditioning on it is not a free
choice. Keeping both fits lets the paper show what the covariate does rather than assert it.

Nothing here reads or writes data; it only computes names and bounds, so the per-site
scripts and the coordinating scripts cannot disagree about where a variant lives.
"""

from __future__ import annotations

from pathlib import Path

import year_window as _yw

# ── the two axes ──────────────────────────────────────────────────────────────

WINDOW_CHOICES = ("main", "all")
WINDOW_DEFAULT = "main"

MODEL_ARMS = ("base", "lactate")
MODEL_DEFAULT = "lactate"

#: directory / filename tag per window. "main" is untagged so the existing layout,
#: every path already written into the README, and every collected Box folder stay valid.
_WINDOW_TAG = {"main": "", "all": "_allyears"}

_WINDOW_LABEL = {
    "main": "main analysis window",
    "all": "all cohort years",
}

MODEL_LABEL = {
    "base": "without lactate",
    "lactate": "with lactate",
}

#: Long form for figure titles and report headings.
MODEL_DESCRIPTION = {
    "base": "SOFA components + NEE (no lactate term)",
    "lactate": "SOFA components + NEE + serum lactate",
}


# ── argparse helpers ──────────────────────────────────────────────────────────

def add_window_arg(parser, default: str = WINDOW_DEFAULT) -> None:
    """Add --window to a parser. Every script that reads or writes a cohort tree needs it."""
    parser.add_argument(
        "--window", default=default, choices=list(WINDOW_CHOICES),
        help="main = the config year window (default); all = every year in the extract, "
             "written to a parallel <cohort>_allyears tree",
    )


def add_model_arg(parser, default: str = MODEL_DEFAULT, allow_both: bool = False) -> None:
    """Add --model to a parser. Only scripts that touch the hazard models need it."""
    choices = list(MODEL_ARMS) + (["both"] if allow_both else [])
    parser.add_argument(
        "--model", default=("both" if allow_both else default), choices=choices,
        help="base = no lactate covariate; lactate = with serum lactate"
             + ("; both = run each arm in turn (default)" if allow_both else ""),
    )


def resolve_model_arms(value: str) -> list[str]:
    """'both' -> every arm, otherwise the single arm named, as a list."""
    return list(MODEL_ARMS) if value == "both" else [value]


# ── window resolution ─────────────────────────────────────────────────────────

def window_bounds(window: str, cfg=None, base_dir: Path | None = None):
    """(ymin, ymax) for a window name.

    "main" defers to year_window.load_window, so the bounds stay in config/config.py and
    this module never becomes a second place to edit them. "all" is (None, None), which
    year_window.apply_window treats as no restriction.
    """
    _check_window(window)
    if window == "all":
        return None, None
    return _yw.load_window(cfg, base_dir=base_dir)


def window_label(window: str, cfg=None, base_dir: Path | None = None) -> str:
    """Human-readable window, e.g. '2019-2025' or 'all years'. For titles and captions."""
    _check_window(window)
    if window == "all":
        return "all years"
    ymin, ymax = window_bounds(window, cfg, base_dir)
    return _yw.window_label(ymin, ymax)


def window_description(window: str) -> str:
    _check_window(window)
    return _WINDOW_LABEL[window]


# ── path construction ─────────────────────────────────────────────────────────

def cohort_dir_name(cohort: str, window: str = WINDOW_DEFAULT) -> str:
    """'sepsis3' -> 'sepsis3' (main) or 'sepsis3_allyears' (all).

    This is the single definition of the window's directory tag. Pass the result anywhere
    a cohort directory name is needed; never build the tag by hand.
    """
    _check_window(window)
    return f"{cohort}{_WINDOW_TAG[window]}"


def base_cohort(cohort_dir: str) -> str:
    """Inverse of cohort_dir_name: strip any window tag back to the plain cohort name."""
    for tag in _WINDOW_TAG.values():
        if tag and cohort_dir.endswith(tag):
            return cohort_dir[: -len(tag)]
    return cohort_dir


def window_of(cohort_dir: str) -> str:
    """Which window a cohort directory name belongs to."""
    for window, tag in _WINDOW_TAG.items():
        if tag and cohort_dir.endswith(tag):
            return window
    return "main"


def file_suffix(window: str = WINDOW_DEFAULT, model: str | None = None) -> str:
    """Filename tag for outputs that land in a shared folder rather than a variant folder.

    Figures written into a per-variant directory do NOT need this — the directory already
    disambiguates them. Use it only for things that sit above the variant level (the paper
    HTML, manuscript exports) where two variants would otherwise collide on one name.
    """
    _check_window(window)
    tag = _WINDOW_TAG[window]
    if model is not None:
        _check_model(model)
        tag += f"_{model}"
    return tag


def model_dir(cohort_path: Path, model: str = MODEL_DEFAULT) -> Path:
    """<cohort dir>/models/<arm> — where a model arm's own outputs live.

    Applies equally to a site's upload_to_box cohort folder and to the coordinating
    site's cross_site_results / cross_site_plots cohort folders.
    """
    _check_model(model)
    return Path(cohort_path) / "models" / model


def site_cohort_dir(data_root: Path, site: str, cohort: str,
                    window: str = WINDOW_DEFAULT) -> Path:
    """output/upload_to_box_<SITE>/<cohort dir>/ for one site and window."""
    return Path(data_root) / f"upload_to_box_{site}" / cohort_dir_name(cohort, window)


def site_model_dir(data_root: Path, site: str, cohort: str,
                   window: str = WINDOW_DEFAULT, model: str = MODEL_DEFAULT) -> Path:
    """output/upload_to_box_<SITE>/<cohort dir>/models/<arm>/ for one site."""
    return model_dir(site_cohort_dir(data_root, site, cohort, window), model)


def cross_site_dir(data_root: Path, kind: str, cohort: str,
                   window: str = WINDOW_DEFAULT) -> Path:
    """output/cross_site_<kind>/<cohort dir>/ — kind is 'results' or 'plots'."""
    if kind not in ("results", "plots"):
        raise ValueError(f"kind must be 'results' or 'plots', got {kind!r}")
    return Path(data_root) / f"cross_site_{kind}" / cohort_dir_name(cohort, window)


# ── packet naming ─────────────────────────────────────────────────────────────
# The packet filename keeps the PLAIN cohort name (not the window-tagged directory
# name), because the window is already encoded in the directory and 08 matches packets
# on the cohort it was asked for. Changing the filename would silently orphan every
# packet a site has already uploaded.

def packet_name(cohort: str, site: str) -> str:
    return f"site_variation_packet_{base_cohort(cohort)}_{site}.json"


# ── validation ────────────────────────────────────────────────────────────────

def _check_window(window: str) -> None:
    if window not in WINDOW_CHOICES:
        raise ValueError(f"unknown window {window!r}; expected one of {WINDOW_CHOICES}")


def _check_model(model: str) -> None:
    if model not in MODEL_ARMS:
        raise ValueError(f"unknown model arm {model!r}; expected one of {MODEL_ARMS}")


def describe(window: str = WINDOW_DEFAULT, model: str | None = None) -> str:
    """One-line banner for a run, e.g. 'window=main (2019-2025), model=lactate'."""
    bits = [f"window={window} ({window_label(window)})"]
    if model is not None:
        bits.append(f"model={model} ({MODEL_LABEL[model]})")
    return ", ".join(bits)
