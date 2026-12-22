#!/usr/bin/env python3
"""
10_supplement_year_trends.py  [COORDINATING SITE ONLY]

Supplemental figure: the three quantities the paper's conclusions rest on, plotted by
calendar year over EVERY year in the data — including the years the main analysis excludes.

The main analysis is restricted to ANALYSIS_YEAR_MIN..ANALYSIS_YEAR_MAX (config/config.py,
applied by code/year_window.py). The extract scripts still keep every year, and
02_site_summary.py writes `secular_trend_by_year.csv` from those unwindowed frames. This script
reads only that aggregate — so it is as federation-safe as the rest of 07-13 — and draws:

  Panel A  Vasopressin use         % of NE-start patients who ever receive vasopressin
                                   (Wilson 95% CI band)
  Panel B  NEE before initiation   NEE in the HOUR BEFORE vasopressin starts, mcg/kg/min
                                   (median, IQR band), among initiators
  Panel C  Time to initiation      hours from NE start to vasopressin start
                                   (median, IQR band), among initiators

Years outside the main-analysis window are shaded and drawn with open markers, so a reader can
see at a glance what restricting the window did and did not change.

Reads:
  output/upload_to_box_<SITE>/<cohort>/secular_trend_by_year.csv   (02_site_summary.py)

Writes (output/cross_site_plots/<cohort>/):
  supplement_year_trends_<cohort>.png        CLIF sites
  supplement_year_trends_<cohort>_with_mimic.png   + MIMIC, when present
  supplement_year_trends_<cohort>.csv        the plotted values, tidied, for the supplement table

Usage:
    uv run python code/10_supplement_year_trends.py
    uv run python code/10_supplement_year_trends.py --cohort rhee
    uv run python code/10_supplement_year_trends.py --version with_mimic
"""

import argparse
import importlib.util
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent.parent
if str(BASE_DIR / "code") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "code"))
import year_window as _yw                      # noqa: E402  (needs the path insert above)

_ap = argparse.ArgumentParser()
_ap.add_argument("--cohort", default="both",
                 choices=["sepsis3", "rhee", "rhee_clifpy", "both"])
_ap.add_argument("--version", default="both", choices=["clif", "with_mimic", "both"],
                 help="clif = CLIF sites only; with_mimic = also show the MIMIC sites; "
                      "both (default) writes each")
_ap.add_argument("--sites", nargs="*", default=None, help="Restrict to these sites")
_args = _ap.parse_args()

DATA_ROOT = BASE_DIR / "output"

# This step deliberately has no --window: it is the all-years supplement, and it reads the
# secular_trend_by_year.csv that the main-window 02 run owns (that file already spans every
# year). COHORT / OUT_DIR are rebound per cohort by _set_cohort, so --cohort both can run
# all three cohorts in one process the way 05 rebinds its model arm.
COHORT: str = ""
OUT_DIR: Path = DATA_ROOT / "cross_site_plots"


def _set_cohort(cohort: str) -> None:
    global COHORT, OUT_DIR
    COHORT = cohort
    OUT_DIR = DATA_ROOT / "cross_site_plots" / COHORT
    OUT_DIR.mkdir(parents=True, exist_ok=True)


_set_cohort("sepsis3" if _args.cohort == "both" else _args.cohort)

MIMIC_SITES   = {"MIMIC", "MIMIC-all", "MIMIC-anchoryears"}
# This figure is the *all available years* supplement, so the anchor-year-restricted pseudo
# site is redundant here: MIMIC-anchoryears is a subset of MIMIC-all and traces the same
# curve over the subset of bands it keeps. Only MIMIC-all is drawn. (The distinction still
# matters downstream in 08, where MIMIC-all is shown but never pooled.)
EXCLUDE_SITES = {"MIMIC",                 # retired pre-split folder
                 "MIMIC-anchoryears"}


# ── config: palette + the window the main analysis actually used ───────────────
def _load_cfg():
    p = BASE_DIR / "config" / "config.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("clif_cfg", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_cfg()
YEAR_MIN, YEAR_MAX = _yw.load_window(_cfg, base_dir=BASE_DIR)
YEAR_LABEL = _yw.window_label(YEAR_MIN, YEAR_MAX)

# Site colours come from config's LOGO_PALETTE, so this figure matches every other figure in
# the paper. Those are institutional brand colours: their pairwise separation is wide (worst
# pair, maroon vs green, sits at the colour-vision-deficiency target of dE 8 under simulated
# deuteranopia and at dE 25 under normal vision), but they sit below the usual data-viz
# lightness band, so identity is never carried by hue alone here — every series also gets its
# own line style, its own marker, and a direct end-label.
_LOGO_PAL = {k.upper(): v for k, v in getattr(_cfg, "LOGO_PALETTE", {}).items()} if _cfg else {}
_FALLBACK = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
_SITE_LS  = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
_SITE_MK  = ["o", "s", "^", "D", "v"]

INK        = "#1a1a19"      # primary text
INK_MUTED  = "#6b6b68"      # secondary text / axis labels
GRID       = "#dcdcda"      # recessive grid
EXCL_FILL  = "#f0f0ee"      # shaded out-of-window region
EXCL_EDGE  = "#c9c9c6"


# ── panels ────────────────────────────────────────────────────────────────────
# (feature in secular_trend_by_year.csv, panel title, y label, band meaning)
PANELS = [
    ("ever_vaso", "Vasopressin use",
     "Ever received vasopressin (%)", "Wilson 95% CI"),
    ("nee", "NEE before initiation",
     "NEE in hour before vasopressin\n(mcg/kg/min)", "IQR"),
    ("time_hour", "Time to initiation",
     "NE start to vasopressin start (h)", "IQR"),
]


def discover_sites() -> list[str]:
    found = []
    for d in sorted(DATA_ROOT.glob("upload_to_box_*")):
        site = d.name.replace("upload_to_box_", "")
        if (d / COHORT / "secular_trend_by_year.csv").exists():
            found.append(site)
    if _args.sites:
        return [s for s in found if s in _args.sites]
    return [s for s in found if s not in EXCLUDE_SITES]


def load_site(site: str) -> pd.DataFrame | None:
    p = DATA_ROOT / f"upload_to_box_{site}" / COHORT / "secular_trend_by_year.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, encoding="utf-8")
    if df.empty:
        return None
    df["site"] = site
    # `n` is suppressed as the string "<11" for thin years, so it is not numeric; keep the
    # raw label and a numeric copy that is NaN exactly where the cell was suppressed.
    df["n_numeric"] = pd.to_numeric(df["n"], errors="coerce")
    if "year_point" not in df.columns:      # tolerate a packet written before year_point existed
        df["year_point"] = _yw.year_points(df["group"])
    if "in_analysis_window" not in df.columns:
        df["in_analysis_window"] = [int(_yw.in_window(g, YEAR_MIN, YEAR_MAX)) for g in df["group"]]
    return df


def _series(df: pd.DataFrame, site: str, feature: str) -> pd.DataFrame:
    """One site x feature series, sorted by year, suppressed rows dropped."""
    sub = df[(df["site"] == site) & (df["feature"] == feature)].copy()
    if sub.empty:
        return sub
    for c in ("median", "q25", "q75", "year_point"):
        if c in sub.columns:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
    sub = sub.dropna(subset=["year_point", "median"]).sort_values("year_point")
    # A de-identified MIMIC band ("2017 - 2019") covers several calendar years. Carry its real
    # extent so draw() can show it: a band may straddle the window boundary, so its midpoint can
    # land inside the shaded "excluded" region while the band itself is kept by the overlap rule.
    sub["year_lo"] = [min(_yw.parse_years(g) or [np.nan]) for g in sub["group"]]
    sub["year_hi"] = [max(_yw.parse_years(g) or [np.nan]) for g in sub["group"]]
    return sub


def draw(all_df: pd.DataFrame, sites: list[str], out_png: Path, subtitle: str) -> None:
    colors = {s: _LOGO_PAL.get(s.upper(), _FALLBACK[i % len(_FALLBACK)])
              for i, s in enumerate(sites)}
    # MIMIC is the de-emphasised reference site everywhere else in the paper; keep that here.
    for s in sites:
        if s in MIMIC_SITES:
            colors[s] = _LOGO_PAL.get("MIMIC", "#aaaaaa")
    styles  = {s: _SITE_LS[i % len(_SITE_LS)] for i, s in enumerate(sites)}
    markers = {s: _SITE_MK[i % len(_SITE_MK)] for i, s in enumerate(sites)}

    # 200 mm wide, the paper's figure width (see 11_manuscript_plots.py).
    fig, axes = plt.subplots(1, 3, figsize=(200 / 25.4, 70 / 25.4))

    yr_all = pd.to_numeric(all_df["year_point"], errors="coerce").dropna()
    x_lo, x_hi = (yr_all.min() - 0.6, yr_all.max() + 0.6) if len(yr_all) else (2015, 2026)

    for ax, (feature, title, ylabel, band_name) in zip(axes, PANELS):
        # --- the excluded-year region, drawn first so data sits on top ---
        if YEAR_MIN is not None and YEAR_MIN - 0.5 > x_lo:
            ax.axvspan(x_lo, YEAR_MIN - 0.5, facecolor=EXCL_FILL, edgecolor="none", zorder=0)
            ax.axvline(YEAR_MIN - 0.5, color=EXCL_EDGE, lw=0.8, zorder=1)
        if YEAR_MAX is not None and YEAR_MAX + 0.5 < x_hi:
            ax.axvspan(YEAR_MAX + 0.5, x_hi, facecolor=EXCL_FILL, edgecolor="none", zorder=0)
            ax.axvline(YEAR_MAX + 0.5, color=EXCL_EDGE, lw=0.8, zorder=1)

        # Spread each site's points a little around the year tick. The spread column is what
        # makes the IQR bars readable: at three sites, three translucent IQR *bands* overlap
        # into one opaque mass that hides every median, which is the whole point of the panel.
        n_s = max(len(sites), 1)
        dodge = {s: (i - (n_s - 1) / 2) * (0.30 / max(n_s - 1, 1)) for i, s in enumerate(sites)}

        for site in sites:
            s = _series(all_df, site, feature)
            if s.empty:
                continue
            col, ls, mk = colors[site], styles[site], markers[site]
            x = s["year_point"] + dodge[site]

            # IQR (or, for ever_vaso, the Wilson CI) as a thin dodged bar per year.
            if {"q25", "q75"} <= set(s.columns):
                b = s.dropna(subset=["q25", "q75"])
                if len(b):
                    ax.vlines(b["year_point"] + dodge[site], b["q25"], b["q75"],
                              color=col, lw=0.9, alpha=0.40, zorder=2)

            # Multi-year groups: a horizontal whisker across the years the point summarises,
            # so a banded point sitting inside the shading is self-explaining rather than
            # looking like a mislabelled exclusion.
            banded = s[s["year_hi"] > s["year_lo"]]
            if len(banded):
                ax.hlines(banded["median"], banded["year_lo"], banded["year_hi"],
                          color=col, lw=0.9, alpha=0.55, zorder=3)

            ax.plot(x, s["median"], ls=ls, color=col, lw=1.6,
                    zorder=3, solid_capstyle="round")

            # Filled markers inside the window, open markers outside it: the shading says
            # which years were excluded, the marker fill repeats it per point.
            inside = s["in_analysis_window"].astype(int) == 1
            ax.plot(x[inside], s.loc[inside, "median"],
                    ls="none", marker=mk, ms=5.0, mfc=col, mec="white", mew=0.6, zorder=4)
            ax.plot(x[~inside], s.loc[~inside, "median"],
                    ls="none", marker=mk, ms=5.0, mfc="white", mec=col, mew=1.3, zorder=4)

        # pad leaves room for the caption line between the title and the axes.
        ax.set_title(title, fontsize=8, color=INK, fontweight="bold", pad=15)
        ax.set_ylabel(ylabel, fontsize=7, color=INK_MUTED)
        ax.text(0.5, 1.012,
                f"bars = {band_name}" if feature == "ever_vaso" else f"median, bars = {band_name}",
                transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6, color=INK_MUTED)
        ax.set_xlabel("Year of norepinephrine start", fontsize=7, color=INK_MUTED)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlim(x_lo, x_hi)
        ax.tick_params(labelsize=7, colors=INK_MUTED, length=2.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        if len(yr_all):
            yrs = sorted({int(round(v)) for v in yr_all})
            # Thin the LABELS when there are many years, but keep a tick on every year, so the
            # first and last year are always both labelled (decimating the ticks dropped 2026).
            step = 1 if len(yrs) <= 9 else 2
            keep = set(yrs[::step]) | {yrs[0], yrs[-1]}
            ax.set_xticks(yrs)
            ax.set_xticklabels([str(y) if y in keep else "" for y in yrs],
                               rotation=45, ha="right")
        if feature == "ever_vaso":
            ax.set_ylim(bottom=0)

    # --- legend: identity is never colour-alone, so each entry carries its line style too ---
    handles = [mlines.Line2D([], [], color=colors[s], ls=styles[s], marker=markers[s],
                             ms=4.5, mec="white", mew=0.8, lw=2.0, label=s)
               for s in sites]
    handles += [
        mlines.Line2D([], [], color=INK_MUTED, ls="none", marker="o", ms=5.0,
                      mfc="white", mec=INK_MUTED, mew=1.3,
                      label="open marker / shading = year excluded from main analysis"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5),
               frameon=False, fontsize=7, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.07), handlelength=2.4)

    fig.suptitle(
        f"Secular trend across all available years — main analysis is restricted to {YEAR_LABEL}",
        fontsize=9, color=INK, fontweight="bold", y=1.10,
    )
    fig.text(0.5, 0.965, "\n".join(textwrap.wrap(subtitle, width=118)),
             ha="center", va="bottom", fontsize=7, color=INK_MUTED, linespacing=1.4)

    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out_png, dpi=500, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"  Saved: {out_png.relative_to(BASE_DIR)}")


def write_table(all_df: pd.DataFrame, sites: list[str], out_csv: Path) -> None:
    """The plotted values as a tidy supplement table (one row per site x year)."""
    rows = []
    for site in sites:
        for feature, title, _, _ in PANELS:
            s = _series(all_df, site, feature)
            for _, r in s.iterrows():
                rows.append({
                    "site": site, "cohort": COHORT, "year": r["group"],
                    "in_analysis_window": int(r["in_analysis_window"]),
                    "quantity": title, "feature": feature,
                    "n": r.get("n"), "n_vaso": r.get("n_vaso"),
                    "n_initiators": r.get("n_initiators"),
                    "median": r.get("median"), "low": r.get("q25"), "high": r.get("q75"),
                })
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"  Saved: {out_csv.relative_to(BASE_DIR)}")


def run_cohort() -> bool:
    """Draw the year-trend supplement for the currently selected COHORT.

    Returns False instead of exiting when this cohort has no data anywhere, so --cohort both
    carries on with the others: rhee_clifpy, for one, exists only at the CLIF sites.
    """
    sites_found = discover_sites()
    if not sites_found:
        print(f"  SKIPPED cohort '{COHORT}': no secular_trend_by_year.csv at any site "
              f"(02_site_summary.py writes it from the all-years frames).")
        return False

    frames = {s: load_site(s) for s in sites_found}
    frames = {s: d for s, d in frames.items() if d is not None}
    if not frames:
        print(f"  SKIPPED cohort '{COHORT}': every secular_trend_by_year.csv found was empty.")
        return False
    all_df = pd.concat(frames.values(), ignore_index=True)

    clif_sites = [s for s in frames if s not in MIMIC_SITES]
    mimic_sites = [s for s in frames if s in MIMIC_SITES]
    print(f"Cohort: {COHORT}   Window: {YEAR_LABEL}   "
          f"CLIF sites: {clif_sites}   MIMIC: {mimic_sites}")

    versions = ["clif", "with_mimic"] if _args.version == "both" else [_args.version]
    for version in versions:
        sites = clif_sites if version == "clif" else clif_sites + mimic_sites
        if not sites:
            print(f"  {version}: no sites — skipped")
            continue
        if version == "with_mimic" and not mimic_sites:
            print("  with_mimic: no MIMIC site present — skipped")
            continue
        suffix = "" if version == "clif" else "_with_mimic"
        subtitle = (
            "CLIF sites" if version == "clif"
            else "CLIF sites plus MIMIC. MIMIC years are de-identified 3-year bands: each is "
                 "plotted at its midpoint with a horizontal whisker over the years it covers, "
                 "and a band is kept whenever any of its years falls in the window"
        )
        draw(all_df[all_df["site"].isin(sites)], sites,
             OUT_DIR / f"supplement_year_trends_{COHORT}{suffix}.png", subtitle)
        write_table(all_df, sites,
                    OUT_DIR / f"supplement_year_trends_{COHORT}{suffix}.csv")
    return True


def main() -> None:
    cohorts = (["sepsis3", "rhee", "rhee_clifpy"] if _args.cohort == "both"
               else [_args.cohort])
    done = []
    for c in cohorts:
        print(f"\n{'=' * 70}\n10 supplement year trends - {c}\n{'=' * 70}")
        _set_cohort(c)
        if run_cohort():
            done.append(c)
    if not done:
        raise SystemExit(
            f"No cohort produced a year-trend supplement (tried: {', '.join(cohorts)}).\n"
            "Run 02_site_summary.py per site first.")
    print(f"\n[10] Wrote year-trend supplements for: {', '.join(done)}")


if __name__ == "__main__":
    main()
