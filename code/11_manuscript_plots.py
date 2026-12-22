#!/usr/bin/env python3
"""
11_manuscript_plots.py  [COORDINATING SITE ONLY]

Manuscript-quality export of the paper's figures.

Re-runs the figure-producing scripts (07, 08, 09, 12, 13) IN-PROCESS with matplotlib's
Figure.savefig hooked. Every whitelisted paper figure (see MANUSCRIPT_STEMS) is saved, in addition
to its normal output, as:
  * <stem>.png           500 DPI, transparent background
  * <stem>_panelN.png    each subplot of a multi-panel figure as its own PNG
  * <stem>_legend*.png   each visible legend as its own PNG

The CLIF-only, "_with_mimic" and per-MIMIC-site ("_MIMIC-all", "_MIMIC-anchoryears") versions of a
figure are all exported (the suffix is ignored when matching the whitelist).

Output: output/manuscript_plots/<cohort>/

Run 07, 08, 09 (and 12 for its own figures) need the per-site pipeline outputs first; this script
only repeats their plotting, so nothing is recomputed that those scripts do not already compute.

Usage:
    uv run python code/11_manuscript_plots.py                    # sepsis3
    uv run python code/11_manuscript_plots.py --cohort rhee      # supplement
"""

import argparse
import re
import runpy
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as _mpl_fig

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_ap = argparse.ArgumentParser()
_ap.add_argument("--cohort", default="sepsis3", choices=["sepsis3", "rhee", "rhee_clifpy"])
_ap.add_argument("--skip", nargs="*", default=[], choices=["07", "08", "09", "12", "13"],
                 help="Skip re-running one of the figure scripts")

BASE_DIR = Path(__file__).parent.parent
CODE_DIR = BASE_DIR / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
import analysis_variants as _av                  # noqa: E402  (needs the path insert above)
_av.add_window_arg(_ap)
_av.add_model_arg(_ap)
_args = _ap.parse_args()

COHORT = _args.cohort
WINDOW = _args.window
MODEL  = _args.model
# Exports are per variant too, or the all-years run would overwrite the main-window PNGs
# with figures that look identical and are not.
MS_DIR = (BASE_DIR / "output" / "manuscript_plots"
          / f"{_av.cohort_dir_name(COHORT, WINDOW)}" / MODEL)
MS_DIR.mkdir(parents=True, exist_ok=True)

# ── The paper's figures (stems, without version suffixes) ─────────────────────
MANUSCRIPT_STEMS = {
    # Section 1 — cohort selection                                  (09)
    f"patient_flow_{COHORT}", f"location_profile_heatmap_{COHORT}",
    # Sections 3-4 — who gets vasopressin / what else do they get   (07)
    "ms_km_ever_never_vaso", "ms_cif_by_nee_bin",
    "ms_dose_contribution_by_hour", "ms_dose_contribution_by_nee_bin",
    "ms_pressor_counts_full_traj_with_vaso",
    # Section 5 — sources of variation                              (08)
    f"site_effects_forest_{COHORT}", f"variance_attribution_{COHORT}",
    f"p_vaso_vs_nee_{COHORT}", f"p_vaso_vs_time_{COHORT}", f"p_vaso_by_icu_{COHORT}",
    f"love_plot_{COHORT}", f"coefficients_forest_{COHORT}",
}
MANUSCRIPT_PREFIXES = ("fig_", "table2_")   # 12's own figures (pressor strategy / enrichment / outcome / location scatters) and 13's Table 2 figures
FIXED_SIZE_PREFIXES = ("location_profile_heatmap_", "variance_attribution_")   # 200 mm wide @ 500 DPI (09, 08)
_VERSION_SUFFIX = re.compile(r"(_with_mimic|_MIMIC-all|_MIMIC-anchoryears)$")


def is_manuscript_stem(stem: str) -> bool:
    base = stem
    while True:
        new = _VERSION_SUFFIX.sub("", base)
        if new == base:
            break
        base = new
    return base in MANUSCRIPT_STEMS or base.startswith(MANUSCRIPT_PREFIXES)


# ── Monkey-patch: intercept Figure.savefig ────────────────────────────────────
_ORIG_SAVEFIG = _mpl_fig.Figure.savefig
_DONE: set = set()


def _do_ms_save(fig, stem: str) -> None:
    """500 DPI, transparent full figure + each panel + each legend."""
    orig_fig_alpha = fig.patch.get_alpha()
    orig_ax_alphas = [ax.patch.get_alpha() for ax in fig.axes]
    for ax in fig.axes:
        ax.patch.set_alpha(0)
    fig.patch.set_alpha(0)

    # Figures drawn at their final manuscript size are exported on their exact canvas (no cropping) and
    # are not split into panels / legends (their colour bar is not a panel).
    fixed = stem.startswith(FIXED_SIZE_PREFIXES)
    _ORIG_SAVEFIG(fig, MS_DIR / f"{stem}.png", dpi=500, bbox_inches=None if fixed else "tight", transparent=True)
    print(f"  [MS] {stem}.png" + ("  (fixed size)" if fixed else ""))
    if fixed:
        fig.patch.set_alpha(orig_fig_alpha)
        for ax, a in zip(fig.axes, orig_ax_alphas):
            ax.patch.set_alpha(a)
        return

    visible = [ax for ax in fig.axes if ax.get_visible()]
    if len(visible) > 1:
        try:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            for i, ax in enumerate(visible):
                bb = ax.get_tightbbox(renderer)
                if bb is None:
                    continue
                _ORIG_SAVEFIG(fig, MS_DIR / f"{stem}_panel{i + 1}.png", dpi=500,
                              bbox_inches=bb.transformed(fig.dpi_scale_trans.inverted()), transparent=True)
                print(f"  [MS] {stem}_panel{i + 1}.png")
        except Exception as exc:
            print(f"  [MS] Panel-split warning ({stem}): {exc}")

    written_legends = set()     # this call only: never trust files left on disk from an earlier run
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for j, leg in enumerate(fig.legends):
            bb = leg.get_tightbbox(renderer)
            if bb is not None:
                suf = f"_legend{j}" if j else "_legend"
                _ORIG_SAVEFIG(fig, MS_DIR / f"{stem}{suf}.png", dpi=500,
                              bbox_inches=bb.transformed(fig.dpi_scale_trans.inverted()), transparent=True)
                written_legends.add(f"{stem}{suf}")
                print(f"  [MS] {stem}{suf}.png")
        for i, ax in enumerate(fig.axes):
            leg = ax.get_legend()
            if leg and leg.get_visible():
                bb = leg.get_tightbbox(renderer)
                suf = f"_legend_ax{i}" if len(fig.axes) > 1 else "_legend"
                path = MS_DIR / f"{stem}{suf}.png"
                if bb is not None and f"{stem}{suf}" not in written_legends:
                    _ORIG_SAVEFIG(fig, path, dpi=500,
                                  bbox_inches=bb.transformed(fig.dpi_scale_trans.inverted()), transparent=True)
                    written_legends.add(f"{stem}{suf}")
                    print(f"  [MS] {stem}{suf}.png")
    except Exception as exc:
        print(f"  [MS] Legend warning ({stem}): {exc}")

    fig.patch.set_alpha(orig_fig_alpha)
    for ax, a in zip(fig.axes, orig_ax_alphas):
        ax.patch.set_alpha(a)


def _hook(fig_self, filename, *args, **kwargs):
    """Always do the normal save; also export whitelisted figures in manuscript form (once)."""
    _ORIG_SAVEFIG(fig_self, filename, *args, **kwargs)
    try:
        stem = Path(str(filename)).stem
        if stem not in _DONE and is_manuscript_stem(stem):
            _DONE.add(stem)
            _do_ms_save(fig_self, stem)
    except Exception as exc:
        print(f"  [MS] Hook error for {filename}: {exc}")


def _run(script: str, argv: list) -> None:
    print("\n" + "=" * 70 + f"\n{script} {' '.join(argv)}\n" + "=" * 70)
    old = sys.argv[:]
    sys.argv = [script] + argv
    try:
        runpy.run_path(str(CODE_DIR / script), run_name="__main__")
    except SystemExit:
        pass                      # scripts end with SystemExit(0) after dispatching
    except Exception as exc:
        import traceback
        print(f"  {script} error: {exc}")
        traceback.print_exc()
    finally:
        sys.argv = old
        # a script may install its own savefig wrapper (07 does, for its "_with_mimic" file
        # suffix); put our hook back so it cannot leak into the next script
        _mpl_fig.Figure.savefig = _hook


_mpl_fig.Figure.savefig = _hook
try:
    # explicit --version so 07 does not hand off to subprocesses (which would bypass the hook)
    _win = ["--window", WINDOW]
    _arm = ["--model", MODEL]
    if "07" not in _args.skip:
        for version in ("clif", "mimic"):
            _run("07_multisite_epi_plots.py",
                 ["--cohort", COHORT, "--version", version] + _win)
    if "08" not in _args.skip:
        # one arm per 11 run: the hook writes into a single MS_DIR, so exporting both arms
        # in one pass would put two different models' figures in the same folder
        _run("08_cross_site_variation_analysis.py", ["--cohort", COHORT] + _win + _arm)
    if "09" not in _args.skip:
        _run("09_cohort_descriptives.py", ["--cohort", COHORT] + _win)
    if "12" not in _args.skip:
        for version in ("clif", "with_mimic"):       # explicit --version: no subprocess hand-off
            _run("12_paper_figures_report.py", ["--version", version] + _win + _arm)
    if "13" not in _args.skip and COHORT == "sepsis3":     # needs patient-level data (UCMC / NU / RUSH)
        _run("13_table2_visualization.py", _win)
finally:
    _mpl_fig.Figure.savefig = _ORIG_SAVEFIG

print("\n" + "=" * 70)
saved = sorted(MS_DIR.glob("*.png"))
print(f"Saved {len(saved)} PNG(s) to: {MS_DIR}")
for p in saved:
    print(f"  {p.name}")
