#!/usr/bin/env python3
"""
07_multisite_epi_plots.py  [COORDINATING SITE ONLY]

Multi-site expansion of 04_epi_analysis.py. Reads each contributing site's
federated-safe aggregate CSVs from
  output/upload_to_box_<SITE>/<cohort>/epi_analysis/
(falling back to the old flat output/upload_to_box_<SITE>/epi_analysis/ layout for
sites that haven't migrated), pools them n-weighted, and writes the combined
figures to ONE folder per cohort:
  output/cross_site_plots/<cohort>/ms_*.png

Two versions of every figure (--version):
  clif   (a) CLIF sites only (no MIMIC); each site in its logo / palette colour.
  mimic  (b) supplement: CLIF sites in light grey, MIMIC-all in grey, MIMIC-anchoryears in
             black. File names get a "_with_mimic" suffix.
             Figures coloured by NEE bin / drug / hospital category (KM, CIF, stacked dose
             bars, pressor counts) cannot be coloured by site, so in (b) CLIF sites are NOT
             pooled: each is drawn individually in light grey behind, and each MIMIC site gets
             its own PNG (..._MIMIC-all.png, ..._MIMIC-anchoryears.png) in the usual colours.
The retired pre-split "MIMIC" folder is never used. Override the site list with --sites.

Usage:
    uv run python code/07_multisite_epi_plots.py                    # sepsis3, both versions
    uv run python code/07_multisite_epi_plots.py --cohort rhee --version clif
    uv run python code/07_multisite_epi_plots.py --cohort both      # sepsis3, rhee, rhee_clifpy
    uv run python code/07_multisite_epi_plots.py --sites UCMC NU MIMIC-anchoryears
"""

import argparse
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

_ap = argparse.ArgumentParser(add_help=True)
_ap.add_argument("--cohort", default="sepsis3",
                 choices=["sepsis3", "rhee", "rhee_clifpy", "both"])
_ap.add_argument("--version", default="both", choices=["clif", "mimic", "both"],
                 help="clif = CLIF sites only; mimic = CLIF (light grey) + MIMIC-all (grey) + "
                      "MIMIC-anchoryears (black); both (default) runs each")
_ap.add_argument("--sites", nargs="+", default=None,
                 help="Sites to plot (default: all discovered, minus the retired 'MIMIC' folder)")
sys.path.insert(0, str(Path(__file__).parent))
import analysis_variants as _av                  # noqa: E402  (needs the path insert above)
_av.add_window_arg(_ap)
_args = _ap.parse_args()

if _args.cohort == "both" or _args.version == "both":
    _cohorts  = ("sepsis3", "rhee", "rhee_clifpy") if _args.cohort == "both" else (_args.cohort,)
    _versions = ("clif", "mimic") if _args.version == "both" else (_args.version,)
    for _c in _cohorts:
        for _v in _versions:
            _cmd = [sys.executable, __file__, "--cohort", _c, "--version", _v,
                    "--window", _args.window]
            if _args.sites:
                _cmd += ["--sites", *_args.sites]
            print(f"[07_multisite_epi_plots] $ {' '.join(_cmd)}", flush=True)
            _r = subprocess.run(_cmd)
            if _r.returncode != 0:
                raise SystemExit(_r.returncode)
    raise SystemExit(0)
VERSION = _args.version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FILE_SUFFIX = "_with_mimic" if VERSION == "mimic" else ""
_PFX = "Multi-site pooled" if VERSION == "clif" else "MIMIC vs CLIF sites (light grey, not pooled)"
if FILE_SUFFIX:
    import matplotlib.figure as _mfig
    _orig_savefig = _mfig.Figure.savefig

    def _savefig_suffixed(self, fname, *a, **k):
        f = Path(fname)
        if "_MIMIC-" in f.stem:        # per-MIMIC-site files already carry their tag
            return _orig_savefig(self, f, *a, **k)
        return _orig_savefig(self, f.with_name(f.stem + FILE_SUFFIX + f.suffix), *a, **k)

    _mfig.Figure.savefig = _savefig_suffixed

# ── paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
COHORT   = _args.cohort
WINDOW   = _args.window
# Window-tagged cohort directory: reads the matching <cohort>[_allyears] tree at each site
# and writes into the matching cross-site folder, so the two windows never collide.
COHORT_DIR = _av.cohort_dir_name(COHORT, WINDOW)
_COHORT_LABELS = {"sepsis3": "Sepsis-3", "rhee": "Rhee", "rhee_clifpy": "Rhee (clifpy)"}
OUT_DIR  = BASE_DIR / "output" / "cross_site_plots" / COHORT_DIR  # the single cross-site plots folder
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── discover sites ─────────────────────────────────────────────────────────────
OUTPUT_ROOT = BASE_DIR / "output"
EXCLUDE_SITES = {"MIMIC"}                 # retired pre-split folder
MIMIC_SITES   = ["MIMIC-all", "MIMIC-anchoryears"]


def _epi_analysis_dir(root: Path) -> Path:
    """<cohort>/epi_analysis/ if it exists, else the old flat epi_analysis/ layout."""
    cohort_dir = root / COHORT / "epi_analysis"
    return cohort_dir if cohort_dir.is_dir() else root / "epi_analysis"


site_dirs = sorted(OUTPUT_ROOT.glob("upload_to_box_*"))
SITES = [d.name.replace("upload_to_box_", "") for d in site_dirs
         if _epi_analysis_dir(d).is_dir()]
if _args.sites:
    SITES = [s_ for s_ in _args.sites if s_ in SITES]
else:
    SITES = [s_ for s_ in SITES if s_ not in EXCLUDE_SITES]
CLIF_SITES = [s_ for s_ in SITES if s_ not in MIMIC_SITES]
if VERSION == "clif":
    SITES = CLIF_SITES                                            # (a) no MIMIC at all
else:
    SITES = CLIF_SITES + [m for m in MIMIC_SITES if m in SITES]   # (b) CLIF + MIMIC-all + MIMIC-anchoryears
# Figures coloured by group (NEE bin / drug), not site:
#   (a) CLIF sites pooled, one figure
#   (b) one figure per MIMIC site; each CLIF site individually in light grey behind (no pooling)
if VERSION == "clif":
    _POOL_RUNS = [(CLIF_SITES, [], "")]
else:
    _POOL_RUNS = [([m], CLIF_SITES, f"_{m}") for m in MIMIC_SITES if m in SITES]
print(f"Cohort: {COHORT}   Version: {VERSION}   Sites: {SITES}")

if not SITES:
    raise SystemExit("No epi_analysis folders found. Run 04_epi_analysis.py per site first.")

# ── colors / styles — load LOGO_PALETTE from config, fall back to defaults ─────
def _load_logo_palette():
    import importlib.util as _ilu
    cfg = BASE_DIR / "config" / "config.py"
    if not cfg.exists():
        return {}
    spec = _ilu.spec_from_file_location("clif_site_config", cfg)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "LOGO_PALETTE", {})

_LOGO_PALETTE  = _load_logo_palette()
_FALLBACK_COLORS = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f"]
_SITE_LS         = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
if VERSION == "clif":
    SITE_COLOR = {
        s: _LOGO_PALETTE.get(s, _FALLBACK_COLORS[i % len(_FALLBACK_COLORS)])
        for i, s in enumerate(SITES)
    }
else:       # (b) CLIF light grey, MIMIC-all grey, MIMIC-anchoryears black
    SITE_COLOR = {s: "#d3d3d3" for s in SITES}
    SITE_COLOR.update({"MIMIC-all": "#808080", "MIMIC-anchoryears": "#000000"})
SITE_LS = {s: _SITE_LS[i % len(_SITE_LS)] for i, s in enumerate(SITES)}
SITE_LS.update({m: "-" for m in MIMIC_SITES})
print(f"Site colors: { {s: SITE_COLOR[s] for s in SITES} }")

PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
           "#59a14f", "#edc948", "#b07aa1"]

NEE_BIN_ORDER = ["<0.1", "0.1–0.2", "0.2–0.3", "0.3–0.5",
                 "0.5–0.7", "0.7–1.0", ">1.0"]


def epi_dir(site):
    return _epi_analysis_dir(BASE_DIR / "output" / f"upload_to_box_{site}")


# Aggregates whose values are the clinical state in the HOUR BEFORE vasopressin starts (04's *_at_init).
# A site that still uses the old definition (initiation hour itself) has no definitions.json and is left out of
# these figures instead of being mixed in.
SNAPSHOT_FILES = {"init_features_by_quartile.csv", "init_features_by_nee_bin.csv",
                  "tod_init_features_binned.csv", "tod_init_features_lowess.csv",
                  "log_nee_at_init_lm.csv", "log_nee_at_init_lm_std.csv"}
_snap_warned: set = set()


def _has_snapshot(site) -> bool:
    mk = epi_dir(site).parent / "definitions.json"
    try:
        return mk.exists() and json.loads(mk.read_text(encoding="utf-8")).get("initiation_snapshot") == "hour_before_initiation"
    except Exception:
        return False


def load(site, fname):
    if fname in SNAPSHOT_FILES and not _has_snapshot(site):
        if site not in _snap_warned:
            _snap_warned.add(site)
            print(f"  NOTE: {site} uses the old 'at the initiation hour' definition - excluded from before-initiation figures "
                  "(rerun its 02 / 04)")
        return None
    p = epi_dir(site) / fname
    return pd.read_csv(p, encoding="utf-8") if p.exists() else None


def _pool_step_curves_multi(dfs_dict, time_col, val_cols, weight_col, val_before):
    """Like _pool_step_curves but pools several value columns (e.g. the KM
    estimate plus its lower/upper 95% CI bound) onto the *same* pooled time
    grid in one pass, so the shaded CI band lines up exactly with the step
    line drawn from the same DataFrame.

    val_before: dict {col: value-to-use-before-that-site's-first-timepoint}.
    """
    frames = []
    for df in dfs_dict.values():
        if df is None or len(df) == 0 or weight_col not in df.columns:
            continue
        n = float(df[weight_col].iloc[0])
        frames.append((n, df[[time_col] + val_cols].sort_values(time_col)))

    if not frames:
        return None

    all_t   = np.array(sorted({t for _, d in frames for t in d[time_col]}))
    total_n = sum(n for n, _ in frames)
    out = {c: np.zeros(len(all_t)) for c in val_cols}

    for n, d in frames:
        t_arr = d[time_col].values
        idx   = np.searchsorted(t_arr, all_t, side="right") - 1
        for c in val_cols:
            v_arr = d[c].values
            out[c] += n * np.where(idx >= 0, v_arr[idx], val_before[c])

    for c in val_cols:
        out[c] /= total_n
    result = {time_col: all_t, "n_pooled": total_n}
    result.update(out)
    return pd.DataFrame(result)


def _pool_at_risk(dfs_dict, time_col, nar_col, total_col, query_times):
    """Pooled 'No. at risk' at each query time: sum every site's own at-risk
    count (already an aggregate, never patient-level) at that time, using
    each site's own total N before its first observed timepoint."""
    counts = []
    for t in query_times:
        total, any_site = 0.0, False
        for df in dfs_dict.values():
            if df is None or len(df) == 0:
                continue
            any_site = True
            d = df.sort_values(time_col)
            n_tot = float(d[total_col].iloc[0])
            sub = d[d[time_col] <= t]
            total += float(sub[nar_col].iloc[-1]) if len(sub) else n_tot
        counts.append(int(round(total)) if any_site else None)
    return counts


def plot_km_grouped(dfs_by_site, group_col, group_order, group_colors, group_labels,
                     time_col, val_col, ci_lo_col, ci_hi_col, nar_col, total_col,
                     val_before, xlabel, ylabel, title, out_path,
                     legend_title=None, n_events_col=None, pct_axis=True, n_risk_ticks=6,
                     bg_csv=None):
    """Pooled KM-style step curve (survival or CIF) per group, each with a
    shaded 95% CI band, plus a 'No. at risk' table below the x-axis — the
    standard published KM-plot layout (point estimate + CI + risk table)."""
    valid_sites = [s for s, d in dfs_by_site.items() if d is not None]
    if not valid_sites:
        return None

    def _group_subset(grp):
        return {s: dfs_by_site[s][dfs_by_site[s][group_col] == grp]
                for s in valid_sites if len(dfs_by_site[s][dfs_by_site[s][group_col] == grp])}

    pooled_by_group, n_by_group, events_by_group = {}, {}, {}
    for grp in group_order:
        sub = _group_subset(grp)
        if not sub:
            continue
        pooled = _pool_step_curves_multi(
            sub, time_col, [val_col, ci_lo_col, ci_hi_col], total_col,
            val_before={val_col: val_before, ci_lo_col: val_before, ci_hi_col: val_before},
        )
        if pooled is None:
            continue
        pooled_by_group[grp] = pooled
        n_by_group[grp] = int(pooled["n_pooled"].iloc[0])
        if n_events_col:
            events_by_group[grp] = sum(
                int(sub[s][n_events_col].iloc[0]) for s in sub if n_events_col in sub[s].columns
            )

    if not pooled_by_group:
        return None

    groups_present = [g for g in group_order if g in pooled_by_group]
    max_t = max(p[time_col].max() for p in pooled_by_group.values())
    n_ticks = max(2, min(n_risk_ticks, int(max_t // 6) + 1))
    tick_times = np.unique(np.round(np.linspace(0, max_t, n_ticks) / 6) * 6)

    risk_counts = {grp: _pool_at_risk(_group_subset(grp), time_col, nar_col, total_col, tick_times)
                   for grp in groups_present}

    fig, (ax, ax_risk) = plt.subplots(
        2, 1, figsize=(10, 6.5 + 0.3 * len(groups_present)),
        gridspec_kw={"height_ratios": [4, 0.9 + 0.4 * len(groups_present)], "hspace": 0.12},
    )

    if bg_csv:      # CLIF sites individually (not pooled) in light grey behind the MIMIC curves
        for _bs in BG_SITES:
            _bd = load(_bs, bg_csv)
            if _bd is None:
                continue
            for grp in groups_present:
                _g = _bd[_bd[group_col] == grp].sort_values(time_col)
                if len(_g):
                    ax.step(_g[time_col], _g[val_col], where="post", color="#d3d3d3",
                            linewidth=1.0, zorder=1)
    for grp in groups_present:
        p = pooled_by_group[grp]
        c = group_colors[grp]
        lbl = group_labels.get(grp, str(grp))
        n = n_by_group[grp]
        lbl_full = f"{lbl}  (n={n:,}"
        lbl_full += f", {events_by_group[grp]:,} events)" if grp in events_by_group else ")"
        ax.step(p[time_col], p[val_col], where="post", color=c, linewidth=2.2, label=lbl_full)
        ax.fill_between(p[time_col], p[ci_lo_col], p[ci_hi_col], step="post",
                         color=c, alpha=0.15, linewidth=0)

    ax.set_xlim(0, max_t)
    if pct_axis:
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=12)
    ax.legend(title=legend_title, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    ax.grid(axis="y", alpha=0.2)
    ax.set_xticks(tick_times)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel(xlabel, fontsize=12)

    ax_risk.patch.set_visible(False)
    ax_risk.set_xlim(ax.get_xlim())
    ax_risk.set_ylim(-0.6, len(groups_present) + 0.4)
    label_x = -0.16  # axes-fraction offset (left of t=0), clear of the first risk count
    for gi, grp in enumerate(groups_present):
        y = len(groups_present) - 1 - gi
        ax_risk.text(label_x, y, group_labels.get(grp, str(grp)), transform=ax_risk.get_yaxis_transform(),
                     ha="right", va="center", fontsize=8.5, color=group_colors[grp],
                     fontweight="bold", clip_on=False)
        for t, cnt in zip(tick_times, risk_counts[grp]):
            if cnt is not None:
                ax_risk.text(t, y, f"{cnt:,}", ha="center", va="center", fontsize=8.5)
    ax_risk.set_yticks([])
    for spine in ax_risk.spines.values():
        spine.set_visible(False)
    ax_risk.set_xticks(tick_times)
    ax_risk.tick_params(axis="x", labelbottom=False, bottom=False)
    ax_risk.text(label_x, len(groups_present) + 0.1, "No. at risk", transform=ax_risk.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=9, style="italic", color="#555", clip_on=False)

    fig.tight_layout()
    fig.subplots_adjust(left=0.24)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ── data availability report ───────────────────────────────────────────────────
CSV_FILES = [
    "km_cif_by_nee_bin.csv",
    "km_survival_by_nee_bin.csv",
    "km_survival_ever_never_vaso.csv",
    "nee_proportion_on_vaso.csv",
    "nee_vaso_state_hours.csv",
    "feature_dist_nee_vaso.csv",
    "time_to_vaso_hist.csv",
    "wait_time_histograms.csv",
    "tod_init_features_binned.csv",
    "tod_init_features_lowess.csv",
    "init_features_by_quartile.csv",
    "init_features_by_nee_bin.csv",
    "log_nee_at_init_lm.csv",
]

print("\n── Data availability ─────────────────────────────────────────────────")
print(f"{'File':<42}" + "".join(f"  {s:>8}" for s in SITES))
missing = {}
for fname in CSV_FILES:
    row = f"{fname:<42}"
    for site in SITES:
        p = epi_dir(site) / fname
        if p.exists():
            df = pd.read_csv(p)
            row += f"  {len(df):>8,}"
        else:
            row += f"  {'MISSING':>8}"
            missing.setdefault(fname, []).append(site)
    print(row)
if missing:
    print("\nMissing files:")
    for f, sites in missing.items():
        print(f"  {f}: {', '.join(sites)}")
else:
    print("\nAll files present for all sites.")
print()


for POOL_SITES, BG_SITES, TAG in _POOL_RUNS:
    # =============================================================================
    # Figure 1: KM survival — by hospital vasopressin-use category
    # =============================================================================
    # Replaces the ever/never vasopressin stratification, which suffered from
    # immortal time bias: patients receiving vasopressin at hour t cannot die
    # before hour t, artefactually improving early survival in the "ever" group.
    #
    # Hospital vaso category is a fixed baseline trait (% of that hospital's
    # patients who receive vasopressin within the first 4 hours of NE start),
    # assigned before follow-up begins.
    #   early_vaso_hospital   : >50 % vaso ≤ 4 h
    #   typical_vaso_hospital : 10–50 % vaso ≤ 4 h
    #   rare_vaso_hospital    : <10 % vaso ≤ 4 h
    print("Figure 1: KM survival by hospital vasopressin-use category (pooled)...")

    _HOSP_CAT_ORDER = ["early_vaso_hospital", "typical_vaso_hospital", "rare_vaso_hospital"]
    _GROUP_COLOR = {
        "early_vaso_hospital":   PALETTE[2],
        "typical_vaso_hospital": PALETTE[1],
        "rare_vaso_hospital":    PALETTE[0],
    }
    _GROUP_LABEL = {
        "early_vaso_hospital":   ">50 % vaso ≤ 4 h (early-vaso hospital)",
        "typical_vaso_hospital": "10–50 % vaso ≤ 4 h (typical hospital)",
        "rare_vaso_hospital":    "<10 % vaso ≤ 4 h (rare-vaso hospital)",
    }

    dfs1 = {s: load(s, "km_survival_ever_never_vaso.csv") for s in POOL_SITES}
    _valid_sites1 = [s for s, d in dfs1.items() if d is not None]
    if _valid_sites1:
        out1 = plot_km_grouped(
            dfs1, group_col="group", group_order=_HOSP_CAT_ORDER,
            group_colors=_GROUP_COLOR, group_labels=_GROUP_LABEL,
            time_col="time_hour", val_col="km_survival", ci_lo_col="ci_lo", ci_hi_col="ci_hi",
            nar_col="n_at_risk", total_col="n_total", val_before=1.0,
            xlabel="Hours from NE start", ylabel="Survival probability",
            title=f"{_PFX}: Kaplan–Meier survival by hospital vasopressin-use category\n"
                  f"({len(_valid_sites1)} sites: {', '.join(_valid_sites1)})",
            out_path=OUT_DIR / f"ms_km_ever_never_vaso{TAG}.png",
            legend_title="Hospital vaso category",
            bg_csv="km_survival_ever_never_vaso.csv",
        )
        if out1:
            print("  Saved ms_km_ever_never_vaso.png")


    # =============================================================================
    # Figure 2: KM survival by NEE dose bin
    # =============================================================================
    print("Figure 2: KM survival by NEE dose bin (pooled)...")

    _NEE_BIN_COLOR = {b: PALETTE[i % len(PALETTE)] for i, b in enumerate(NEE_BIN_ORDER)}
    _NEE_BIN_LABEL = {b: f"{b} μg/kg/min" for b in NEE_BIN_ORDER}

    dfs2 = {s: load(s, "km_survival_by_nee_bin.csv") for s in POOL_SITES}
    _valid_sites2 = [s for s, d in dfs2.items() if d is not None]
    if _valid_sites2:
        out2 = plot_km_grouped(
            dfs2, group_col="nee_bin", group_order=NEE_BIN_ORDER,
            group_colors=_NEE_BIN_COLOR, group_labels=_NEE_BIN_LABEL,
            time_col="time_hour", val_col="km_survival", ci_lo_col="ci_lo", ci_hi_col="ci_hi",
            nar_col="n_at_risk", total_col="n_total", val_before=1.0,
            xlabel="Hours from NE start", ylabel="Survival probability",
            title=f"{_PFX}: Kaplan–Meier survival by NEE dose at t=0 (NE start)\n"
                  f"({len(_valid_sites2)} sites: {', '.join(_valid_sites2)})",
            out_path=OUT_DIR / f"ms_km_survival_by_nee_bin{TAG}.png",
            legend_title="NEE dose at t=0 (mcg/kg/min)",
            bg_csv="km_survival_by_nee_bin.csv",
        )
        if out2:
            print("  Saved ms_km_survival_by_nee_bin.png")


    # =============================================================================
    # Figure 3: Cumulative incidence of vasopressin initiation by NEE bin
    # =============================================================================
    print("Figure 3: CIF of vasopressin initiation by NEE bin (pooled)...")

    dfs3 = {s: load(s, "km_cif_by_nee_bin.csv") for s in POOL_SITES}
    _valid_sites3 = [s for s, d in dfs3.items() if d is not None]
    if _valid_sites3:
        out3 = plot_km_grouped(
            dfs3, group_col="nee_bin", group_order=NEE_BIN_ORDER,
            group_colors=_NEE_BIN_COLOR, group_labels=_NEE_BIN_LABEL,
            time_col="time_hour", val_col="cif", ci_lo_col="ci_lo", ci_hi_col="ci_hi",
            nar_col="n_at_risk", total_col="n_total", val_before=0.0,
            xlabel="Hours from trajectory start", ylabel="Cumulative proportion started on vasopressin",
            title=f"{_PFX}: Cumulative incidence of vasopressin initiation by NEE bin\n"
                  f"({len(_valid_sites3)} sites: {', '.join(_valid_sites3)})",
            out_path=OUT_DIR / f"ms_cif_by_nee_bin{TAG}.png",
            legend_title="Pre-vaso max NEE bin", n_events_col="n_events", pct_axis=True,
            bg_csv="km_cif_by_nee_bin.csv",
        )
        if out3:
            print("  Saved ms_cif_by_nee_bin.png")


# =============================================================================
# Figure 4: Proportion on vasopressin by NEE dose
# =============================================================================
print("Figure 4: Proportion on vasopressin by NEE dose...")

dfs4 = {s: load(s, "nee_proportion_on_vaso.csv") for s in SITES}
if any(v is not None for v in dfs4.values()):
    fig, ax = plt.subplots(figsize=(11, 5))

    for site, df in dfs4.items():
        if df is None:
            continue
        df = df.sort_values("nee_bin_mid")
        c  = SITE_COLOR[site]
        ls = SITE_LS[site]
        ax.errorbar(
            df["nee_bin_mid"], df["prop"],
            yerr=[np.maximum(df["prop"] - df["ci_lo"], 0),
                  np.maximum(df["ci_hi"] - df["prop"], 0)],
            fmt="o", color=c, ecolor=c, capsize=3, markersize=5,
            linestyle=ls, linewidth=1.8, label=site,
        )

    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_xlabel("NEE dose bin midpoint (μg/kg/min)", fontsize=11)
    ax.set_ylabel("Proportion of patient-hours on vasopressin", fontsize=11)
    ax.set_title("Multi-site: Proportion on vasopressin by NEE dose (Wilson 95% CI)", fontsize=12)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_nee_proportion_on_vaso.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_nee_proportion_on_vaso.png")


# =============================================================================
# Figure 5: Vasopressin state hours by NEE dose (stacked)
# =============================================================================
print("Figure 5: Vasopressin state by NEE dose...")

dfs5 = {s: load(s, "nee_vaso_state_hours.csv") for s in SITES}
valid5 = {s: df for s, df in dfs5.items() if df is not None}
if valid5:
    n_sites = len(valid5)
    fig, axes = plt.subplots(1, n_sites, figsize=(11 * n_sites, 5), sharey=True)
    if n_sites == 1:
        axes = [axes]

    for ax, (site, df) in zip(axes, valid5.items()):
        df = df.sort_values("nee_bin_mid")
        _w = 0.09
        ax.bar(df["nee_bin_mid"], df["prop_never_on"],
               width=_w, color="lightgrey", label="Never on vaso", align="center")
        ax.bar(df["nee_bin_mid"], df["prop_on_vaso"],
               bottom=df["prop_never_on"],
               width=_w, color=PALETTE[0], label="On vasopressin", align="center")
        ax.bar(df["nee_bin_mid"], df["prop_came_off"],
               bottom=df["prop_never_on"] + df["prop_on_vaso"],
               width=_w, color=PALETTE[2], label="Was on vaso, came off", align="center")
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_xlabel("NEE dose bin midpoint (μg/kg/min)", fontsize=11)
        ax.set_ylabel("Proportion of patient-hours", fontsize=11)
        ax.set_title(f"{site}", fontsize=12)
        ax.legend(fontsize=9)

    fig.suptitle("Multi-site: Patient-hours by NEE dose and vasopressin state",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_nee_vaso_state.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_nee_vaso_state.png")


# =============================================================================
# Figure 6: Time to vasopressin initiation (normalized histograms)
# =============================================================================
print("Figure 6: Time to vasopressin initiation...")

dfs6 = {s: load(s, "time_to_vaso_hist.csv") for s in SITES}
if any(v is not None for v in dfs6.values()):
    fig, ax = plt.subplots(figsize=(11, 5))

    for site, df in dfs6.items():
        if df is None:
            continue
        df = df.sort_values("bin_left_hour")
        total = df["count"].sum()
        if total == 0:
            continue
        midpoints = (df["bin_left_hour"] + df["bin_right_hour"]) / 2
        density   = df["count"] / total
        med       = df["median_hours"].iloc[0]
        p75       = df["p75_hours"].iloc[0]
        c  = SITE_COLOR[site]
        ls = SITE_LS[site]
        ax.step(df["bin_left_hour"], density, where="post",
                color=c, linestyle=ls, linewidth=2.0,
                label=f"{site}  (median={med:.0f}h, p75={p75:.0f}h)")
        ax.axvline(med, color=c, linestyle=":", linewidth=1.5, alpha=0.7)

    ax.set_xlim(0, 120)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Hour of first vasopressin administration", fontsize=11)
    ax.set_ylabel("Proportion of patients (per 2-hour bin)", fontsize=11)
    ax.set_title("Multi-site: When is vasopressin started? (normalized distributions)",
                 fontsize=12)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_time_to_vaso.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_time_to_vaso.png")


# ── Cohort-aware CSV loaders ──────────────────────────────────────────────────
def _epi_dir_cohort(site: str, cohort: str) -> Path:
    # Window-tagged: 'sepsis3' under --window main, 'sepsis3_allyears' under --window all.
    # The flat-layout fallback is only reachable in the main window; an _allyears tree that
    # does not exist must not silently fall back to the windowed aggregates.
    cohort_dir = (BASE_DIR / "output" / f"upload_to_box_{site}"
                  / _av.cohort_dir_name(cohort, WINDOW) / "epi_analysis")
    if cohort_dir.is_dir():
        return cohort_dir
    return cohort_dir if WINDOW != "main" else epi_dir(site)


def _load_cohort(site: str, cohort: str, fname: str):
    p = _epi_dir_cohort(site, cohort) / fname
    return pd.read_csv(p, encoding="utf-8") if p.exists() else None


# ── Infection-relative timing: NE start and vaso start for no-prior-vaso vs prior-vaso ──
print("Infection-relative timing plot...")
_TIMING_GRP_LABELS = {
    "no_prior_vaso": "No prior vasopressin (vaso_before_traj = 0)",
    "prior_vaso":    "Prior vasopressin in 24 h before NE start (vaso_before_traj = 1)",
}
for _cl, _label in [(COHORT, _COHORT_LABELS[COHORT])]:
    _tdfs = {s: _load_cohort(s, _cl, "timing_infection_hist.csv") for s in SITES}
    if not any(v is not None for v in _tdfs.values()):
        print(f"  Skipped infection timing ({_cl}): timing_infection_hist.csv not found")
        continue

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for ax, grp in zip(axes, ["no_prior_vaso", "prior_vaso"]):
        ax.axvline(0, color="black", linestyle="--", linewidth=1.5, alpha=0.7,
                   label="Infection onset (x = 0)")
        for site, df in _tdfs.items():
            if df is None:
                continue
            df_grp = df[df["group"] == grp]
            if df_grp.empty:
                continue
            color = SITE_COLOR[site]
            _r, _g, _b = mcolors.to_rgb(color)
            light_color = (_r * 0.55 + 0.45, _g * 0.55 + 0.45, _b * 0.55 + 0.45)

            ne = df_grp[df_grp["event"] == "ne_start"].sort_values("bin_left_hour")
            n_total = int(ne["n_patients"].iloc[0]) if len(ne) else 0
            if len(ne) > 0 and n_total > 0:
                ax.step(ne["bin_left_hour"], ne["count"] / n_total, where="post",
                        color=color, linestyle="-", linewidth=2.0,
                        label=f"{site} — NE start")

            vaso = df_grp[df_grp["event"] == "vaso_start"].sort_values("bin_left_hour")
            if len(vaso) > 0 and n_total > 0:
                ax.step(vaso["bin_left_hour"], vaso["count"] / n_total, where="post",
                        color=light_color, linestyle="--", linewidth=1.8,
                        label=f"{site} — Vasopressin start")

        ax.set_ylabel("Proportion of patients (per 2-hour bin)", fontsize=10)
        ax.set_title(_TIMING_GRP_LABELS[grp], fontsize=11, fontweight="bold")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.85)

    axes[1].set_xlabel("Hours relative to suspected infection onset (x = 0)", fontsize=11)
    fig.suptitle(
        f"Timing of NE Start and Vasopressin Start Relative to Suspected Infection — {_label}",
        fontsize=12,
    )
    fig.tight_layout()
    _out = OUT_DIR / f"ms_infection_timing_{_cl}.png"
    fig.savefig(_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {_out.name}")


# =============================================================================
# Figure 7: Wait time before vasopressin (4 metrics)
# =============================================================================
print("Figure 7: Wait time distributions...")

dfs7 = {s: load(s, "wait_time_histograms.csv") for s in SITES}
_WAIT_METRICS = [
    ("hrs_nee_gt025",  "Hours NEE > 0.25 μg/kg/min"),
    ("hrs_lac_gt2",    "Hours lactate > 2 mmol/L"),
    ("hrs_map_lt65",   "Hours MAP < 65 mmHg"),
    ("sofa_rising_6h", "Hours rising SOFA in final 6h"),
]

if any(v is not None for v in dfs7.values()):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    for ax, (metric, label) in zip(axes, _WAIT_METRICS):
        for site, df in dfs7.items():
            if df is None:
                continue
            sub = df[df["metric"] == metric].sort_values("hours")
            if len(sub) == 0:
                continue
            total = sub["count"].sum()
            if total == 0:
                continue
            _med_col = "median" if "median" in sub.columns else "median_hours"
            med = sub[_med_col].iloc[0]
            c  = SITE_COLOR[site]
            ls = SITE_LS[site]
            ax.step(sub["hours"], sub["count"] / total,
                    where="post", color=c, linestyle=ls, linewidth=2.0,
                    label=f"{site}  (median={med:.0f}h)")
            ax.axvline(med, color=c, linestyle=":", linewidth=1.2, alpha=0.7)

        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Proportion of patients", fontsize=10)
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=9)

    fig.suptitle("Multi-site: How long did clinicians wait before starting vasopressin?",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_wait_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_wait_time.png")


# =============================================================================
# Figure 8: Feature distributions by NEE bin × vaso status (median + IQR)
# =============================================================================
print("Figure 8: Feature distributions by NEE bin × vaso status...")

dfs8 = {s: load(s, "feature_dist_nee_vaso.csv") for s in SITES}
_BOX_FEATURES = [
    ("age",               "Age (years)"),
    ("weight",            "Weight (kg)"),
    ("sepsis_onset_sofa", "SOFA at sepsis onset"),
    ("initial_lactate",   "Initial lactate (mmol/L)"),
    ("mean_mbp",          "Mean MAP (mmHg)"),
    ("mean_sofa",         "Mean SOFA"),
    ("max_lactate",       "Max lactate (mmol/L)"),
]
_STATUS_COLOR  = {"never_vaso": PALETTE[0], "ever_vaso": PALETTE[2]}
_STATUS_LABEL  = {"never_vaso": "Never vaso", "ever_vaso": "Ever vaso"}

if any(v is not None for v in dfs8.values()):
    NCOLS8 = 2
    NROWS8 = (len(_BOX_FEATURES) + NCOLS8 - 1) // NCOLS8
    fig, axes = plt.subplots(NROWS8, NCOLS8, figsize=(14, 4.5 * NROWS8))
    axes = np.array(axes).flatten()

    for ax_idx, (col, label) in enumerate(_BOX_FEATURES):
        ax = axes[ax_idx]

        x_offsets = {
            ("never_vaso", SITES[0]):  -0.15 if len(SITES) > 1 else -0.07,
            ("ever_vaso",  SITES[0]):   0.07 if len(SITES) > 1 else  0.07,
            ("never_vaso", SITES[1] if len(SITES) > 1 else SITES[0]): -0.07,
            ("ever_vaso",  SITES[1] if len(SITES) > 1 else SITES[0]):  0.15,
        }

        for x_i, nee_bin in enumerate(NEE_BIN_ORDER):
            for status in ["never_vaso", "ever_vaso"]:
                for site, df in dfs8.items():
                    if df is None:
                        continue
                    row = df[(df["feature"] == col) & (df["nee_bin"] == nee_bin)
                             & (df["vaso_status"] == status)]
                    if len(row) == 0:
                        continue
                    row = row.iloc[0]
                    offset = 0.0
                    if len(SITES) > 1:
                        s_idx = SITES.index(site)
                        offset = -0.15 + 0.30 * s_idx + (-0.07 if status == "never_vaso" else 0.07)
                    else:
                        offset = -0.07 if status == "never_vaso" else 0.07

                    xpos = x_i + offset
                    c    = _STATUS_COLOR[status]
                    ls   = SITE_LS[site]
                    ax.errorbar(xpos, row["median"],
                                yerr=[[row["median"] - row["q1"]],
                                      [row["q3"] - row["median"]]],
                                fmt="o", color=c, ecolor=c, capsize=4,
                                markersize=6, alpha=0.85,
                                markerfacecolor=c if site == SITES[0] else "white",
                                markeredgewidth=1.5)

        ax.set_xticks(range(len(NEE_BIN_ORDER)))
        ax.set_xticklabels(NEE_BIN_ORDER, rotation=30, ha="right", fontsize=8)
        ax.set_xlabel("Pre-vaso max NEE bin (μg/kg/min)", fontsize=9)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(label, fontsize=10)

    for idx in range(len(_BOX_FEATURES), len(axes)):
        axes[idx].set_visible(False)

    # shared legend
    legend_elems = []
    for status in ["never_vaso", "ever_vaso"]:
        legend_elems.append(
            mlines.Line2D([], [], color=_STATUS_COLOR[status], marker="o",
                          linestyle="None", markersize=8,
                          label=_STATUS_LABEL[status] + " (filled=site1, open=site2)"))
    for site in SITES:
        legend_elems.append(
            mlines.Line2D([], [], color="grey", marker="o",
                          markerfacecolor="grey" if site == SITES[0] else "white",
                          markeredgewidth=1.5, linestyle="None",
                          markersize=8, label=site))
    axes[0].legend(handles=legend_elems, fontsize=8, loc="upper right")

    fig.suptitle("Multi-site: Feature distributions by NEE bin × vasopressin status\n"
                 "(median ± IQR;  filled marker = first site,  open = second site)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_feature_dist_nee_vaso.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_feature_dist_nee_vaso.png")


# =============================================================================
# Figure 9: Initiation features by NEE quartile
# =============================================================================
print("Figure 9: Initiation features by NEE quartile...")

dfs9 = {s: load(s, "init_features_by_quartile.csv") for s in SITES}

# Extract Q number from quartile_label (e.g. "Q1  ≤0.42" → "Q1")
def _qnum(label):
    m = re.match(r"(Q\d)", str(label))
    return m.group(1) if m else str(label)

_INIT_FEATURES = [
    ("ne_at_init",          "NE before initiation (μg/kg/min)"),
    ("nee_at_init",         "NEE before initiation (μg/kg/min)"),
    ("mbp_at_init",         "MAP before initiation (mmHg)"),
    ("sofa_at_init",        "SOFA before initiation"),
    ("lac_at_init",         "Lactate before initiation (mmol/L)"),
    ("creatinine_at_init",  "Creatinine before initiation (mg/dL)"),
    ("bun_at_init",         "BUN before initiation (mg/dL)"),
    ("fluids_at_init",      "Fluids before initiation (mL/hr)"),
    ("ventil_at_init",      "Ventilated before initiation"),
    ("rrt_at_init",         "On RRT before initiation"),
    ("steroid_at_init",     "On steroid before initiation"),
]

if any(v is not None for v in dfs9.values()):
    NCOLS9 = 3
    NROWS9 = (len(_INIT_FEATURES) + NCOLS9 - 1) // NCOLS9
    fig, axes = plt.subplots(NROWS9, NCOLS9, figsize=(5.5 * NCOLS9, 4.5 * NROWS9))
    axes = np.array(axes).flatten()

    _Q_ORDER = ["Q1", "Q2", "Q3", "Q4"]
    _Q_X     = {q: i for i, q in enumerate(_Q_ORDER)}
    _BINARY_COLS9 = {"ventil_at_init", "rrt_at_init", "steroid_at_init"}

    for ax_idx, (col, label) in enumerate(_INIT_FEATURES):
        ax = axes[ax_idx]
        is_binary = col in _BINARY_COLS9
        for site, df in dfs9.items():
            if df is None:
                continue
            sub = df[df["feature"] == col].copy()
            if len(sub) == 0:
                continue
            sub["q"] = sub["quartile_label"].apply(_qnum)
            sub = sub[sub["q"].isin(_Q_ORDER)].sort_values("q")
            xs = [_Q_X[q] for q in sub["q"] if q in _Q_X]
            if len(xs) == 0:
                continue
            c  = SITE_COLOR[site]
            ls = SITE_LS[site]
            if is_binary:
                centers = sub.loc[sub["q"].isin(_Q_ORDER), "mean"].values
                lows    = sub.loc[sub["q"].isin(_Q_ORDER), "ci_lo_mean"].values
                highs   = sub.loc[sub["q"].isin(_Q_ORDER), "ci_hi_mean"].values
            else:
                centers = sub.loc[sub["q"].isin(_Q_ORDER), "median"].values
                lows    = sub.loc[sub["q"].isin(_Q_ORDER), "q1"].values
                highs   = sub.loc[sub["q"].isin(_Q_ORDER), "q3"].values
            ax.plot(xs, centers, "o-", color=c, linestyle=ls, linewidth=2, markersize=7,
                    label=site)
            ax.fill_between(xs, lows, highs, alpha=0.15, color=c)

        ax.set_xticks(range(len(_Q_ORDER)))
        ax.set_xticklabels(_Q_ORDER, fontsize=9)
        ax.set_xlabel("NEE-at-initiation quartile\n(Q1=lowest, Q4=highest)", fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=8)
        if is_binary:
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda y, _: f"{y:.0%}")
            )

    for idx in range(len(_INIT_FEATURES), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Multi-site: Initiation features by NEE-at-initiation quartile\n"
        "continuous: median (IQR ribbon)  |  binary: mean (Wilson 95% CI ribbon)\n"
        "(Q1 = started vaso at lowest NE dose)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_init_features_by_quartile.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_init_features_by_quartile.png")


# =============================================================================
# Figure 10: Initiation features by NEE bin before initiation
# =============================================================================
print("Figure 10: Initiation features by NEE bin before initiation...")

dfs10 = {s: load(s, "init_features_by_nee_bin.csv") for s in SITES}

if any(v is not None for v in dfs10.values()):
    NCOLS10 = 3
    NROWS10 = (len(_INIT_FEATURES) + NCOLS10 - 1) // NCOLS10
    fig, axes = plt.subplots(NROWS10, NCOLS10, figsize=(5.5 * NCOLS10, 4.5 * NROWS10))
    axes = np.array(axes).flatten()

    _BIN_X = {b: i for i, b in enumerate(NEE_BIN_ORDER)}
    _BINARY_COLS10 = {"ventil_at_init", "rrt_at_init", "steroid_at_init"}

    for ax_idx, (col, label) in enumerate(_INIT_FEATURES):
        ax = axes[ax_idx]
        is_binary = col in _BINARY_COLS10
        for site, df in dfs10.items():
            if df is None:
                continue
            sub = df[df["feature"] == col].copy()
            if len(sub) == 0:
                continue
            sub = sub[sub["nee_bin"].isin(NEE_BIN_ORDER)].copy()
            sub["x"] = sub["nee_bin"].map(_BIN_X)
            sub = sub.dropna(subset=["x"]).sort_values("x")
            if len(sub) == 0:
                continue
            c  = SITE_COLOR[site]
            ls = SITE_LS[site]
            if is_binary:
                ax.plot(sub["x"], sub["mean"], "o-", color=c, linestyle=ls,
                        linewidth=2, markersize=7, label=site)
                ax.fill_between(sub["x"], sub["ci_lo_mean"], sub["ci_hi_mean"],
                                alpha=0.15, color=c)
            else:
                ax.plot(sub["x"], sub["median"], "o-", color=c, linestyle=ls,
                        linewidth=2, markersize=7, label=site)
                ax.fill_between(sub["x"], sub["q1"], sub["q3"], alpha=0.15, color=c)

        ax.set_xticks(range(len(NEE_BIN_ORDER)))
        ax.set_xticklabels(NEE_BIN_ORDER, rotation=35, ha="right", fontsize=8)
        ax.set_xlabel("NEE bin before initiation (μg/kg/min)", fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(label, fontsize=10)
        ax.legend(fontsize=8)
        if is_binary:
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda y, _: f"{y:.0%}")
            )

    for idx in range(len(_INIT_FEATURES), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Multi-site: Initiation features by NEE dose bin at vasopressin start\n"
        "continuous: median (IQR ribbon)  |  binary: mean (Wilson 95% CI ribbon)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_init_features_by_nee_bin.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_init_features_by_nee_bin.png")


# =============================================================================
# Figure 11: Time-of-day LOWESS for key initiation features
# =============================================================================
print("Figure 11: Time-of-day LOWESS for initiation features...")

dfs11 = {s: load(s, "tod_init_features_lowess.csv") for s in SITES}

_TOD_KEY_FEATURES = [
    ("ne_at_init",    "NE before initiation (μg/kg/min)"),
    ("nee_at_init",   "NEE before initiation (μg/kg/min)"),
    ("mbp_at_init",   "MAP before initiation (mmHg)"),
    ("sofa_at_init",  "SOFA before initiation"),
    ("lac_at_init",   "Lactate before initiation (mmol/L)"),
    ("ventil_at_init","Ventilated before initiation"),
]

if any(v is not None for v in dfs11.values()):
    NCOLS11 = 3
    NROWS11 = (len(_TOD_KEY_FEATURES) + NCOLS11 - 1) // NCOLS11
    fig, axes = plt.subplots(NROWS11, NCOLS11, figsize=(5.5 * NCOLS11, 4.5 * NROWS11))
    axes = np.array(axes).flatten()

    for ax_idx, (col, label) in enumerate(_TOD_KEY_FEATURES):
        ax = axes[ax_idx]
        any_plotted = False
        for site, df in dfs11.items():
            if df is None:
                continue
            sub = df[df["feature"] == col].sort_values("clock_hour")
            if len(sub) < 5:
                continue
            c  = SITE_COLOR[site]
            ls = SITE_LS[site]
            ax.plot(sub["clock_hour"], sub["lowess_y"],
                    color=c, linestyle=ls, linewidth=2.2, label=site)
            any_plotted = True

        ax.set_xlim(-0.5, 23.5)
        ax.set_xticks([0, 6, 12, 18])
        ax.set_xticklabels(["0\n(midnight)", "6", "12\n(noon)", "18"], fontsize=7)
        ax.set_xlabel("Hour of day at vasopressin initiation", fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(label, fontsize=10)
        if any_plotted:
            ax.legend(fontsize=9)

    for idx in range(len(_TOD_KEY_FEATURES), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Multi-site: Features in the hour before vasopressin initiation by time of day\n"
                 "(LOWESS-smoothed, frac=0.4)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_tod_lowess.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_tod_lowess.png")


# =============================================================================
# Figure 12: Forest plot — log(NEE before initiation) regression coefficients
# =============================================================================
print("Figure 12: Forest plot — log(NEE before initiation) coefficients...")

dfs12 = {s: load(s, "log_nee_at_init_lm.csv") for s in SITES}
# 04 writes a one-row model_status="failed" stub when this site's fit failed
valid12 = {s: df for s, df in dfs12.items() if df is not None and "model_status" not in df.columns}

if valid12:
    # Collect unique covariate labels (excluding Intercept) in first-site order
    _all_labels12 = []
    for _df12 in valid12.values():
        for _lbl12 in _df12.loc[_df12["param"] != "Intercept", "label"]:
            if _lbl12 not in _all_labels12:
                _all_labels12.append(_lbl12)

    _n_rows12   = len(_all_labels12)
    _n_sites12  = len(valid12)
    _offsets12  = np.linspace(-0.2, 0.2, _n_sites12) if _n_sites12 > 1 else [0.0]

    fig, ax = plt.subplots(figsize=(10, max(5, 0.45 * _n_rows12 + 2)))

    for _si, (site, df) in enumerate(valid12.items()):
        _df_sub12 = df[df["param"] != "Intercept"]
        _c12  = SITE_COLOR[site]
        _off  = _offsets12[_si]
        _n12  = int(_df_sub12["n_obs"].iloc[0]) if "n_obs" in _df_sub12.columns else None
        _r2   = float(_df_sub12["r2"].iloc[0]) if "r2" in _df_sub12.columns else None
        _site_lbl = site
        if _n12 is not None:
            _site_lbl += f" (n={_n12:,}"
            if _r2 is not None:
                _site_lbl += f", R²={_r2:.3f}"
            _site_lbl += ")"

        _first = True
        for _lbl12 in _all_labels12:
            _row12 = _df_sub12[_df_sub12["label"] == _lbl12]
            if len(_row12) == 0:
                continue
            _row12 = _row12.iloc[0]
            _yi = _n_rows12 - 1 - _all_labels12.index(_lbl12) + _off
            ax.errorbar(
                _row12["beta"], _yi,
                xerr=[[_row12["beta"] - _row12["ci_lo"]],
                      [_row12["ci_hi"] - _row12["beta"]]],
                fmt="o", color=_c12, ecolor=_c12, capsize=4,
                markersize=7, linewidth=1.5,
                label=_site_lbl if _first else None,
            )
            _first = False

    ax.axvline(0, color="black", linewidth=1.0, linestyle="--", alpha=0.6)
    ax.set_yticks(range(_n_rows12))
    ax.set_yticklabels(list(reversed(_all_labels12)), fontsize=9)
    ax.set_xlabel(
        "β (log NEE at vasopressin initiation; continuous = per 1-SD; 95% CI)",
        fontsize=10,
    )
    ax.set_title(
        "Multi-site: OLS coefficients for log(NEE at vasopressin initiation)\n"
        "(initiators only; race ref = Black; continuous covariates per 1-SD)",
        fontsize=12,
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ms_log_nee_forest.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved ms_log_nee_forest.png")

    # Table: β (95% CI) per covariate × site, plus p-value columns
    _tbl_rows = []
    for _lbl12 in _all_labels12:
        _row_out = {"covariate": _lbl12}
        for site, df in valid12.items():
            _r = df[df["label"] == _lbl12]
            if len(_r) == 0:
                _row_out[f"{site}_beta"]  = None
                _row_out[f"{site}_ci_lo"] = None
                _row_out[f"{site}_ci_hi"] = None
                _row_out[f"{site}_pval"]  = None
                _row_out[f"{site}_beta_ci"] = ""
            else:
                _r = _r.iloc[0]
                _row_out[f"{site}_beta"]    = round(float(_r["beta"]), 4)
                _row_out[f"{site}_ci_lo"]   = round(float(_r["ci_lo"]), 4)
                _row_out[f"{site}_ci_hi"]   = round(float(_r["ci_hi"]), 4)
                _row_out[f"{site}_pval"]    = round(float(_r["pval"]), 4)
                _row_out[f"{site}_beta_ci"] = (
                    f"{_r['beta']:.3f} ({_r['ci_lo']:.3f}, {_r['ci_hi']:.3f})"
                )
        _tbl_rows.append(_row_out)

    _lm_tbl_path = OUT_DIR / f"log_nee_coeff_table{FILE_SUFFIX}.csv"
    pd.DataFrame(_tbl_rows).to_csv(_lm_tbl_path, index=False)
    print(f"  Saved log_nee_coeff_table.csv → {_lm_tbl_path}")
else:
    print("  Skipped Figure 12 (log_nee_at_init_lm.csv not found for any site)")


# =============================================================================
# Figures 13-14: Pooled mean NEE-equivalent contribution per drug (federated
# n-weighted pooling of 04_epi_analysis.py's dose_contribution_by_hour.csv /
# dose_contribution_by_nee_bin.csv). Both files use bin grids that are fixed
# constants in 04_epi_analysis.py (NEE_PLOT_CAP, _WINDOW_PRE), not derived
# from site data, so every site's bins already line up — a simple n-weighted
# average per bin, no step-interpolation needed (unlike the KM curves above).
# =============================================================================
for POOL_SITES, BG_SITES, TAG in _POOL_RUNS:
    _DOSE_COMP_COLS   = ["norepinephrine", "epinephrine", "phenylephrine", "dopamine", "angiotensin ii"]
    _DOSE_COMP_LABELS = ["Norepinephrine", "Epinephrine", "Phenylephrine", "Dopamine", "Angiotensin II"]
    _DOSE_COMP_COLORS = [PALETTE[0], PALETTE[2], PALETTE[1], PALETTE[3], PALETTE[4]]


    def _pool_binned_dose_contribution(dfs_by_site: dict, bin_col: str, comp_cols: list[str]) -> pd.DataFrame | None:
        """n-weighted pooling of a per-bin dose-contribution aggregate across
        sites, on a shared bin grid."""
        frames = [df for df in dfs_by_site.values() if df is not None and not df.empty]
        if not frames:
            return None
        all_bins = sorted({v for df in frames for v in df[bin_col]})
        rows = []
        for b in all_bins:
            total_n = 0.0
            comp_sums = {c: 0.0 for c in comp_cols}
            for df in frames:
                sub = df[df[bin_col] == b]
                if sub.empty:
                    continue
                n = float(sub["n"].iloc[0])
                total_n += n
                for c in comp_cols:
                    if c in sub.columns and pd.notna(sub[c].iloc[0]):
                        comp_sums[c] += sub[c].iloc[0] * n
            row = {bin_col: b, "n": total_n}
            row.update({c: (comp_sums[c] / total_n if total_n else np.nan) for c in comp_cols})
            rows.append(row)
        return pd.DataFrame(rows)


    print("Figure 13: Pooled dose contribution in 24h before vasopressin initiation...")
    dfs13 = {s: load(s, "dose_contribution_by_hour.csv") for s in POOL_SITES}
    _valid13 = [s for s, d in dfs13.items() if d is not None]
    if _valid13:
        comp_cols13 = [f"nee_{c}" for c in _DOSE_COMP_COLS if any(f"nee_{c}" in dfs13[s].columns for s in _valid13)]
        pooled13 = _pool_binned_dose_contribution(dfs13, "rel_hour", comp_cols13)
        if pooled13 is not None and len(pooled13):
            pooled13 = pooled13.sort_values("rel_hour")
            fig, ax = plt.subplots(figsize=(12, 5))
            bottom = np.zeros(len(pooled13))
            for _bs in BG_SITES:
                _bd = load(_bs, "dose_contribution_by_hour.csv")
                if _bd is not None and len(_bd):
                    _bd = _bd.sort_values("rel_hour")
                    _cc = [c for c in comp_cols13 if c in _bd.columns]
                    ax.plot(_bd["rel_hour"], _bd[_cc].fillna(0).sum(axis=1), color="#d3d3d3", linewidth=1.2, zorder=0)
            for c, lbl, clr in zip(_DOSE_COMP_COLS, _DOSE_COMP_LABELS, _DOSE_COMP_COLORS):
                col = f"nee_{c}"
                if col not in pooled13.columns:
                    continue
                vals = pooled13[col].fillna(0).values
                ax.bar(pooled13["rel_hour"], vals, bottom=bottom, width=0.85, color=clr, label=lbl)
                bottom += vals
            ax.set_xlabel("Hours before vasopressin initiation (0 = vaso start)", fontsize=11)
            ax.set_ylabel("Mean NEE-equivalent contribution (μg/kg/min)", fontsize=11)
            ax.set_xlim(-24.5, -0.5)
            ax.set_ylim(bottom=0)
            ax.axvline(-1, color="black", linestyle="--", linewidth=1, alpha=0.5)
            ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
            ax.set_title(
                f"{_PFX}: Mean NEE-equivalent contribution per drug in 24h before vasopressin initiation\n"
                f"({len(_valid13)} sites: {', '.join(_valid13)}; stacked; weights: NE×1, EPI×1, PE×0.1, DA×0.01)",
                fontsize=12,
            )
            fig.tight_layout()
            fig.savefig(OUT_DIR / f"ms_dose_contribution_by_hour{TAG}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print("  Saved ms_dose_contribution_by_hour.png")
    else:
        print("  Skipped Figure 13 (dose_contribution_by_hour.csv not found for any site — "
              "rerun 04_epi_analysis.py at each site)")


    print("Figure 14: Pooled dose contribution by NEE dose bin...")
    dfs14 = {s: load(s, "dose_contribution_by_nee_bin.csv") for s in POOL_SITES}
    _valid14 = [s for s, d in dfs14.items() if d is not None]
    if _valid14:
        comp_cols14 = [c for c in _DOSE_COMP_COLS if any(c in dfs14[s].columns for s in _valid14)]
        pooled14 = _pool_binned_dose_contribution(dfs14, "x", comp_cols14)
        if pooled14 is not None and len(pooled14):
            pooled14 = pooled14.sort_values("x")
            fig, ax = plt.subplots(figsize=(12, 5))
            bottom = np.zeros(len(pooled14))
            for _bs in BG_SITES:
                _bd = load(_bs, "dose_contribution_by_nee_bin.csv")
                if _bd is not None and len(_bd):
                    _bd = _bd.sort_values("x")
                    _cc = [c for c in comp_cols14 if c in _bd.columns]
                    ax.plot(_bd["x"], _bd[_cc].fillna(0).sum(axis=1), color="#d3d3d3", linewidth=1.2, zorder=0)
            for c, lbl, clr in zip(_DOSE_COMP_COLS, _DOSE_COMP_LABELS, _DOSE_COMP_COLORS):
                if c not in pooled14.columns:
                    continue
                vals = pooled14[c].fillna(0).values
                ax.bar(pooled14["x"], vals, bottom=bottom, width=0.09, color=clr, label=lbl, align="center")
                bottom += vals
            ax.set_xlabel("NEE dose bin midpoint (μg/kg/min, bin width = 0.1)", fontsize=11)
            ax.set_ylabel("Mean NEE-equivalent contribution (μg/kg/min)", fontsize=11)
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
            ax.set_title(
                f"{_PFX}: Mean NEE-equivalent contribution per drug by NEE dose bin\n"
                f"({len(_valid14)} sites: {', '.join(_valid14)}; all patient-hours; stacked; "
                f"weights: NE×1, EPI×1, PE×0.1, DA×0.01)",
                fontsize=12,
            )
            fig.tight_layout()
            fig.savefig(OUT_DIR / f"ms_dose_contribution_by_nee_bin{TAG}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
            print("  Saved ms_dose_contribution_by_nee_bin.png")
    else:
        print("  Skipped Figure 14 (dose_contribution_by_nee_bin.csv not found for any site — "
              "rerun 04_epi_analysis.py at each site)")


    # =============================================================================
    # Figures 16-17: Patients receiving each vasopressor over the 120-h trajectory
    # Source: pressor_counts_full_traj.csv (04_epi_analysis.py).
    # Y-axis = count of patients on each drug at that trajectory hour (drug > 0).
    # Curves are OVERPLOTTED (not stacked): each drug independently from 0.
    # Figure 16 = NE, EPI, PE, DA, AngII -- same color palette as Figure 13.
    # Figure 17 = same drugs + vasopressin in black.
    # =============================================================================


    def _pool_drug_counts(dfs_by_site, bin_col, count_cols):
        """Sum per-drug patient counts across sites at each trajectory hour.

        Counts are additive (no n-weighting needed): 40 patients on NE at site A
        + 50 at site B = 90 total on NE.  n_total is also summed.
        """
        frames = [df for df in dfs_by_site.values() if df is not None and not df.empty]
        if not frames:
            return None
        all_bins = sorted({v for df in frames for v in df[bin_col]})
        rows = []
        for b in all_bins:
            n_total = 0.0
            col_sums = {c: 0.0 for c in count_cols}
            for df in frames:
                sub = df[df[bin_col] == b]
                if sub.empty:
                    continue
                if "n_total" in sub.columns:
                    n_total += float(sub["n_total"].iloc[0])
                for c in count_cols:
                    if c in sub.columns and pd.notna(sub[c].iloc[0]):
                        col_sums[c] += float(sub[c].iloc[0])
            row = {bin_col: b, "n_total": n_total}
            row.update(col_sums)
            rows.append(row)
        return pd.DataFrame(rows)


    def _draw_traj_background(ax, hours_max, floor=None):
        """Each CLIF site's per-drug patient counts as thin light-grey lines (no pooling)."""
        for _bs in BG_SITES:
            _bd = _load_cohort(_bs, COHORT, "pressor_counts_full_traj.csv")
            if _bd is None or _bd.empty:
                continue
            _bd = _bd.sort_values("traj_hour")
            for _col in [f"n_{d}" for d in _DOSE_COMP_COLS] + ["n_vasopressin"]:
                if _col in _bd.columns:
                    _v = _bd[_col].fillna(0).values
                    _h = _bd["traj_hour"].values
                    if floor is not None:
                        _m = _v >= 1
                        _h, _v = _h[_m], _v[_m]
                    ax.plot(_h, _v, color="#d3d3d3", linewidth=0.9, zorder=0)


    def _plot_full_traj(pooled_df, include_vaso, valid_sites, out_path):
        """Overplotted area chart -- each drug independently from 0 to its count.

        pooled_df columns: traj_hour, n_total, n_<drug>... [, n_vasopressin]
        include_vaso draws vasopressin in black when n_vasopressin is present.
        """
        if pooled_df is None or len(pooled_df) == 0:
            return None

        fig, ax = plt.subplots(figsize=(12, 5))
        hours = pooled_df["traj_hour"].values
        _draw_traj_background(ax, None)

        # Faint dashed line showing total patients still in trajectory
        if "n_total" in pooled_df.columns:
            ax.plot(hours, pooled_df["n_total"].values,
                    color="#aaa", linewidth=1.0, linestyle="--", zorder=1,
                    label="Total in trajectory")

        # Each drug: fill from 0 to its count, all on the same y-axis (overplotted)
        for drug, lbl, clr in zip(_DOSE_COMP_COLS, _DOSE_COMP_LABELS, _DOSE_COMP_COLORS):
            col = f"n_{drug}"
            if col not in pooled_df.columns:
                continue
            vals = pooled_df[col].fillna(0).values
            ax.fill_between(hours, 0, vals, alpha=0.28, color=clr, linewidth=0)
            ax.plot(hours, vals, color=clr, linewidth=2.0, label=lbl)

        # Vasopressin in black (Figure 17 only)
        if include_vaso and "n_vasopressin" in pooled_df.columns:
            vaso_vals = pooled_df["n_vasopressin"].fillna(0).values
            ax.fill_between(hours, 0, vaso_vals, alpha=0.35, color="black", linewidth=0)
            ax.plot(hours, vaso_vals, color="black", linewidth=2.2, label="Vasopressin")

        ax.set_xlabel("Hours from NE start (trajectory start, t = 0)", fontsize=11)
        ax.set_ylabel("Number of patients on drug", fontsize=11)
        ax.set_xlim(0, int(pooled_df["traj_hour"].max()))
        ax.set_ylim(bottom=0)
        ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
        site_str = f"{len(valid_sites)} site{'s' if len(valid_sites) != 1 else ''}: {', '.join(valid_sites)}"
        vaso_note = " + vasopressin (black)" if include_vaso else ""
        ax.set_title(
            f"{_PFX}: Patients receiving each vasopressor over the 120-h trajectory\n"
            f"({site_str}; all patients; y = count with drug > 0 at each hour{vaso_note})",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path


    print("Figures 16-17: Patients receiving each vasopressor over 120-h trajectory...")
    dfs_traj = {s: _load_cohort(s, COHORT, "pressor_counts_full_traj.csv") for s in POOL_SITES}
    _valid_traj = [s for s, d in dfs_traj.items() if d is not None]

    if _valid_traj:
        # Figure 16 -- NE, EPI, PE, DA, AngII only
        count_cols_traj = [f"n_{c}" for c in _DOSE_COMP_COLS
                           if any(f"n_{c}" in dfs_traj[s].columns for s in _valid_traj)]
        pooled_traj = _pool_drug_counts(dfs_traj, "traj_hour", count_cols_traj)
        if pooled_traj is not None:
            out16 = _plot_full_traj(
                pooled_traj.sort_values("traj_hour"),
                include_vaso=False,
                valid_sites=_valid_traj,
                out_path=OUT_DIR / f"ms_pressor_counts_full_traj{TAG}.png",
            )
            if out16:
                print("  Saved ms_pressor_counts_full_traj.png")

        # Figure 17 -- same + vasopressin in black
        has_vaso = any("n_vasopressin" in dfs_traj[s].columns for s in _valid_traj)
        if has_vaso:
            count_cols_traj_v = count_cols_traj + ["n_vasopressin"]
            pooled_traj_v = _pool_drug_counts(dfs_traj, "traj_hour", count_cols_traj_v)
            if pooled_traj_v is not None:
                out17 = _plot_full_traj(
                    pooled_traj_v.sort_values("traj_hour"),
                    include_vaso=True,
                    valid_sites=_valid_traj,
                    out_path=OUT_DIR / f"ms_pressor_counts_full_traj_with_vaso{TAG}.png",
                )
                if out17:
                    print("  Saved ms_pressor_counts_full_traj_with_vaso.png")
        else:
            print("  Skipped Figure 17 (n_vasopressin not in pressor_counts_full_traj.csv -- "
                  "rerun 04_epi_analysis.py at each site with action_vaso column in features)")
    else:
        print("  Skipped Figures 16-17 (pressor_counts_full_traj.csv not found for any site -- "
              "rerun 04_epi_analysis.py at each site first)")


    # =============================================================================
    # Figures 18-19: Same as 16-17 but log-scaled y-axis + per-drug median lines.
    # For each drug a vertical dashed line (same color) marks the weighted-median
    # trajectory hour: the hour at which the cumulative patient-count first reaches
    # 50% of that drug's total patient-hours in the trajectory.
    # =============================================================================

    def _weighted_median_hour(hours, counts):
        """Hour at which cumulative patient-count first reaches 50% of total.

        Computed from the pooled per-hour counts -- no patient-level data needed.
        Returns None if counts sum to zero.
        """
        total = float(counts.sum())
        if total <= 0:
            return None
        cumsum = 0.0
        for h, c in zip(hours, counts):
            cumsum += float(c)
            if cumsum >= 0.5 * total:
                return float(h)
        return float(hours[-1])


    def _plot_full_traj_log(pooled_df, include_vaso, valid_sites, out_path):
        """Log-scale overplotted chart with per-drug weighted-median verticals.

        pooled_df columns: traj_hour, n_total, n_<drug>... [, n_vasopressin]
        Fill is drawn from the axis floor (0.5) to each drug's count so the area
        is visible on the log axis. Hours where count == 0 appear at the floor.
        Dashed verticals in each drug's color mark the weighted-median hour.
        """
        if pooled_df is None or len(pooled_df) == 0:
            return None

        FLOOR = 0.5   # y-axis lower bound; zeros sit below this on log scale

        fig, ax = plt.subplots(figsize=(12, 5))
        hours = pooled_df["traj_hour"].values
        _draw_traj_background(ax, None, floor=0.5)

        # Grey dashed reference: total patients still in trajectory
        if "n_total" in pooled_df.columns:
            tot = pooled_df["n_total"].values
            ax.plot(hours, np.maximum(tot, FLOOR),
                    color="#aaa", linewidth=1.0, linestyle="--", zorder=1,
                    label="Total in trajectory")

        for drug, lbl, clr in zip(_DOSE_COMP_COLS, _DOSE_COMP_LABELS, _DOSE_COMP_COLORS):
            col = f"n_{drug}"
            if col not in pooled_df.columns:
                continue
            vals = pooled_df[col].fillna(0).values
            vals_floored = np.maximum(vals, FLOOR)
            ax.fill_between(hours, FLOOR, vals_floored,
                            alpha=0.22, color=clr, linewidth=0)
            # Line only where count >= 1 (suppress the floor artefact from zeros)
            mask = vals >= 1
            if mask.any():
                ax.plot(hours[mask], vals[mask], color=clr, linewidth=2.0, label=lbl)
            # Weighted-median vertical (only over hours with count >= 1)
            med = _weighted_median_hour(hours[mask], vals[mask])
            if med is not None:
                ax.axvline(med, color=clr, linewidth=1.4, linestyle="--", alpha=0.85)

        if include_vaso and "n_vasopressin" in pooled_df.columns:
            vaso_vals = pooled_df["n_vasopressin"].fillna(0).values
            vaso_floored = np.maximum(vaso_vals, FLOOR)
            ax.fill_between(hours, FLOOR, vaso_floored,
                            alpha=0.28, color="black", linewidth=0)
            vmask = vaso_vals >= 1
            if vmask.any():
                ax.plot(hours[vmask], vaso_vals[vmask],
                        color="black", linewidth=2.2, label="Vasopressin")
            med_v = _weighted_median_hour(hours[vmask], vaso_vals[vmask])
            if med_v is not None:
                ax.axvline(med_v, color="black", linewidth=1.4, linestyle="--", alpha=0.85)

        ax.set_yscale("log")
        ax.set_ylim(bottom=FLOOR)
        ax.set_xlabel("Hours from NE start (trajectory start, t = 0)", fontsize=11)
        ax.set_ylabel("Number of patients on drug (log scale)", fontsize=11)
        ax.set_xlim(0, int(pooled_df["traj_hour"].max()))
        ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
        site_str = f"{len(valid_sites)} site{'s' if len(valid_sites) != 1 else ''}: {', '.join(valid_sites)}"
        vaso_note = " + vasopressin (black)" if include_vaso else ""
        ax.set_title(
            f"{_PFX}: Patients receiving each vasopressor over 120-h trajectory (log scale)\n"
            f"({site_str}; dashed vertical = weighted-median hour per drug{vaso_note})",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path


    print("Figures 18-19: Log-scale trajectory charts with median verticals...")
    # Reuse the already-loaded dfs_traj / _valid_traj from Figures 16-17
    if _valid_traj:
        # Figure 18 -- no vasopressin
        pooled_traj18 = _pool_drug_counts(dfs_traj, "traj_hour", count_cols_traj)
        if pooled_traj18 is not None:
            out18 = _plot_full_traj_log(
                pooled_traj18.sort_values("traj_hour"),
                include_vaso=False,
                valid_sites=_valid_traj,
                out_path=OUT_DIR / f"ms_pressor_counts_full_traj_log{TAG}.png",
            )
            if out18:
                print("  Saved ms_pressor_counts_full_traj_log.png")

        # Figure 19 -- with vasopressin in black
        if has_vaso:
            pooled_traj19 = _pool_drug_counts(dfs_traj, "traj_hour", count_cols_traj_v)
            if pooled_traj19 is not None:
                out19 = _plot_full_traj_log(
                    pooled_traj19.sort_values("traj_hour"),
                    include_vaso=True,
                    valid_sites=_valid_traj,
                    out_path=OUT_DIR / f"ms_pressor_counts_full_traj_with_vaso_log{TAG}.png",
                )
                if out19:
                    print("  Saved ms_pressor_counts_full_traj_with_vaso_log.png")
        else:
            print("  Skipped Figure 19 (no n_vasopressin column)")
    else:
        print("  Skipped Figures 18-19 (no pressor_counts_full_traj.csv for any site)")


# Summary
# =============================================================================
saved = sorted(OUT_DIR.glob("ms_*.png"))
print(f"\nDone. {len(saved)} figures written to: {OUT_DIR}")
for p in saved:
    print(f"  {p.name}")

