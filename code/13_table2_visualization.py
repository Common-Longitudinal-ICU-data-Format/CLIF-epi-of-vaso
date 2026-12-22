#!/usr/bin/env python3
"""
13_table2_visualization.py  [COORDINATING SITE]

Generates 5 publication-ready figures that visualise Table 2
("Baseline Characteristics by Vasopressin-Initiation Status") for the
Sepsis-3 cohort.

  Fig A  Violin plots — 7 continuous variables
  Fig B  In-hospital mortality dot plot with 95% CI
  Fig C  Trajectory end-reason bars
  Fig D  Sex & Race grouped bars
  Fig E  Admission location & hospital-type grouped bars

Colour scheme throughout
  • Vasopressin group  : site-colour fill (alpha 0.30) + solid site-colour outline
  • No-Vasopressin     : white fill (alpha 0)  + dashed site-colour outline
  Features ordered  left → right  as  [Vaso, No-Vaso]  so viewers scan
  "treated / untreated" pairs naturally.

Patient-level data are required (violins / distributions), so only sites whose
output/patient_level_data_<SITE>/ is available to the coordinating center are drawn
(UCMC, NU, RUSH). Sites are coloured from config.LOGO_PALETTE.

Outputs → output/cross_site_plots/<cohort>/table2_*.png  (the single cross-site plots folder)
"""

import argparse
import importlib.util
import sys
from pathlib import Path

# This script prints "✓" per figure. On Windows a piped stdout defaults to cp1252, which cannot
# encode it, so the first such print raised UnicodeEncodeError and killed the run after figure A
# — only when piped, which is why it survived interactive use. Same guard as 11_manuscript_plots.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import gaussian_kde

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).parent.parent
DATA_ROOT = BASE_DIR / "output"
COHORT    = "sepsis3"

if str(BASE_DIR / "code") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "code"))
import analysis_variants as _av                 # noqa: E402  (needs the path insert above)

_ap = argparse.ArgumentParser()
_av.add_window_arg(_ap)
_args, _ = _ap.parse_known_args()
WINDOW = _args.window

OUT_DIR   = _av.cross_site_dir(DATA_ROOT, "plots", COHORT, WINDOW)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_cfg():
    p = BASE_DIR / "config" / "config.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("clif_cfg", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_cfg()

if str(BASE_DIR / "code") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "code"))
import year_window as _yw                      # noqa: E402  (needs the path insert above)

# Year window for this run. This script re-reads patient-level data rather than the site
# packets, so it has to apply the window itself; --window all removes the restriction and
# sends the figures to the parallel <cohort>_allyears plots folder set above.
YEAR_MIN, YEAR_MAX = _av.window_bounds(WINDOW, _cfg, base_dir=BASE_DIR)

_PAL = {k.upper(): v for k, v in getattr(_cfg, "LOGO_PALETTE", {}).items()} if _cfg else {}
_CANDIDATES = ["UCMC", "NU", "RUSH"]
def _readable(path) -> bool:
    """Exists AND the parquet footer parses (a half-written / corrupt file is skipped, not fatal)."""
    try:
        import pyarrow.parquet as _pq
        _pq.ParquetFile(path)
        return True
    except Exception:
        return False


SITES = [s for s in _CANDIDATES
         if _readable(DATA_ROOT / f"patient_level_data_{s}" / f"cohort_{COHORT}.parquet")
         and _readable(DATA_ROOT / f"patient_level_data_{s}" / "features.parquet")]
if not SITES:
    sys.exit("No patient-level data found for UCMC / NU / RUSH — nothing to draw.")
_FALLBACK = ["#800000", "#59118e", "#2c7a4b"]
LOGO_PALETTE = {s: _PAL.get(s, _FALLBACK[i % 3]) for i, s in enumerate(SITES)}
print(f"Sites with patient-level data: {SITES}")

# ── Global style ───────────────────────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":         9,
    "axes.labelsize":    9,
    "axes.titlesize":    9,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.8,
    "xtick.major.size":  3,
    "ytick.major.size":  3,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "legend.frameon":    False,
    "figure.dpi":        120,
})
DPI_SAVE = 300

# ── Colour/style helpers ───────────────────────────────────────────────────────
FILL_ALPHA = {1: 0.28, 0: 0.0}     # ever_vaso = 1 → filled; 0 → hollow
EDGE_ALPHA = {1: 0.90, 0: 0.85}
LINESTYLE  = {1: "-",  0: "--"}
GROUP_LABEL= {1: "Vasopressin", 0: "No Vasopressin"}


def site_offsets(n: int = 2, spacing: float = 0.16) -> list[float]:
    half = spacing * (n - 1) / 2
    return [i * spacing - half for i in range(n)]


# ── Data loading ───────────────────────────────────────────────────────────────

def load_cohort() -> pd.DataFrame:
    """Load per-site cohort + features, compute ever_vaso, return combined df."""
    dfs = []
    for site in SITES:
        base = DATA_ROOT / f"patient_level_data_{site}"
        coh  = pd.read_parquet(base / f"cohort_{COHORT}.parquet")
        coh  = _yw.apply_window(coh, YEAR_MIN, YEAR_MAX, site=site)[0]
        feat = pd.read_parquet(base / "features.parquet",
                               columns=["stay_id", "action_vaso"])
        feat = feat[feat["stay_id"].isin(set(coh["stay_id"]))]
        ever = (feat.groupby("stay_id")["action_vaso"]
                .max().rename("ever_vaso").reset_index())
        coh  = coh.merge(ever, on="stay_id", how="left")
        coh["ever_vaso"] = coh["ever_vaso"].fillna(0).astype(int)
        coh["site"] = site
        dfs.append(coh)
    return pd.concat(dfs, ignore_index=True)


print("Loading data…")
df = load_cohort()
print(f"  {len(df):,} patients  |  "
      f"Vaso {df['ever_vaso'].sum():,}  |  "
      f"No-Vaso {(df['ever_vaso']==0).sum():,}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig A — Continuous variable violin plots
# ══════════════════════════════════════════════════════════════════════════════

CONTINUOUS = [
    ("age",               "Age (years)"),
    ("weight",            "Weight (kg)"),
    ("sepsis_onset_sofa", "SOFA Score"),
    ("initial_lactate",   "Lactate (mmol/L)"),
    ("traj_hours",        "Trajectory Hours"),
    ("icu_los_days",      "ICU LOS (days)"),
    ("hospital_los_days", "Hosp LOS (days)"),
]

# Group x-positions: vaso=0, no-vaso=1; sites slightly offset within each
VASO_X  = 0.0
NOVASO_X = 1.0
OFF = site_offsets(len(SITES), spacing=0.18)
V_WIDTH = 0.30


def _draw_violin(ax, data: np.ndarray, x: float, width: float,
                 facecolor: str, fill_alpha: float,
                 edgecolor: str, edge_alpha: float,
                 linestyle: str = "-", lw: float = 1.4) -> None:
    """KDE violin at position *x* with independent fill and outline styling."""
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 15:
        ax.scatter([x], [np.median(data)] if len(data) else [np.nan],
                   color=edgecolor, s=20, zorder=4, alpha=edge_alpha)
        return

    kde = gaussian_kde(data, bw_method="scott")
    lo, hi = np.percentile(data, [0.5, 99.5])
    y = np.linspace(lo, hi, 256)
    dens = kde(y)
    dens = dens / dens.max() * (width / 2)

    # Closed polygon for fill + outline
    px = np.concatenate([x - dens, (x + dens)[::-1]])
    py = np.concatenate([y, y[::-1]])

    if fill_alpha > 0:
        ax.fill(px, py, color=facecolor, alpha=fill_alpha, linewidth=0, zorder=2)
    ax.plot(px, py,
            color=edgecolor, alpha=edge_alpha,
            linewidth=lw, linestyle=linestyle, zorder=3)

    # Median tick
    med = float(np.median(data))
    med_dens = float(kde([med])[0]) / dens.max() * (width / 2) * 0.85
    ax.hlines(med, x - med_dens, x + med_dens,
              colors=edgecolor, linewidths=2.0, alpha=edge_alpha, zorder=5)


fig_a, axes_a = plt.subplots(2, 4, figsize=(14, 7.5))
axes_flat = axes_a.flatten()

for fi, (col, label) in enumerate(CONTINUOUS):
    ax = axes_flat[fi]

    for si, site in enumerate(SITES):
        color = LOGO_PALETTE[site]
        off   = OFF[si]
        for gv, gx in [(1, VASO_X), (0, NOVASO_X)]:
            data = df.loc[(df["site"] == site) & (df["ever_vaso"] == gv), col].to_numpy()
            _draw_violin(ax, data, gx + off, V_WIDTH,
                         facecolor=color,   fill_alpha=FILL_ALPHA[gv],
                         edgecolor=color,   edge_alpha=EDGE_ALPHA[gv],
                         linestyle=LINESTYLE[gv])

    # y-axis: cap at 99.5th percentile to avoid extreme-outlier stretching
    ceiling = float(np.nanpercentile(df[col].to_numpy(dtype=float), 99.5))
    ax.set_ylim(0, ceiling)
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([VASO_X, NOVASO_X])
    ax.set_xticklabels(["Vasopressin", "No\nVasopressin"], fontsize=8)
    ax.tick_params(bottom=False)
    ax.axvline(0.5, color="#e0e0e0", linewidth=0.7, zorder=0)
    ax.set_title(label, pad=4)

# 8th panel → legend
ax_leg = axes_flat[7]
ax_leg.axis("off")
handles = []
for site in SITES:
    c = LOGO_PALETTE[site]
    handles.append(mpatches.Patch(
        facecolor=mpl.colors.to_rgba(c, 0.28), edgecolor=c, linewidth=1.4,
        label=f"{site} — Vasopressin"))
    handles.append(mpatches.Patch(
        facecolor="none", edgecolor=c, linewidth=1.4, linestyle="--",
        label=f"{site} — No Vasopressin"))
ax_leg.legend(handles=handles, loc="center", fontsize=8.5,
              title="Site — Group", title_fontsize=8.5)

fig_a.suptitle("Continuous Baseline Characteristics by Vasopressin Status  (Sepsis-3)",
               fontsize=10.5, fontweight="bold", y=1.01)
fig_a.tight_layout(h_pad=2.2, w_pad=1.8)
out_a = OUT_DIR / "table2_figA_continuous_violins.png"
fig_a.savefig(out_a, dpi=DPI_SAVE, bbox_inches="tight")
plt.close(fig_a)
print(f"  ✓  {out_a.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig B — In-hospital mortality dot plot
# ══════════════════════════════════════════════════════════════════════════════

def wilson_ci(n_pos: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = n_pos / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, c - h) * 100, min(1.0, c + h) * 100


fig_b, ax_b = plt.subplots(figsize=(5, 4.2))

dot_off = site_offsets(len(SITES), spacing=0.14)

for si, site in enumerate(SITES):
    color = LOGO_PALETTE[site]
    xs, ys, yerr_lo, yerr_hi = [], [], [], []

    for gv, gx in [(1, 0.0), (0, 1.0)]:
        sub = df.loc[(df["site"] == site) & (df["ever_vaso"] == gv), "hospital_death"].dropna()
        n_pos = int(sub.sum())
        n_tot = len(sub)
        pct   = n_pos / n_tot * 100 if n_tot else np.nan
        lo, hi = wilson_ci(n_pos, n_tot)
        x = gx + dot_off[si]
        xs.append(x); ys.append(pct)
        yerr_lo.append(pct - lo); yerr_hi.append(hi - pct)

    # Connect same-site dots
    ax_b.plot(xs, ys, color=color, linewidth=0.9, alpha=0.45, zorder=1)
    # Vaso dot: filled; No-vaso dot: hollow
    for i, (gv, gx) in enumerate([(1, 0.0), (0, 1.0)]):
        fc = mpl.colors.to_rgba(color, 0.85) if gv == 1 else (1, 1, 1, 0.9)
        ax_b.errorbar(xs[i], ys[i],
                      yerr=[[yerr_lo[i]], [yerr_hi[i]]],
                      fmt="o", color=color,
                      markerfacecolor=fc, markersize=9,
                      markeredgewidth=1.6,
                      elinewidth=1.5, capsize=5, capthick=1.5,
                      zorder=4)

# Site legend
handles_b = []
for site in SITES:
    c = LOGO_PALETTE[site]
    handles_b.append(
        mpatches.Patch(facecolor=mpl.colors.to_rgba(c, 0.28), edgecolor=c,
                       linewidth=1.4, label=site))
ax_b.legend(handles=handles_b, title="Site", fontsize=8, title_fontsize=8,
            loc="upper right")

ax_b.set_xticks([0.0, 1.0])
ax_b.set_xticklabels(["Vasopressin", "No Vasopressin"], fontsize=9)
ax_b.set_ylabel("In-Hospital Mortality (%)")
ax_b.set_xlim(-0.4, 1.4)
ax_b.set_ylim(0, 100)
ax_b.set_title("In-Hospital Mortality by Vasopressin Status  (Sepsis-3)", pad=6)

fig_b.tight_layout()
out_b = OUT_DIR / "table2_figB_mortality.png"
fig_b.savefig(out_b, dpi=DPI_SAVE, bbox_inches="tight")
plt.close(fig_b)
print(f"  ✓  {out_b.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig C — Trajectory end-reason bars
# ══════════════════════════════════════════════════════════════════════════════

REASONS      = ["discharge", "death", "hour_cap"]
REASON_COLOR = {"discharge": "#4dab8e", "death": "#c94d4d", "hour_cap": "#7a9ec2"}
REASON_LABEL = {"discharge": "Discharge", "death": "Death",
                "hour_cap": "Hour-cap (120 h)"}

fig_c, ax_c = plt.subplots(figsize=(7, 4.5))

# X layout: for each site, two bars side-by-side (vaso | no-vaso),
# then a gap before the next site.
BAR_W = 0.32
GROUP_GAP = 0.18    # gap between vaso and no-vaso within a site
SITE_GAP  = 0.55   # gap between sites

site_x0 = {}
cx = 0.0
for site in SITES:
    site_x0[site] = cx
    cx += 2 * BAR_W + GROUP_GAP + SITE_GAP

x_tick_pos, x_tick_lbl = [], []
for si, site in enumerate(SITES):
    x0 = site_x0[site]
    for gi, gv in enumerate([1, 0]):
        bar_x = x0 + gi * (BAR_W + GROUP_GAP)
        x_tick_pos.append(bar_x + BAR_W / 2)
        x_tick_lbl.append(GROUP_LABEL[gv])

        sub = df.loc[(df["site"] == site) & (df["ever_vaso"] == gv)]
        bottom = 0.0
        color  = LOGO_PALETTE[site]

        for reason in REASONS:
            pct = (sub["traj_end_reason"] == reason).mean() * 100
            fc  = REASON_COLOR[reason]
            # Vaso: reason-fill + site-outline; No-vaso: lighter fill + dashed site-outline
            bar_fa = 0.80 if gv == 1 else 0.35
            ax_c.bar(bar_x, pct, BAR_W, bottom=bottom,
                     color=mpl.colors.to_rgba(fc, bar_fa),
                     edgecolor="white", linewidth=0.3,
                     zorder=2)
            bottom += pct

        # Site-colour outline over the whole stacked bar
        ls = "-" if gv == 1 else "--"
        ax_c.bar(bar_x, bottom, BAR_W, bottom=0,
                 facecolor="none",
                 edgecolor=color, linewidth=1.8, linestyle=ls, zorder=3)

    # Site label centred above its two bars
    mid = site_x0[site] + BAR_W + GROUP_GAP / 2
    ax_c.text(mid, 107, site, ha="center", va="bottom",
              fontsize=8.5, fontweight="bold", color=LOGO_PALETTE[site])
    # Bracket line
    bx = site_x0[site]
    ax_c.plot([bx, bx + 2 * BAR_W + GROUP_GAP],
              [104, 104], color=LOGO_PALETTE[site], linewidth=1.0)

ax_c.set_xticks(x_tick_pos)
ax_c.set_xticklabels(x_tick_lbl, fontsize=8)
ax_c.set_ylabel("Percentage of patients (%)")
ax_c.set_ylim(0, 115)
ax_c.set_xlim(-0.2, cx - SITE_GAP + 0.2)
ax_c.set_title("Trajectory End Reason by Vasopressin Status  (Sepsis-3)", pad=6)

# Reason legend
reason_handles = [mpatches.Patch(color=REASON_COLOR[r], alpha=0.85, label=REASON_LABEL[r])
                  for r in REASONS]
ax_c.legend(handles=reason_handles, fontsize=8, loc="upper right")

fig_c.tight_layout()
out_c = OUT_DIR / "table2_figC_traj_end_reason.png"
fig_c.savefig(out_c, dpi=DPI_SAVE, bbox_inches="tight")
plt.close(fig_c)
print(f"  ✓  {out_c.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig D — Sex & Race
# ══════════════════════════════════════════════════════════════════════════════

# Collapse small race categories
RACE_MAP = {
    "White":                                    "White",
    "Black or African American":                "Black / AA",
    "Hispanic":                                 "Hispanic",
    "Asian":                                    "Asian",
    "American Indian or Alaska Native":         "Other",
    "Native Hawaiian or Other Pacific Islander":"Other",
    "Other":                                    "Other",
    "Unknown":                                  "Unknown",
}
df["race_grp"] = df["race"].map(RACE_MAP).fillna("Other")
RACE_CATS = ["White", "Black / AA", "Hispanic", "Asian", "Unknown", "Other"]


def grouped_category_bars(ax, categories: list[str], col: str,
                           title: str, ylabel: str = "% of patients") -> None:
    """For each category: bars [vaso-NU, vaso-UCMC, novaso-NU, novaso-UCMC]."""
    n_cats = len(categories)
    n_bars = len(SITES) * 2      # 4
    cluster_w = n_bars * BAR_W + (n_bars - 1) * 0.04 + 0.14  # total width per cluster
    cat_positions = np.arange(n_cats) * cluster_w

    bar_off = []
    for gi, gv in enumerate([1, 0]):
        for si, site in enumerate(SITES):
            bar_off.append((gv, site))
    # Positions within cluster: 0, BAR_W+gap, ..., + inter-group gap
    sub_x = []
    for i in range(n_bars):
        gv_, site_ = bar_off[i]
        gi = 0 if gv_ == 1 else 1
        si = SITES.index(site_)
        x = si * (BAR_W + 0.04) + gi * (len(SITES) * (BAR_W + 0.04) + 0.10)
        sub_x.append(x)

    for ci, cat in enumerate(categories):
        base = cat_positions[ci]
        for bi, (gv, site) in enumerate(bar_off):
            sub = df.loc[(df["site"] == site) & (df["ever_vaso"] == gv)]
            pct = (sub[col] == cat).mean() * 100 if col != "race_grp" \
                  else (sub["race_grp"] == cat).mean() * 100
            color = LOGO_PALETTE[site]
            fa = 0.80 if gv == 1 else 0.0
            ls = "-" if gv == 1 else "--"
            ax.bar(base + sub_x[bi], pct, BAR_W,
                   color=mpl.colors.to_rgba(color, fa),
                   edgecolor=color, linewidth=1.5, linestyle=ls, zorder=2)

    ax.set_xticks(cat_positions + (cluster_w - BAR_W) / 2 - 0.07)
    ax.set_xticklabels(categories, rotation=25 if n_cats > 3 else 0,
                       ha="right" if n_cats > 3 else "center", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=5)


fig_d, (ax_sex, ax_race) = plt.subplots(1, 2, figsize=(13, 5))

# Sex — show % Male per (site × group)
# Reuse grouped_category_bars with col="gender", cat="M"
# Instead, build a simpler 4-bar chart directly
SEX_CATS  = ["M", "F"]
SEX_LABEL = {"M": "Male", "F": "Female"}
df["gender_str"] = df["gender"].astype(str)

# Build as plain grouped bars: x = sex category, bars = site×group
n_sex = len(SEX_CATS)
cluster_w_sex = 4 * BAR_W + 3 * 0.04 + 0.14
sex_positions = np.arange(n_sex) * cluster_w_sex

for ci, sex in enumerate(SEX_CATS):
    base = sex_positions[ci]
    bi = 0
    for gv in [1, 0]:
        for si, site in enumerate(SITES):
            sub = df.loc[(df["site"] == site) & (df["ever_vaso"] == gv)]
            pct = (sub["gender_str"] == sex).mean() * 100
            color = LOGO_PALETTE[site]
            fa = 0.80 if gv == 1 else 0.0
            ls = "-" if gv == 1 else "--"
            x_off = (si * (BAR_W + 0.04)
                     + (0 if gv == 1 else len(SITES) * (BAR_W + 0.04) + 0.10))
            ax_sex.bar(base + x_off, pct, BAR_W,
                       color=mpl.colors.to_rgba(color, fa),
                       edgecolor=color, linewidth=1.5, linestyle=ls, zorder=2)
            bi += 1

ax_sex.set_xticks(sex_positions + cluster_w_sex / 2 - BAR_W)
ax_sex.set_xticklabels([SEX_LABEL[s] for s in SEX_CATS], fontsize=9)
ax_sex.set_ylabel("% of patients")
ax_sex.set_title("Sex", pad=5)
ax_sex.set_ylim(0, 90)

# Race
grouped_category_bars(ax_race, RACE_CATS, "race_grp",
                       title="Race / Ethnicity")

# Shared legend for Fig D
legend_handles_d = []
for gv in [1, 0]:
    for site in SITES:
        c = LOGO_PALETTE[site]
        fa = 0.80 if gv == 1 else 0.0
        ls = "-" if gv == 1 else "--"
        legend_handles_d.append(mpatches.Patch(
            facecolor=mpl.colors.to_rgba(c, fa),
            edgecolor=c, linewidth=1.4, linestyle=ls,
            label=f"{site} — {GROUP_LABEL[gv]}"))
fig_d.legend(handles=legend_handles_d, loc="lower center",
             ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))

fig_d.suptitle("Sex & Race by Vasopressin Status  (Sepsis-3)",
               fontsize=10.5, fontweight="bold")
fig_d.tight_layout(rect=[0, 0.08, 1, 0.97])
out_d = OUT_DIR / "table2_figD_sex_race.png"
fig_d.savefig(out_d, dpi=DPI_SAVE, bbox_inches="tight")
plt.close(fig_d)
print(f"  ✓  {out_d.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Fig E — Admission location & hospital type
# ══════════════════════════════════════════════════════════════════════════════

LOC_CATS  = ["icu", "ed", "ward", "stepdown", "other"]
LOC_LABEL = {"icu": "ICU", "ed": "ED", "ward": "Ward",
             "stepdown": "Step-down", "other": "Other"}
HOSP_CATS  = ["academic", "community"]

fig_e, (ax_loc, ax_hosp) = plt.subplots(1, 2, figsize=(13, 5))

# Location category
n_loc  = len(LOC_CATS)
cluster_w_loc = 4 * BAR_W + 3 * 0.04 + 0.14
loc_positions  = np.arange(n_loc) * cluster_w_loc

for ci, cat in enumerate(LOC_CATS):
    base = loc_positions[ci]
    for gv in [1, 0]:
        for si, site in enumerate(SITES):
            sub = df.loc[(df["site"] == site) & (df["ever_vaso"] == gv)]
            pct = (sub["location_category"] == cat).mean() * 100
            color = LOGO_PALETTE[site]
            fa = 0.80 if gv == 1 else 0.0
            ls = "-" if gv == 1 else "--"
            x_off = (si * (BAR_W + 0.04)
                     + (0 if gv == 1 else len(SITES) * (BAR_W + 0.04) + 0.10))
            ax_loc.bar(base + x_off, pct, BAR_W,
                       color=mpl.colors.to_rgba(color, fa),
                       edgecolor=color, linewidth=1.5, linestyle=ls, zorder=2)

ax_loc.set_xticks(loc_positions + cluster_w_loc / 2 - BAR_W)
ax_loc.set_xticklabels([LOC_LABEL[c] for c in LOC_CATS], fontsize=9)
ax_loc.set_ylabel("% of patients")
ax_loc.set_title("Admission Location", pad=5)

# Hospital type
n_hosp = len(HOSP_CATS)
cluster_w_hosp = 4 * BAR_W + 3 * 0.04 + 0.14
hosp_positions  = np.arange(n_hosp) * cluster_w_hosp

for ci, cat in enumerate(HOSP_CATS):
    base = hosp_positions[ci]
    for gv in [1, 0]:
        for si, site in enumerate(SITES):
            sub = df.loc[(df["site"] == site) & (df["ever_vaso"] == gv)]
            pct = (sub["hospital_type"] == cat).mean() * 100
            color = LOGO_PALETTE[site]
            fa = 0.80 if gv == 1 else 0.0
            ls = "-" if gv == 1 else "--"
            x_off = (si * (BAR_W + 0.04)
                     + (0 if gv == 1 else len(SITES) * (BAR_W + 0.04) + 0.10))
            ax_hosp.bar(base + x_off, pct, BAR_W,
                        color=mpl.colors.to_rgba(color, fa),
                        edgecolor=color, linewidth=1.5, linestyle=ls, zorder=2)

ax_hosp.set_xticks(hosp_positions + cluster_w_hosp / 2 - BAR_W)
ax_hosp.set_xticklabels([c.capitalize() for c in HOSP_CATS], fontsize=9)
ax_hosp.set_ylabel("% of patients")
ax_hosp.set_title("Hospital Type", pad=5)

# Shared legend
fig_e.legend(handles=legend_handles_d, loc="lower center",
             ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))

fig_e.suptitle("Admission Location & Hospital Type by Vasopressin Status  (Sepsis-3)",
               fontsize=10.5, fontweight="bold")
fig_e.tight_layout(rect=[0, 0.08, 1, 0.97])
out_e = OUT_DIR / "table2_figE_location_hosptype.png"
fig_e.savefig(out_e, dpi=DPI_SAVE, bbox_inches="tight")
plt.close(fig_e)
print(f"  ✓  {out_e.name}")


print(f"\nAll figures saved to:\n  {OUT_DIR}")
