#!/usr/bin/env python3
"""
09_cohort_descriptives.py  [COORDINATING SITE ONLY]

Replaces the old 09_cross_site_vasopressin_analysis.py and the data-assembly parts of
10_consolidated_report.py (12_paper_figures_report.py is now the single HTML builder).

Produces, from each site's aggregate-only upload_to_box_<SITE>/<cohort>/ files:

  1. Patient flow (CONSORT-style) diagram, one panel per site        -> SVG + PNG
       reads  cohort_filter_counts_<cohort>.csv
       every panel is arithmetic-checked (each stage = previous stage - exclusions);
       mismatches are printed and written to patient_flow_checks_*.txt
  2. Vasopressor combinations table (any use / single agent / first agent / co-administered)
       per site + pooled (counts are additive; percentages recomputed on pooled N)
       reads  epi_analysis/vasopressor_combinations.csv
  3. Co-vasopressor timing relative to vasopressin start (n, median [IQR] hours)
       per site; only the counts (n) are pooled — medians/IQRs are NOT combined across
       sites (the old script reported the largest site's median as "pooled")
       reads  epi_analysis/vaso_timing_summary.csv
  4. Location profile heatmap (CLIF sites only - MIMIC is excluded, so there is no
     _with_mimic variant): how do patients in different ICU types (location at NE start)
       differ in the hour before vasopressin starts? Columns = ICU types, rows = MAP, BUN, creatinine, GCS,
       SOFA at initiation, age, heart rate, temperature, hours from meeting septic shock criteria
       to NE start and to vasopressin start. Cell colour = row z-score of the pooled location mean
       across ICU types; the number in the cell is the pooled raw mean. Stars mark a location whose
       value differs from all the other ICU types shown (site-stratified Welch z-test on the sites'
       aggregate n / mean / SD, inverse-variance combined across sites, Benjamini-Hochberg FDR over
       every cell: * q<0.05, ** q<0.01, *** q<0.001). Drawn at manuscript size: 200 mm wide, 500 DPI,
       all text >= 7 pt.
       reads  initiation_profile_by_icu.csv   (02_site_summary.py; needs infection_dttm from 01 / 01b)

Versions (same site sets as 08):
  clif         CLIF sites only
  with_mimic   CLIF sites + BOTH MIMIC sites shown; pooled numbers use CLIF + MIMIC-anchoryears only
               (MIMIC-all contains every MIMIC-anchoryears patient, so it is displayed but never pooled)   suffix "_with_mimic"

Writes:  output/cross_site_plots/<cohort>/patient_flow_<cohort>[_with_mimic].{svg,png}
         output/cross_site_plots/<cohort>/location_profile_heatmap_<cohort>.png        (CLIF only)
         output/cross_site_results/<cohort>/location_profile_<cohort>.csv              (CLIF only)
         output/cross_site_results/<cohort>/vasopressor_combinations_<cohort>[_with_mimic].csv
         output/cross_site_results/<cohort>/vaso_timing_<cohort>[_with_mimic].csv
         output/cross_site_results/<cohort>/patient_flow_checks_<cohort>[_with_mimic].txt

Usage:
    uv run python code/09_cohort_descriptives.py
    uv run python code/09_cohort_descriptives.py --cohort sepsis3
"""

import argparse
import importlib.util
import re
import sys
import textwrap
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).parent.parent

sys.path.insert(0, str(Path(__file__).parent))
import analysis_variants as _av                  # noqa: E402  (needs the path insert above)

_ap = argparse.ArgumentParser()
_ap.add_argument("--cohort", default="both", choices=["sepsis3", "rhee", "rhee_clifpy", "both"])
_av.add_window_arg(_ap)
_args = _ap.parse_args()

WINDOW = _args.window


def _cdir(cohort: str) -> str:
    """Window-tagged cohort directory name, used for both reads and writes."""
    return _av.cohort_dir_name(cohort, WINDOW)


def _load_cfg():
    p = BASE_DIR / "config" / "config.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("clif_cfg", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_cfg()
DATA_ROOT = Path(getattr(_cfg, "OUTPUT_ROOT", BASE_DIR)) / "output"
MIMIC_SITES = {"MIMIC", "MIMIC-all", "MIMIC-anchoryears"}
NOT_POOLED = {"MIMIC-all"}      # shown, never pooled: it contains every MIMIC-anchoryears patient


def pool_sites(sites: list) -> list:
    return [x for x in sites if x not in NOT_POOLED]
COHORT_LABELS = {"sepsis3": "Sepsis-3 (CMS)", "rhee": "Rhee/CDC ASE", "rhee_clifpy": "Rhee/CDC ASE (clifpy)"}

DRUG_ORDER = ["VASO", "NE", "PHENYL", "DOPA", "EPI", "ANGII"]
DRUG_NAME = {"VASO": "Vasopressin", "NE": "Norepinephrine", "PHENYL": "Phenylephrine",
             "DOPA": "Dopamine", "EPI": "Epinephrine", "ANGII": "Angiotensin II"}


# ══════════════════════════════════════════════════════════════════════════════
# Site sets
# ══════════════════════════════════════════════════════════════════════════════
def discover_sites(cohort: str) -> list:
    out = []
    for d in sorted(DATA_ROOT.glob("upload_to_box_*")):
        site = d.name[len("upload_to_box_"):]
        if site != "MIMIC" and (d / _cdir(cohort) / f"cohort_filter_counts_{cohort}.csv").exists():
            out.append(site)
    return out


def versions_for(sites: list) -> dict:
    clif = [s for s in sites if s not in MIMIC_SITES]
    v = {"clif": clif}
    mimic = [m for m in ("MIMIC-all", "MIMIC-anchoryears") if m in sites]
    if mimic:
        v["with_mimic"] = clif + mimic
    return v


# ══════════════════════════════════════════════════════════════════════════════
# 1. Patient flow diagram
# ══════════════════════════════════════════════════════════════════════════════
def flow_stages(fc: pd.DataFrame) -> list:
    """Ordered retained-count stages; each carries the exclusion step(s) applied to reach it.

    Rows whose label contains "excluded" are exclusions (n = number excluded) EXCEPT the MIMIC
    "Restricted to anchor years ... (excluded N)" row, whose n is the retained count.
    A count the site suppressed (1-10, written blank) is None.
    """
    stages, pending = [], []
    for _, row in fc.iterrows():
        step, n = str(row["step"]), row["n_hospitalizations"]
        n = int(n) if pd.notna(n) else None
        low = step.lower()
        if low.startswith("note:"):
            continue
        if "exclud" in low and not low.startswith("restricted to"):
            pending.append({"label": step, "n": n})
        else:
            stages.append({"label": step, "n": n, "exclusions_before": pending})
            pending = []
    return stages


def flow_reconciles(stages: list) -> tuple:
    """Arithmetic check. Where exclusions are listed between two stages they must account for the
    whole drop (stage = previous - exclusions). Where none are listed the step is an inclusion
    criterion (e.g. "NE started", "meets Sepsis-3"), so only require that N does not increase."""
    for i in range(1, len(stages)):
        prev_n, cur = stages[i - 1]["n"], stages[i]
        if prev_n is None or cur["n"] is None or any(e["n"] is None for e in cur["exclusions_before"]):
            continue                                  # a suppressed count: nothing to check
        excl_n = sum(e["n"] for e in cur["exclusions_before"])
        if cur["exclusions_before"]:
            if prev_n - excl_n != cur["n"]:
                return False, (f"{stages[i-1]['label']!r} (N={prev_n:,}) minus exclusions ({excl_n:,}) = "
                               f"{prev_n - excl_n:,}, but {cur['label']!r} reports N={cur['n']:,}")
        elif cur["n"] > prev_n:
            return False, (f"{cur['label']!r} (N={cur['n']:,}) exceeds the previous stage "
                           f"{stages[i-1]['label']!r} (N={prev_n:,})")
    return True, ""


def _fmt_n(n) -> str:
    return "<11" if n is None else f"{n:,}"


def _clean(label: str) -> str:
    return re.sub(r"\s*\(excluded\)\s*$", "", label, flags=re.IGNORECASE)


def _wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width, break_long_words=False))


def draw_flow_panel(ax, stages: list, title: str):
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    n = len(stages)
    if n == 0:
        ax.text(5, 5, "No data", ha="center", va="center", fontsize=9, color="#999")
        return
    main_x, main_w = 0.3, 5.4
    top, bottom = 9.3, 0.7
    gap = (top - bottom) / max(n - 1, 1)
    box_h = min(1.15, gap * 0.55)
    ys = [top - i * gap for i in range(n)]
    for i, (st, y) in enumerate(zip(stages, ys)):
        final = i == n - 1
        ax.add_patch(FancyBboxPatch((main_x, y - box_h / 2), main_w, box_h,
                                    boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=1.3,
                                    edgecolor="#3a8a4a" if final else "#2c5f8a",
                                    facecolor="#e3f2e6" if final else "#eaf2f9"))
        ax.text(main_x + main_w / 2, y, f"{_wrap(_clean(st['label']), 32)}\nNo. = {_fmt_n(st['n'])}",
                ha="center", va="center", fontsize=6.6, linespacing=1.35)
        if i == 0:
            continue
        y_prev = ys[i - 1]
        ax.annotate("", xy=(main_x + main_w / 2, y + box_h / 2),
                    xytext=(main_x + main_w / 2, y_prev - box_h / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.1))
        excl = st["exclusions_before"]
        if excl:
            mid_y = (y_prev - box_h / 2 + y + box_h / 2) / 2
            ex_h, k = box_h * 0.8, len(excl)
            ex_ys = [mid_y] if k == 1 else list(np.linspace(mid_y + (k - 1) * ex_h * 0.55,
                                                            mid_y - (k - 1) * ex_h * 0.55, k))
            for e, ey in zip(excl, ex_ys):
                ax.annotate("", xy=(main_x + main_w + 0.35, ey), xytext=(main_x + main_w / 2, mid_y),
                            arrowprops=dict(arrowstyle="-|>", color="#a44444", lw=1.0))
                ax.add_patch(FancyBboxPatch((main_x + main_w + 0.35, ey - ex_h / 2), 4.6, ex_h,
                                            boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=1.0,
                                            edgecolor="#a44444", facecolor="#fbeaea"))
                ax.text(main_x + main_w + 0.35 + 2.3, ey,
                        f"{_wrap('Excluded: ' + _clean(e['label']), 26)}\nNo. = {_fmt_n(e['n'])}",
                        ha="center", va="center", fontsize=6.0, color="#7a2222", linespacing=1.3)


def patient_flow(cohort: str, sites: list, suffix: str, plot_dir: Path, res_dir: Path):
    stages_by_site, problems = {}, []
    for s in sites:
        fc = pd.read_csv(DATA_ROOT / f"upload_to_box_{s}" / _cdir(cohort) / f"cohort_filter_counts_{cohort}.csv")
        st = flow_stages(fc)
        stages_by_site[s] = st
        ok, msg = flow_reconciles(st)
        if not ok:
            problems.append(f"{s}: {msg}")
    fig, axes = plt.subplots(1, len(sites), figsize=(4.6 * len(sites), 7.5), squeeze=False)
    for ax, s in zip(axes[0], sites):
        draw_flow_panel(ax, stages_by_site[s], s)
    fig.suptitle(f"Patient flow — {COHORT_LABELS[cohort]}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    for ext in ("svg", "png"):
        fig.savefig(plot_dir / f"patient_flow_{cohort}{suffix}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    (res_dir / f"patient_flow_checks_{cohort}{suffix}.txt").write_text(
        "All panels reconcile.\n" if not problems else "\n".join(problems) + "\n", encoding="utf-8")
    print(f"  Saved: patient_flow_{cohort}{suffix}.svg/.png"
          + ("" if not problems else f"   !! {len(problems)} panel(s) do not reconcile: {problems}"))


# ══════════════════════════════════════════════════════════════════════════════
# 2. Vasopressor combinations (counts are additive across sites)
# ══════════════════════════════════════════════════════════════════════════════
def _read_epi(site: str, cohort: str, fname: str):
    p = DATA_ROOT / f"upload_to_box_{site}" / _cdir(cohort) / "epi_analysis" / fname
    return pd.read_csv(p) if p.exists() else None


def combinations_table(cohort: str, sites: list, pooled_label: str) -> pd.DataFrame:
    per_site = {}
    for s in sites:
        df = _read_epi(s, cohort, "vasopressor_combinations.csv")
        if df is not None and len(df):
            per_site[s] = df
    if not per_site:
        return pd.DataFrame()
    count_cols = sorted({c for d in per_site.values() for c in d.columns
                         if c.startswith("n_") and c != "n_total_patients"})
    rows = []

    def add(label, df, n_total):
        for _, r in df.iterrows():
            row = {"site": label, "drug": r["drug"], "n_total_patients": n_total}
            for c in count_cols:
                v = r.get(c)
                row[c] = v
                row["pct_" + c[2:]] = (round(100 * v / n_total, 1) if pd.notna(v) and n_total else np.nan)
            rows.append(row)

    for s, df in per_site.items():
        add(s, df, int(df["n_total_patients"].max()))
    pooled_src = {k: d for k, d in per_site.items() if k not in NOT_POOLED}
    pooled = pd.concat([d.set_index("drug")[count_cols].fillna(0) for d in pooled_src.values()]).groupby(level=0).sum()
    pooled = pooled.reset_index()
    add(pooled_label, pooled, int(sum(d["n_total_patients"].max() for d in pooled_src.values())))
    out = pd.DataFrame(rows)
    out["_o"] = out["drug"].map({d: i for i, d in enumerate(DRUG_ORDER)})
    out["drug_name"] = out["drug"].map(DRUG_NAME)
    return out.sort_values(["site", "_o"]).drop(columns="_o")


# ══════════════════════════════════════════════════════════════════════════════
# 3. Co-vasopressor timing relative to vasopressin (per site; only n pooled)
# ══════════════════════════════════════════════════════════════════════════════
def timing_table(cohort: str, sites: list, pooled_label: str) -> pd.DataFrame:
    frames, vaso_n = [], {}
    for s in sites:
        t = _read_epi(s, cohort, "vaso_timing_summary.csv")
        c = _read_epi(s, cohort, "vasopressor_combinations.csv")
        if t is None or not len(t):
            continue
        t = t.copy()
        t["site"] = s
        frames.append(t)
        if c is not None and (c["drug"] == "VASO").any():
            _nv = c.loc[c["drug"] == "VASO", "n_any_use"].iloc[0]
            if pd.notna(_nv):                       # blank = the site suppressed a count of 1-10
                vaso_n[s] = int(_nv)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["n_vaso_recipients"] = df["site"].map(vaso_n)
    df["pct_of_vaso"] = (100 * df["n"] / df["n_vaso_recipients"]).round(1)
    dfp = df[~df["site"].isin(NOT_POOLED)]
    pool = (dfp.groupby(["drug", "direction"], as_index=False)
               .agg(n=("n", "sum")))
    tot_v = sum(v for k, v in vaso_n.items() if k not in NOT_POOLED)
    pool["site"] = pooled_label
    pool["n_vaso_recipients"] = tot_v
    pool["pct_of_vaso"] = (100 * pool["n"] / tot_v).round(1) if tot_v else np.nan
    pool["suppressed"] = False
    # medians / IQRs deliberately left empty: not combinable from site summaries
    out = pd.concat([df, pool], ignore_index=True)
    out["drug_name"] = out["drug"].map(DRUG_NAME)
    return out.sort_values(["direction", "drug", "site"])


# ══════════════════════════════════════════════════════════════════════════════
# 4. Location profile heatmap
# ══════════════════════════════════════════════════════════════════════════════
LOC_MIN_N = 30            # a location needs at least this many pooled initiators to get a column
SUPPRESS_K = 11
PROFILE_ROWS = [          # (feature, display label, decimals for the in-cell mean)
    ("mbp",                "MAP, hour before initiation (mmHg)", 0),
    ("mbp_min",            "Worst MAP, hour before initiation (mmHg)", 0),
    ("bun",                "BUN, hour before initiation (mg/dL)", 0),
    ("creatinine",         "Creatinine, hour before initiation (mg/dL)", 1),
    ("gcs",                "GCS, hour before initiation", 1),
    ("sofa",               "SOFA, hour before initiation", 1),
    ("age",                "Age (years)", 0),
    ("heart_rate",         "Heart rate, hour before initiation (/min)", 0),
    ("temperature",        "Temperature, hour before initiation (°C)", 1),
    ("shock_to_ne_hours",   "Septic shock criteria to NE start (h)", 0),
    ("shock_to_vaso_hours", "Septic shock criteria to vasopressin start (h)", 0),
]
_BLUE, _MID, _RED = "#1f5fa8", "#f0efec", "#c0392b"      # diverging: blue <-> neutral gray <-> red


def pool_location_profile(cohort: str, sites: list):
    """n-weighted pooling of per-site (ICU type x feature) means and SDs. Cells with n < 11 at a site
    were suppressed there and are skipped here. Returns (pooled table, {group: initiators})."""
    frames = []
    totals: dict = {}
    for s in sites:
        p = DATA_ROOT / f"upload_to_box_{s}" / _cdir(cohort) / "initiation_profile_by_icu.csv"
        if not p.exists():
            print(f"  {s}: initiation_profile_by_icu.csv not found - skipped")
            continue
        d = pd.read_csv(p)
        if "snapshot" not in d.columns:
            print(f"  {s}: initiation profile uses the old 'initiation hour' definition - skipped (rerun 02)")
            continue
        d["n_num"] = pd.to_numeric(d["n"], errors="coerce")
        d["site"] = s
        # group size = non-missing + missing (identical for every feature of a group)
        gsz = (d["n_num"] + pd.to_numeric(d["n_missing"], errors="coerce")).groupby(d["group"]).max()
        for g, v in gsz.dropna().items():
            totals[g] = totals.get(g, 0) + int(v)
        frames.append(d[d["n_num"].notna() & d["mean"].notna() & d["sd"].notna()])
    if not frames:
        return pd.DataFrame(), {}, pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for (grp, feat), g in d.groupby(["group", "feature"]):
        n = g["n_num"].sum()
        m = (g["mean"] * g["n_num"]).sum() / n
        ss = ((g["n_num"] - 1) * g["sd"] ** 2 + g["n_num"] * (g["mean"] - m) ** 2).sum()
        rows.append({"group": grp, "feature": feat, "label": g["label"].iloc[0], "n": int(n), "mean": m,
                     "sd": float(np.sqrt(ss / (n - 1))) if n > 1 else np.nan, "n_sites": g["site"].nunique()})
    return pd.DataFrame(rows), totals, d


def location_tests(frames: pd.DataFrame, locs: list, feats: list) -> pd.DataFrame:
    """For each (feature, location): does this location differ from ALL the other displayed locations?

    Works from the sites' shared aggregates only (n, mean, SD). Within each site the location is compared
    with the other displayed locations pooled (moment-combined): Welch standard error
    se^2 = s_j^2/n_j + s_rest^2/n_rest. Sites are then combined by inverse-variance weighting (a
    site-stratified comparison, so differences in site mix cannot create a location effect) and tested with
    a two-sided z-test. All cells are corrected together: Benjamini-Hochberg FDR (stars) and Holm (reported).
    Cells with fewer than 11 patients at a site are not available from that site."""
    from scipy.stats import norm
    from statsmodels.stats.multitest import multipletests
    sub = frames[frames["group"].isin(locs)]
    rows = []
    for feat in feats:
        f = sub[sub["feature"] == feat]
        for loc in locs:
            num = den = 0.0
            ns = 0
            for _site, g in f.groupby("site"):
                a_ = g[g["group"] == loc]
                b_ = g[g["group"] != loc]
                if a_.empty or b_.empty:
                    continue
                nj, mj, sj = float(a_["n_num"].iloc[0]), float(a_["mean"].iloc[0]), float(a_["sd"].iloc[0])
                nr = float(b_["n_num"].sum())
                if nj < SUPPRESS_K or nr < SUPPRESS_K:
                    continue
                mr = float((b_["n_num"] * b_["mean"]).sum() / nr)
                vr = float(((b_["n_num"] - 1) * b_["sd"] ** 2 + b_["n_num"] * (b_["mean"] - mr) ** 2).sum() / (nr - 1))
                v = sj ** 2 / nj + vr / nr
                if not np.isfinite(v) or v <= 0:
                    continue
                num += (mj - mr) / v
                den += 1.0 / v
                ns += 1
            if den > 0:
                d = num / den
                se = den ** -0.5
                rows.append({"feature": feat, "group": loc, "diff_vs_other_locations": d, "se": se,
                             "z": d / se, "p": float(2 * norm.sf(abs(d / se))), "n_sites_tested": ns})
            else:
                rows.append({"feature": feat, "group": loc, "diff_vs_other_locations": np.nan, "se": np.nan,
                             "z": np.nan, "p": np.nan, "n_sites_tested": 0})
    t = pd.DataFrame(rows)
    t["q_bh"] = np.nan
    t["q_holm"] = np.nan
    ok = t["p"].notna()
    if ok.any():
        t.loc[ok, "q_bh"] = multipletests(t.loc[ok, "p"], method="fdr_bh")[1]
        t.loc[ok, "q_holm"] = multipletests(t.loc[ok, "p"], method="holm")[1]
    t["stars"] = np.select([t["q_bh"] < 0.001, t["q_bh"] < 0.01, t["q_bh"] < 0.05], ["***", "**", "*"], "")
    return t


# Manuscript size: 200 mm wide at the aspect ratio of the original figure (2506 x 1386 px), 500 DPI, text >= 7 pt
HM_W_MM, HM_ASPECT, HM_DPI, HM_FS = 200.0, 2506 / 1386, 500, 7


def location_profile(cohort: str, sites: list, suffix: str, plot_dir: Path, res_dir: Path, pooled_label: str):
    import textwrap
    # CLIF sites only - MIMIC is excluded from this heatmap by request, so drop it here too
    # in case a caller passes a site list that includes it.
    sites = [x for x in sites if x not in MIMIC_SITES]
    if not sites:
        print("  location profile: no CLIF sites - skipped")
        return
    prof, totals, frames = pool_location_profile(cohort, pool_sites(sites))
    if prof.empty:
        print("  location profile: no data - skipped")
        return
    feats = [f for f, _, _ in PROFILE_ROWS if f in set(prof["feature"])]
    missing = [f for f, _, _ in PROFILE_ROWS if f not in set(prof["feature"])]
    if missing:
        print(f"  location profile: rows without data (re-run 01/01b + 02 for shock_to_*): {missing}")
    locs_df = prof[prof["group"] != "All ICU types"]
    n_loc = pd.Series({g: totals.get(g, 0) for g in locs_df["group"].unique()}).sort_values(ascending=False)
    locs = [g for g, n in n_loc.items() if n >= LOC_MIN_N]
    if len(locs) < 2:
        print("  location profile: fewer than 2 locations with enough patients - skipped")
        return
    mean = locs_df.pivot(index="feature", columns="group", values="mean").reindex(index=feats, columns=locs)
    nmat = locs_df.pivot(index="feature", columns="group", values="n").reindex(index=feats, columns=locs)
    allg = prof[prof["group"] == "All ICU types"].set_index("feature")
    # z-score of each row across the displayed locations (unweighted: each ICU type counts once)
    z = mean.sub(mean.mean(axis=1), axis=0).div(mean.std(axis=1, ddof=0).replace(0, np.nan), axis=0).fillna(0)
    smd = mean.sub(allg["mean"].reindex(feats), axis=0).div(allg["sd"].reindex(feats), axis=0)
    tests = location_tests(frames, locs, feats)
    stars = tests.set_index(["feature", "group"])["stars"]

    out = (mean.stack().rename("mean").reset_index()
           .merge(z.stack().rename("z_across_locations").reset_index(), on=["feature", "group"])
           .merge(smd.stack().rename("smd_vs_all_locations").reset_index(), on=["feature", "group"])
           .merge(nmat.stack().rename("n").reset_index(), on=["feature", "group"])
           .merge(tests, on=["feature", "group"], how="left"))
    out["label"] = out["feature"].map({f: l for f, l, _ in PROFILE_ROWS})
    out.to_csv(res_dir / f"location_profile_{cohort}{suffix}.csv", index=False)

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [_BLUE, _MID, _RED])
    lab = {f: (l, d) for f, l, d in PROFILE_ROWS}
    fs = HM_FS
    W = HM_W_MM / 25.4
    H = W / HM_ASPECT
    left, right, top, bottom = 1.30, 0.62, 0.66, 0.52           # inches around the heat-map axes
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]}):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
        mesh = ax.pcolormesh(np.arange(len(locs) + 1), np.arange(len(feats) + 1), z.values.clip(-2, 2),
                             cmap=cmap, vmin=-2, vmax=2, edgecolors="white", linewidth=1.2)
        for i, f in enumerate(feats):
            for j, g in enumerate(locs):
                v, zz = mean.iloc[i, j], z.iloc[i, j]
                if pd.isna(v):
                    continue
                ink = "white" if abs(zz) > 1.25 else "#0b0b0b"
                ax.text(j + 0.5, i + 0.55, f"{v:,.{lab[f][1]}f}", ha="center", va="center", fontsize=fs, color=ink)
                st = stars.get((f, g), "")
                if st:
                    ax.text(j + 0.97, i + 0.04, st, ha="right", va="top", fontsize=fs, color=ink, fontweight="bold")
        def _col(g):
            return "\n".join(textwrap.wrap(g.replace("/", "/ "), 9)).replace("/ ", "/ ") + f"\n(n={int(n_loc[g]):,})"
        ax.set_xticks(np.arange(len(locs)) + 0.5)
        ax.set_xticklabels([_col(g) for g in locs], fontsize=fs, color="#0b0b0b", linespacing=1.05)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(len(feats)) + 0.5)
        ax.set_yticklabels(["\n".join(textwrap.wrap(lab[f][0], 22)) for f in feats], fontsize=fs,
                           color="#0b0b0b", linespacing=1.05)
        ax.invert_yaxis()
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=2)
        cax = fig.add_axes([(W - right + 0.12) / W, bottom / H, 0.10 / W, (H - top - bottom) / H])
        cb = fig.colorbar(mesh, cax=cax, ticks=[-2, -1, 0, 1, 2])
        cb.ax.tick_params(labelsize=fs, length=2)
        cb.set_label("Row z-score across ICU types", fontsize=fs, color="#52514e")
        cb.outline.set_visible(False)
        fig.text(0.008, 1 - 0.05 / H, f"Patients in the hour before vasopressin initiation, by ICU type at NE start - {COHORT_LABELS[cohort]} ({pooled_label})",
                 fontsize=fs + 1, fontweight="bold", ha="left", va="top")
        note = ("Colour: z-score of the pooled mean across the ICU types shown (blue lower, red higher); number: pooled mean; "
                "n: initiators. Stars: differs from all other ICU types shown (site-stratified Welch z-test, "
                "Benjamini-Hochberg FDR over all cells; * q<0.05, ** q<0.01, *** q<0.001).")
        fig.text(0.008, 0.012, "\n".join(textwrap.wrap(note, 150)), fontsize=fs, color="#52514e",
                 ha="left", va="bottom", linespacing=1.1)
        path = plot_dir / f"location_profile_heatmap_{cohort}{suffix}.png"
        fig.savefig(path, dpi=HM_DPI, facecolor="white")          # fixed canvas: exactly 200 mm wide
        plt.close(fig)
    n_star = int((tests["stars"] != "").sum())
    print(f"  Saved: {path.name}   ({len(locs)} ICU types x {len(feats)} features; {n_star} of "
          f"{int(tests['p'].notna().sum())} cells significant at BH q<0.05; {HM_W_MM:.0f} mm wide, {HM_DPI} dpi)")


# ══════════════════════════════════════════════════════════════════════════════
def run_cohort(cohort: str):
    print("\n" + "=" * 70 + f"\n09 cohort descriptives — {cohort}\n" + "=" * 70)
    plot_dir = _av.cross_site_dir(DATA_ROOT, "plots", cohort, WINDOW)
    res_dir = _av.cross_site_dir(DATA_ROOT, "results", cohort, WINDOW)
    plot_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    sites = discover_sites(cohort)
    if not sites:
        print("  No sites with cohort_filter_counts found — skipped.")
        return
    for vname, vsites in versions_for(sites).items():
        if not vsites:
            continue
        suffix = "" if vname == "clif" else "_with_mimic"
        pooled_label = "Pooled (CLIF)" if vname == "clif" else "Pooled (CLIF + MIMIC-anchoryears)"
        print(f"\n--- version: {vname}  sites={vsites}")
        patient_flow(cohort, vsites, suffix, plot_dir, res_dir)
        comb = combinations_table(cohort, vsites, pooled_label)
        if len(comb):
            comb.to_csv(res_dir / f"vasopressor_combinations_{cohort}{suffix}.csv", index=False)
            print(f"  Saved: vasopressor_combinations_{cohort}{suffix}.csv")
        tim = timing_table(cohort, vsites, pooled_label)
        if len(tim):
            tim.to_csv(res_dir / f"vaso_timing_{cohort}{suffix}.csv", index=False)
            print(f"  Saved: vaso_timing_{cohort}{suffix}.csv")
        # The location-profile heatmap is CLIF-only: MIMIC is deliberately left out of it
        # (and so there is no _with_mimic variant of this figure).
        if vname == "clif":
            location_profile(cohort, vsites, suffix, plot_dir, res_dir, pooled_label)


def main():
    failed = []
    for c in (["sepsis3", "rhee", "rhee_clifpy"] if _args.cohort == "both" else [_args.cohort]):
        try:
            run_cohort(c)
        except Exception:
            import traceback
            print(f"ERROR running {c}:")
            traceback.print_exc()
            failed.append(c)
    if failed:
        sys.exit(f"09: failed for cohort(s): {failed}")      # non-zero exit so run_coordinating_pipeline notices


if __name__ == "__main__":
    main()
