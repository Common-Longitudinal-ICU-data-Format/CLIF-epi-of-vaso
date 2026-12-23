#!/usr/bin/env python3
"""
14_caterpillar_variation.py  [COORDINATING SITE ONLY]

Caterpillar plots of risk-adjusted vasopressin initiation at THREE nesting levels:

    Panel 1   ICU unit        (location_name)   shrunken random intercepts, per site
    Panel 2   Hospital        (hospital_id)     shrunken random intercepts, per site
    Panel 3   Health system   (CLIF site)       empirical-Bayes shrunken site effects

This is the Seymour-style variation analysis -- cf. Seymour, Iwashyna, Ehlenbach, Wunsch &
Cooke, "Hospital-Level Variation in the Use of Intensive Care", Health Serv Res 2012;47:2060
-- which reports not only HOW MUCH groups vary (tau^2 / ICC / MHR, which 05 and 08 already
give) but WHERE EACH GROUP SITS, as a ranked dot-and-whisker plot.

NOTHING HERE REFITS ANY MODEL. Every number is read from the per-site packets that
05_site_variation_analysis.py already writes. The two upstream additions this script depends
on are both strictly additive:

  * fit_glmer.R now also returns ranef(m, condVar=TRUE) -- each level's shrunken deviation
    from the fixed-effect intercept and its conditional SD. glmer computed these all along;
    before, they were discarded when R exited, which is exactly why the pipeline could report
    a variance component but never each unit's own position.
  * 05 writes them to glmm_random_effects_<cohort>_<SITE>.csv and into the packet under
    `per_site_random_effects`, filtered to MIN_RE_LEVEL_N_PATIENTS.

A packet written before those additions simply has no `per_site_random_effects` key; that
site then contributes to the health-system panel only, and the script says so.

WHAT THE AXES MEAN
------------------
  x  Rank. One tick per group, ordered by its own estimate. No units -- the ordering is
     what makes the plot a "caterpillar".
  y  The group's RISK-ADJUSTED probability that the reference patient is started on
     vasopressin within the first HOURS_WINDOW (= 4) hours on norepinephrine, in percent.

     Reference patient (08's definition, the initiator-weighted cross-site median at the
     initiation hour): age 65, P/F 205 mmHg, IMV, creatinine 1.75 mg/dL, no RRT, platelets
     173 x10^3/uL, bilirubin 0.9 mg/dL, GCS 7, NEE 0.163 mcg/kg/min (+ lactate 3.7 in the
     lactate arm). Every dot is the SAME patient, so the spread between dots is not case mix.

     Converting an hourly hazard to "within 4 h": the site models are discrete-time cloglog
     hazards, so P(start by H) = 1 - prod_{t<H} (1 - h_t), with h_t the hourly hazard at the
     reference patient plus that group's own intercept deviation b. The transform is
     monotone in b, so the CI endpoints map straight through from b +/- 1.96 * SE(b).

     With INCLUDE_TIME_SPLINE = False in 05 the hourly hazard is constant, so this reduces
     to 1 - (1 - h)^4; the product form is used anyway so the script stays correct if the
     time spline is ever switched back on.

  Dashed line  the federation average. Patient-weighted mean for the unit and hospital
     panels; the DerSimonian-Laird pooled estimate for the health-system panel.

WHY SHRUNKEN AND NOT RAW
------------------------
The ICU-TYPE forest plot that 05 already draws (ward_intercepts_*.png) uses FIXED-effect
intercepts: a group with 8 patients gets its own unconstrained estimate and a very wide CI.
On a ranked plot the extreme dots are then almost always the smallest groups, and the
"ranged from X% to Y%" sentence is an artifact of sample size. A random-effect estimate
pulls each group toward the mean in proportion to how little data it has, which is what
makes that range sentence defensible. The two plots answer different questions and both stay.

RELATIONSHIP TO THE REST OF THE PIPELINE
----------------------------------------
Read-only with respect to everything that existed before. This script adds files; it changes
none. It runs as step 14 of run_coordinating_pipeline.py, straight after 08 (it reads the
same per-site packets), and can also be run by hand.

Reads:   output/upload_to_box_<SITE>/<cohort>[_allyears]/models/<arm>/site_variation_packet_<cohort>_<SITE>.json
Writes:  output/cross_site_plots/<cohort>[_allyears]/models/<arm>/
             caterpillar_unit_<cohort>.png
             caterpillar_hospital_<cohort>.png
             caterpillar_system_<cohort>.png
             caterpillar_all_levels_<cohort>.png          (the three panels side by side)
         output/cross_site_results/<cohort>[_allyears]/models/<arm>/
             caterpillar_levels_<cohort>.csv              (every plotted dot)
             caterpillar_summary_<cohort>.json            (range + spread per level)

Usage:
    uv run python code/14_caterpillar_variation.py
    uv run python code/14_caterpillar_variation.py --cohort sepsis3
    uv run python code/14_caterpillar_variation.py --hours 6 --window all
"""

import argparse
import importlib.util
import json
import sys
import textwrap
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import analysis_variants as _av                  # noqa: E402  (needs the path insert above)

_ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
_ap.add_argument("--cohort", default="both", choices=["sepsis3", "rhee", "rhee_clifpy", "both"])
_ap.add_argument("--hours", type=int, default=4,
                 help="outcome window: P(vasopressin started within this many hours on NE). "
                      "Default 4, which is what the Seymour-style analysis asks for.")
_av.add_window_arg(_ap)
_av.add_model_arg(_ap, allow_both=True)
_args = _ap.parse_args()

WINDOW = _args.window
HOURS_WINDOW = max(1, int(_args.hours))

# ── reuse 08's packet loading, reference patient and pooling ──────────────────
# 08 parses its own args at import time, so it is imported with only this run's --window
# (the same trick 08 itself uses to import 05), which 08 hands on to 05. Importing
# it rather than restating load_packets / design_rows / dl_pool keeps the reference patient,
# the packet validity checks and the pooling identical to the main cross-site analysis.
_spec = importlib.util.spec_from_file_location(
    "x08", BASE_DIR / "code" / "08_cross_site_variation_analysis.py")
m08 = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, [sys.argv[0], "--window", WINDOW]
try:
    _spec.loader.exec_module(m08)
finally:
    sys.argv = _argv

m08.WINDOW = WINDOW
m05 = m08.m05
m05.WINDOW = WINDOW
m05.YEAR_MIN, m05.YEAR_MAX = _av.window_bounds(WINDOW, m05._cfg)

DATA_ROOT = m08.DATA_ROOT
inv_link = m05.inv_link

#: group column -> (panel title, file tag). Order is the nesting order, finest first.
LEVELS = [
    ("location_name", "ICU unit", "unit"),
    ("hospital_id", "Hospital", "hospital"),
    ("__site__", "Health system", "system"),
]


# ══════════════════════════════════════════════════════════════════════════════
# Hourly hazard -> probability within the window
# ══════════════════════════════════════════════════════════════════════════════
def ref_lp(pkt: dict, site: str, icu_single: str | None = None) -> np.ndarray:
    """Reference-patient linear predictor for hours 0 .. HOURS_WINDOW-1 at one site.

    icu_single: evaluate against ONE ICU type's fixed effect (used for ICU units, whose own
    type is known) instead of averaging over the site's ICU mix (used for hospitals, which
    span several types).
    """
    m = pkt["per_site_model"]
    t = np.arange(HOURS_WINDOW, dtype=float)
    X = m08.design_rows(m, m08.REF_NEE, t,
                        icu_w=None if icu_single else m08.icu_weights(pkt, site),
                        icu_single=icu_single)
    lp, _ = m08.lp_and_se(m, X)
    return lp


def cum_p(lp: np.ndarray, b: float) -> float:
    """P(vasopressin started within the window) = 1 - prod_t (1 - h_t), h_t = inv_link(lp_t + b).

    Strictly increasing in b, so feeding b +/- 1.96*SE gives the CI endpoints directly.
    """
    h = np.asarray(inv_link(np.asarray(lp, float) + float(b)), float)
    h = np.clip(h, 0.0, 1.0)
    return float(1.0 - np.prod(1.0 - h))


def level_status(pkt: dict, group: str) -> str:
    """Why a site has no per-level random effects for `group` -- the three cases differ.

      "available"  the packet carries them.
      "single"     the site genuinely has ONE level (a single-hospital health system), so
                   lme4 correctly declined a variance component and the group effect and the
                   site effect are the same quantity. 05 records this as a structural zero.
      "none"       the packet predates the ranef export, condVar failed, or every level fell
                   below the disclosure floor. NOT a statement about the site's structure.

    Conflating the last two would make a site that has simply not re-run 05 look like a
    single-hospital system on the figure.
    """
    if any(r.get("group") == group for r in (pkt.get("per_site_random_effects") or [])):
        return "available"
    for vc in ((pkt.get("per_site_glmm") or {}).get("variance_components") or []):
        if vc.get("group") == group and (vc.get("structural_zero") or vc.get("n_levels") == 1):
            return "single"
    return "none"


def _icu_usable(m: dict, icu: str | None) -> bool:
    """True when this ICU type is representable in the site's design matrix.

    A type with fewer than MIN_ICU_N_PATIENTS patients was absorbed into the reference by 05
    and has no dummy column; evaluating it as `icu_single` would silently give the reference
    type's prediction instead, so those units fall back to the site's ICU mix.
    """
    if not icu or not isinstance(icu, str):
        return False
    return f"icu_{icu}" in m.get("col_names", []) or icu == m.get("icu_ref")


# ══════════════════════════════════════════════════════════════════════════════
# Building the rows for each panel
# ══════════════════════════════════════════════════════════════════════════════
def system_rows(packets: dict, sites: list) -> tuple[pd.DataFrame, dict]:
    """Health-system panel: empirical-Bayes shrunken site effects.

    08 reports each site's raw intercept and DL-pools them. DL gives tau^2 and a pooled mu,
    which is all that is needed to shrink: b_shrunk = mu + w (b_raw - mu) with
    w = tau^2 / (tau^2 + SE^2), conditional SD sqrt(w) * SE. The deviation applied to the
    site's own reference-patient linear predictor is then (b_shrunk - b_raw), so this panel
    lands on exactly the same percent scale as the other two.

    When DL finds tau^2 = 0 the EB estimate collapses every site onto mu, which would draw a
    row of identical dots. In that case the RAW effects are plotted instead and the figure
    says so -- a flat caterpillar that hides a genuine "no detectable variation" result would
    be worse than an honest one.
    """
    eff = m08.site_effects(packets, sites)
    pooled = eff[eff["pooled"]]
    dl = m08.dl_pool(pooled["cloglog"].to_numpy(), pooled["se"].to_numpy())
    mu = float(dl.get("mu", float(pooled["cloglog"].mean())))
    tau2 = float(dl.get("tau2", 0.0))
    shrink = tau2 > 0

    rows = []
    for r in eff.itertuples():
        v = float(r.se) ** 2
        w = (tau2 / (tau2 + v)) if (shrink and (tau2 + v) > 0) else 1.0
        b_shrunk = mu + w * (float(r.cloglog) - mu)
        se_shrunk = float(np.sqrt(max(0.0, w) * v))
        b = b_shrunk - float(r.cloglog)          # deviation from this site's own intercept
        lp = ref_lp(packets[r.site], r.site)
        rows.append({
            "level": "location_name/__site__", "group": "__site__", "site": r.site,
            "label": r.site, "n_patients": int(r.n_patients),
            "b_raw": float(r.cloglog), "b": b_shrunk, "se": se_shrunk,
            "shrinkage_weight": w,
            "p": cum_p(lp, b),
            "lo": cum_p(lp, b - 1.96 * se_shrunk),
            "hi": cum_p(lp, b + 1.96 * se_shrunk),
            "basis": "EB-shrunken site intercept" if shrink else "raw site intercept (tau2=0)",
            "pooled": bool(r.pooled),
        })
    meta = {"tau2": tau2, "mu": mu, "shrunk": shrink, "k": int(dl.get("k", 0)),
            "I2": float(dl.get("I2", 0.0)), "icc": float(dl.get("icc", 0.0)),
            "mhr": float(dl.get("mhr", 1.0))}
    return pd.DataFrame(rows), meta


def group_rows(packets: dict, sites: list, group: str,
               system: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """ICU-unit or hospital panel, from the shrunken random intercepts in each site's packet.

    Sites in 08's NOT_POOLED set are skipped: MIMIC-all is a superset of MIMIC-anchoryears
    and, inside the main year window, reduces to exactly the same patients (701 at sepsis3,
    identical loglik), so drawing both would plot every one of those ICU units twice.

    A site whose packet has no random effects for this grouping factor contributes nothing
    to the unit panel. For the HOSPITAL panel it instead contributes one point taken from
    its health-system estimate: every site except NU is a single hospital, where the
    hospital effect and the site effect are the same quantity and lme4 correctly refuses to
    estimate a variance component for a one-level factor. Those points are drawn hollow and
    flagged in the CSV, so the panel shows the whole federation without implying that a
    single-hospital site contributed between-hospital information.
    """
    rows, missing = [], []
    for s in sites:
        if s in m08.NOT_POOLED:
            continue
        pkt = packets[s]
        m = pkt["per_site_model"]
        recs = [r for r in (pkt.get("per_site_random_effects") or [])
                if r.get("group") == group]
        if not recs:
            missing.append(s)
            continue
        for r in recs:
            icu = r.get("icu_type") if group == "location_name" else None
            single = icu if _icu_usable(m, icu) else None
            lp = ref_lp(pkt, s, icu_single=single)
            b, se = float(r["b"]), float(r["se"])
            if not np.isfinite(se):
                continue
            rows.append({
                "level": group, "group": group, "site": s,
                "label": f"{s}:{r['level']}", "unit": str(r["level"]),
                "icu_type": icu, "icu_basis": "own ICU type" if single else "site ICU mix",
                "n_patients": int(r.get("n_patients", 0)),
                "b_raw": np.nan, "b": b, "se": se, "shrinkage_weight": np.nan,
                "p": cum_p(lp, b),
                "lo": cum_p(lp, b - 1.96 * se),
                "hi": cum_p(lp, b + 1.96 * se),
                "basis": "shrunken random intercept", "pooled": True,
            })

    # Sites with no hospital random effects stand in with their health-system estimate --
    # but only a genuinely single-hospital site is LABELLED as one.
    filled, pending = [], []
    if group == "hospital_id" and not system.empty:
        have = {r["site"] for r in rows}
        for r in system.to_dict("records"):
            # Same NOT_POOLED skip as above: without it MIMIC-all and MIMIC-anchoryears both
            # contribute a stand-in point and the panel draws the same hospital twice.
            if r["site"] in have or r["site"] in m08.NOT_POOLED:
                continue
            st = level_status(packets[r["site"]], group)
            if st == "single":
                filled.append(r["site"])
                suffix, basis = " (single hospital)", "site intercept (single hospital)"
            else:
                pending.append(r["site"])
                suffix, basis = " (no hospital RE yet)", "site intercept (hospital RE unavailable)"
            rows.append({**r, "level": group, "group": group,
                         "label": f"{r['site']}{suffix}",
                         "unit": r["site"], "icu_type": None,
                         "icu_basis": "site ICU mix", "basis": basis})
    return pd.DataFrame(rows), {"missing_sites": missing, "filled_from_site": filled,
                                "pending_sites": pending}


# ══════════════════════════════════════════════════════════════════════════════
# The plot
# ══════════════════════════════════════════════════════════════════════════════
def _avg_p(df: pd.DataFrame) -> float:
    """Patient-weighted mean of the plotted probabilities."""
    w = df["n_patients"].to_numpy(float)
    if w.sum() <= 0:
        return float(df["p"].mean())
    return float((df["p"].to_numpy(float) * w).sum() / w.sum())


def draw_caterpillar(ax, df: pd.DataFrame, title: str, avg: float | None,
                     note: str = "", show_labels_upto: int = 22,
                     wrap: int = 64) -> None:
    """One caterpillar panel: groups ranked on x, risk-adjusted percent on y."""
    df = df.sort_values("p").reset_index(drop=True)
    x = np.arange(1, len(df) + 1)
    hollow = df["basis"].str.startswith("site intercept", na=False).to_numpy()

    for i, r in df.iterrows():
        c = m08.site_color(r["site"])
        ax.vlines(x[i], r["lo"], r["hi"], color=c, alpha=0.55, linewidth=1.6, zorder=2)
        ax.plot(x[i], r["p"], marker="o", markersize=5.5, zorder=3,
                color=c if not hollow[i] else "white",
                markeredgecolor=c, markeredgewidth=1.4)

    if avg is not None:
        ax.axhline(avg, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
        ax.annotate(f"average {avg:.1%}", xy=(0.995, avg), xycoords=("axes fraction", "data"),
                    ha="right", va="bottom", fontsize=7.5, color="#444444")

    ax.set_xlim(0.4, len(df) + 0.6)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel(f"adjusted P(vasopressin within {HOURS_WINDOW} h)", fontsize=8.5)
    if len(df) <= show_labels_upto:
        ax.set_xticks(x)
        ax.set_xticklabels(df["label"], rotation=90, fontsize=6.5)
        ax.set_xlabel("")
    else:
        ax.set_xticks([1, len(df)])
        ax.set_xticklabels(["lowest", "highest"], fontsize=7.5)
        ax.set_xlabel(f"{len(df)} groups, ranked by adjusted rate", fontsize=8)

    rng = f"{df['p'].min():.1%} to {df['p'].max():.1%}"
    # Notes carry the DL summary and the stand-in caveats and run long; wrap them rather
    # than letting the title overrun the axes in the side-by-side figure.
    sub = f"n = {len(df)};  range {rng}"
    if note:
        sub += "\n" + "\n".join(textwrap.wrap(note, wrap))
    ax.set_title(f"{title}\n{sub}", fontsize=9, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def site_legend(fig, sites: list) -> None:
    handles = [Line2D([], [], marker="o", linestyle="", markersize=5.5,
                      color=m08.site_color(s), label=s) for s in sites]
    handles.append(Line2D([], [], marker="o", linestyle="", markersize=5.5,
                          color="white", markeredgecolor="#777777",
                          label="stand-in: the site's own system effect"))
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)),
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))


# ══════════════════════════════════════════════════════════════════════════════
# Driver
# ══════════════════════════════════════════════════════════════════════════════
def run_cohort(cohort: str, model: str) -> None:
    print("\n" + "=" * 70
          + f"\n14 caterpillar variation - {cohort}  [{_av.describe(WINDOW, model)}]\n"
          + "=" * 70)
    res_dir = _av.model_dir(_av.cross_site_dir(DATA_ROOT, "results", cohort, WINDOW), model)
    plot_dir = _av.model_dir(_av.cross_site_dir(DATA_ROOT, "plots", cohort, WINDOW), model)
    res_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    packets = m08.load_packets(cohort, model)
    if not packets:
        print("  No usable packets — nothing to draw."); return
    print(f"  Federated packets: {sorted(packets)}")
    _re_ok = [s for s in sorted(packets) if packets[s].get("per_site_random_effects")]
    print(f"  Packets carrying per-level random effects: {_re_ok or 'none'}")
    if not _re_ok:
        print("    NOTE: no packet has them yet, so only the health-system panel can be "
              "drawn. Re-run 05 at each site to add them (the ICU-unit and hospital panels "
              "read `per_site_random_effects`).")

    for version, sites in m08.site_sets(packets).items():
        if not sites:
            continue
        suffix = "" if version == "clif" else f"_{version}"
        tag = _av.describe(WINDOW, model) + (" + MIMIC" if version != "clif" else "")
        print(f"\n  -- {version}: {sites}")

        sysdf, meta = system_rows(packets, sites)
        panels, frames = [], []
        for group, title, filetag in LEVELS:
            if group == "__site__":
                df, info = sysdf, {}
                note = (f"ICU mix averaged within each site; DL tau^2={meta['tau2']:.3f}, I^2={meta['I2']:.0%}, "
                        f"ICC={meta['icc']:.3f}, MHR={meta['mhr']:.2f}")
                if not meta["shrunk"]:
                    note += "  — tau^2 = 0, so raw effects are shown (no shrinkage)"
            else:
                df, info = group_rows(packets, sites, group, sysdf)
                note = ("each unit at its OWN ICU type" if group == "location_name"
                        else "ICU mix averaged within each site")
                if info.get("missing_sites") and group == "location_name":
                    note += ("; no unit-level RE from: "
                             + ", ".join(info["missing_sites"]))
                _bits = []
                if info.get("filled_from_site"):
                    _bits.append(f"{len(info['filled_from_site'])} single-hospital site(s) "
                                 f"shown as their system effect")
                if info.get("pending_sites"):
                    _bits.append(f"hospital random effects not yet in the packet for "
                                 f"{', '.join(info['pending_sites'])} — re-run 05 there")
                if _bits:
                    note += "; " + "; ".join(_bits) + " (hollow markers)"
            if df.empty:
                print(f"     {title:14s} skipped (no levels)")
                continue
            df = df.assign(cohort=cohort, model_arm=model, window=WINDOW,
                           hours_window=HOURS_WINDOW, version=version)
            frames.append(df)
            panels.append((df, title, filetag, note))
            print(f"     {title:14s} k={len(df):3d}  range {df['p'].min():.1%}–{df['p'].max():.1%}")

        if not panels:
            continue

        # Individual figures, one per level
        for df, title, filetag, note in panels:
            # Width grows with the number of groups so tick labels stay legible, but is capped:
            # past ~40 groups the labels are dropped anyway and a 22-inch PNG helps nobody.
            fig, ax = plt.subplots(
                figsize=(min(14.0, max(6.5, 0.26 * len(df) + 3.2)), 4.8))
            draw_caterpillar(ax, df, f"{title} — risk-adjusted vasopressin initiation",
                             _avg_p(df), note)
            fig.suptitle(f"{m05._COHORT_LABELS.get(cohort, cohort)}  [{tag}]",
                         fontsize=8.5, y=0.995, x=0.01, ha="left", color="#555555")
            site_legend(fig, sites)
            fig.tight_layout(rect=(0, 0.06, 1, 0.97))
            out = plot_dir / f"caterpillar_{filetag}_{cohort}{suffix}.png"
            fig.savefig(out, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"     Saved: {out.name}")

        # The three panels side by side
        fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 5.2))
        axes = np.atleast_1d(axes)
        for ax, (df, title, filetag, note) in zip(axes, panels):
            draw_caterpillar(ax, df, title, _avg_p(df), note,
                             show_labels_upto=14, wrap=52)
        fig.suptitle(
            f"Risk-adjusted vasopressin initiation within {HOURS_WINDOW} h, by nesting level"
            f"\n{m05._COHORT_LABELS.get(cohort, cohort)}  [{tag}]  •  reference patient",
            fontsize=10.5, fontweight="bold")
        site_legend(fig, sites)
        fig.tight_layout(rect=(0, 0.06, 1, 0.92))
        out = plot_dir / f"caterpillar_all_levels_{cohort}{suffix}.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"     Saved: {out.name}")

        # Tables
        allrows = pd.concat(frames, ignore_index=True)
        allrows.to_csv(res_dir / f"caterpillar_levels_{cohort}{suffix}.csv", index=False)
        summary = {
            "cohort": cohort, "model_arm": model, "window": WINDOW, "version": version,
            "hours_window": HOURS_WINDOW, "sites": sites,
            "reference_patient": m08._ref_patient_expected(),
            "system_dl": meta,
            "levels": {
                filetag: {
                    "k": int(len(df)),
                    "p_min": float(df["p"].min()), "p_max": float(df["p"].max()),
                    "p_median": float(df["p"].median()),
                    "p_weighted_mean": _avg_p(df),
                    "n_patients_total": int(df["n_patients"].sum()),
                    "note": note,
                } for df, _t, filetag, note in panels
            },
        }
        (res_dir / f"caterpillar_summary_{cohort}{suffix}.json").write_text(
            json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print(f"     Saved: caterpillar_levels_{cohort}{suffix}.csv + summary JSON")


def main() -> None:
    cohorts = (["sepsis3", "rhee", "rhee_clifpy"] if _args.cohort == "both" else [_args.cohort])
    failed = []
    for model in _av.resolve_model_arms(_args.model):
        m05._set_model_arm(model)
        print("\n" + "#" * 70)
        print(f"# MODEL ARM: {model} ({_av.MODEL_LABEL[model]})")
        print(f"# WINDOW:    {WINDOW} ({_av.window_label(WINDOW, m05._cfg)})")
        print(f"# OUTCOME:   vasopressin started within {HOURS_WINDOW} h of NE start")
        print("#" * 70)
        for c in cohorts:
            try:
                run_cohort(c, model)
            except Exception:
                import traceback
                print(f"ERROR running {c} [{model}]:")
                traceback.print_exc()
                failed.append(f"{c}/{model}")
    if failed:
        sys.exit(f"14: failed for cohort/arm(s): {failed}")


if __name__ == "__main__":
    main()
