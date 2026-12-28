#!/usr/bin/env python3
"""
04_epi_analysis.py

Epidemiological characterization of vasopressin use in septic shock.

Reads (PHI, local only):
  output/patient_level_data_<SITE>/cohort_<cohort>.parquet   (sepsis3 or rhee)
  output/patient_level_data_<SITE>/features.parquet          (union; filtered to cohort here)

Writes (site-specific, aggregate-only data leaves the site):
  output/upload_to_box_<SITE>/<cohort>/epi_analysis/   aggregate CSVs read by 07/12
  output/upload_to_box_<SITE>/<cohort>/plots/          every PNG/HTML figure (one folder)

GLM / ICU-type variation models → run 05_site_variation_analysis.py separately.

Analyses, in the order they run (each one is a checkpoint in the console log):
  0.5  Prior-vasopressin group: vaso-first vs NE-first-then-vaso vs never-vaso, NE/infection
       timing histogram, and a local-only PHI swimlane
  0    Cumulative incidence of vasopressin initiation by pre-vaso NEE bin
  1    KM survival curves by max NEE dose bin (0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0 μg/kg/min)
  1.5  KM survival curves: ever-vasopressin vs never-vasopressin
  2    NEE dose vs vasopressin use — binned proportion [B], hexbin [A], annotated [B_annotated],
       stratified by location [B_stratified], stacked by vaso state [C]
  2_D  NEE component drugs before vasopressin: stacked bar, per-drug dose contribution by hour
       and by NEE bin, pressor counts / combinations / doses, enrichment by hospital and ICU
       type, mortality comparison, strategy logistic regression, PSM and survival
  3    Boxplots of feature distributions by NEE bin × vaso status
  3_TOD Features at vasopressin initiation by time of day
  4a   Distribution of time-to-vasopressin initiation
  4d   Waiting time: hours above NEE/lactate/MAP thresholds before vasopressin
  4d_tod KM survival by time-of-day of vasopressin initiation
  5    Why start at low NEE? Patient profile [A/B/C], rate of change before initiation by
       quartile [D], time of day vs SOFA at initiation [E]
  dwell_time  How long clinicians hold each NE dose before changing it, and its MAP correlation

Then one final block writes the 15 federated-safe aggregate CSVs that 07/09/12 read.

Usage:
    uv run python code/04_epi_analysis.py                         # runs both sepsis3 and rhee
    uv run python code/04_epi_analysis.py --cohort rhee
    uv run python code/04_epi_analysis.py --cohort sepsis3 --site MIMIC
"""

import sys
import argparse
import shutil
import warnings
from pathlib import Path

import matplotlib
from scipy import stats as scipy_stats

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
import year_window as _yw
import analysis_variants as _av
import pipeline_log as plog
import small_cells as sc
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")


def savefig_robust(fig, path, retries: int = 5, delay: float = 2.0, **kwargs) -> None:
    """Wrapper around fig.savefig that retries on transient OSError (e.g. Box Drive locks)."""
    import time
    path = Path(path)
    for attempt in range(retries):
        try:
            fig.savefig(path, **kwargs)
            return
        except OSError as exc:
            if attempt < retries - 1:
                print(f"  savefig retry {attempt + 1}/{retries - 1} for {path.name}: {exc}")
                time.sleep(delay)
            else:
                raise


# ── configuration ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent

_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--site",   default=None,
                 help="Override SITE_NAME from config (e.g. MIMIC, UCMC)")
_ap.add_argument("--cohort", default="both",
                 choices=["sepsis3", "rhee", "rhee_clifpy", "both"],
                 help="Which cohort to analyse; 'both' (default) runs all three")
_av.add_window_arg(_ap)
_args, _passthrough_args = _ap.parse_known_args()

if _args.cohort == "both":
    import subprocess
    _failed = []
    for _c in ("sepsis3", "rhee", "rhee_clifpy"):
        _cmd = [sys.executable, __file__, "--cohort", _c]
        if _args.site:
            _cmd += ["--site", _args.site]
        _cmd += ["--window", _args.window]
        _cmd += _passthrough_args
        print(f"[04_epi_analysis] $ {' '.join(_cmd)}", flush=True)
        _result = subprocess.run(_cmd)
        if _result.returncode != 0:
            _failed.append(_c)
    # One cohort failing must not stop the others, nor look like a clean run (exit 1 below).
    if _failed:
        print(f"\n[04_epi_analysis] {len(_failed)} cohort(s) FAILED: {', '.join(_failed)}")

    # Combined KM: ever-vaso vs never-vaso for both cohorts on one plot
    print("\n[04_epi_analysis] Combined KM: ever-vaso vs never-vaso, sepsis3 vs rhee...")
    import importlib.util as _ilu
    _cfg_path = BASE_DIR / "config" / "config.py"
    _spec = _ilu.spec_from_file_location("clif_site_config", _cfg_path)
    _cfg_mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_cfg_mod)
    _site_name = _args.site if _args.site else getattr(_cfg_mod, "SITE_NAME", "UCMC")
    _out_root  = Path(getattr(_cfg_mod, "OUTPUT_ROOT", "."))
    _pl_dir    = _out_root / "output" / f"patient_level_data_{_site_name}"
    # The combined KM sits above the cohort level (it overlays all three cohorts), so it
    # gets the window tag in its folder name rather than a cohort directory of its own.
    _cc_dir    = (_out_root / "output" / f"upload_to_box_{_site_name}"
                  / f"plots{_av.file_suffix(_args.window)}")
    _cc_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as _plt_km
    import pandas as _pd_km
    from lifelines import KaplanMeierFitter as _KMF
    from lifelines.statistics import logrank_test as _lrt

    _feat_both = _pd_km.read_parquet(_pl_dir / "features.parquet")

    # solid = ever-vaso, dashed = never-vaso; red = sepsis3, blue = rhee, green = rhee_clifpy
    _KM_STYLE = {
        ("sepsis3",    1): ("#e15759", "-"),
        ("sepsis3",    0): ("#f28e2b", "--"),
        ("rhee",       1): ("#4e79a7", "-"),
        ("rhee",       0): ("#76b7b2", "--"),
        ("rhee_clifpy", 1): ("#59a14f", "-"),
        ("rhee_clifpy", 0): ("#8cd17d", "--"),
    }
    _KM_LABEL = {
        ("sepsis3",    1): "Sepsis-3 ever-vaso",
        ("sepsis3",    0): "Sepsis-3 never-vaso",
        ("rhee",       1): "Rhee ever-vaso",
        ("rhee",       0): "Rhee never-vaso",
        ("rhee_clifpy", 1): "Rhee-clifpy ever-vaso",
        ("rhee_clifpy", 0): "Rhee-clifpy never-vaso",
    }

    _fig_km, _ax_km = _plt_km.subplots(figsize=(10, 6))
    _lr_data = {}

    for _cn in ("sepsis3", "rhee", "rhee_clifpy"):
        _cfile = _pl_dir / f"cohort_{_cn}.parquet"
        if not _cfile.exists():
            print(f"  Skipping {_cn}: {_cfile} not found")
            continue
        _coh  = _pd_km.read_parquet(_cfile)
        # Same main-analysis year window as everything else (see code/year_window.py).
        _ymin_km, _ymax_km = _av.window_bounds(_args.window, _cfg_mod)
        _coh = _yw.apply_window(_coh, _ymin_km, _ymax_km, site=f"{_site_name}/{_cn}")[0]
        _feat = _feat_both[_feat_both["stay_id"].isin(set(_coh["stay_id"]))].copy()

        _pat_km = _feat.groupby("stay_id").agg(
            ever_vaso=("action_vaso", "max"),
            death_in_window=("death", "max"),
        ).reset_index()
        if "traj_hours" in _coh.columns:
            _pat_km = _pat_km.merge(_coh[["stay_id", "traj_hours"]], on="stay_id", how="left")
        else:
            _th = _feat.groupby("stay_id")["time_hour"].max().rename("traj_hours").reset_index()
            _pat_km = _pat_km.merge(_th, on="stay_id", how="left")
        _pat_km["death_in_window"] = _pat_km["death_in_window"].fillna(0).astype(int)

        for _ev in (1, 0):
            _sub = _pat_km[_pat_km["ever_vaso"] == _ev]
            if len(_sub) < 5:
                continue
            _col, _ls = _KM_STYLE[(_cn, _ev)]
            _kmf = _KMF()
            _kmf.fit(_sub["traj_hours"], event_observed=_sub["death_in_window"],
                     label=f"{_KM_LABEL[(_cn, _ev)]} (n={len(_sub):,})")
            _kmf.plot_survival_function(ax=_ax_km, ci_show=True, color=_col,
                                        linestyle=_ls, linewidth=2)
            _lr_data[(_cn, _ev)] = (_sub["traj_hours"].values,
                                    _sub["death_in_window"].values)

    _annots = []
    for _cn in ("sepsis3", "rhee", "rhee_clifpy"):
        if (_cn, 1) in _lr_data and (_cn, 0) in _lr_data:
            _t1, _e1 = _lr_data[(_cn, 1)]
            _t0, _e0 = _lr_data[(_cn, 0)]
            _lr = _lrt(_t1, _t0, event_observed_A=_e1, event_observed_B=_e0)
            _p  = _lr.p_value
            _annots.append(f"{_cn.title()} ever vs never: "
                           + ("p<0.001" if _p < 0.001 else f"p={_p:.3f}"))

    if _annots:
        _ax_km.text(0.98, 0.02, "\n".join(_annots),
                    transform=_ax_km.transAxes, ha="right", va="bottom", fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                              edgecolor="gray", alpha=0.8))
    _ax_km.set_xlabel("Hours from trajectory start", fontsize=12)
    _ax_km.set_ylabel("Survival probability", fontsize=12)
    _ax_km.set_title(
        f"{_site_name}: KM survival — ever vs never vasopressin\n"
        "Sepsis-3 (red/orange) vs Rhee (blue/teal)  |  solid = ever-vaso, dashed = never-vaso",
        fontsize=12,
    )
    _ax_km.set_xlim(0)
    _ax_km.set_ylim(0, 1.02)
    _ax_km.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    _fig_km.tight_layout()
    _out_km = _cc_dir / f"{_site_name.lower()}_km_evervaso_both_cohorts.png"
    _fig_km.savefig(_out_km, dpi=500, bbox_inches="tight")
    _plt_km.close(_fig_km)
    print(f"  Saved {_out_km.name}")

    raise SystemExit(1 if _failed else 0)


def _load_site_config():
    import importlib.util as _ilu
    cfg_path = BASE_DIR / "config" / "config.py"
    if not cfg_path.exists():
        return None
    spec = _ilu.spec_from_file_location("clif_site_config", cfg_path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_site_config()
if _cfg is None:
    raise SystemExit("ERROR: config/config.py not found.")
SITE_NAME   = _args.site   if _args.site   else getattr(_cfg, "SITE_NAME", "UCMC")
COHORT_NAME = _args.cohort
OUTPUT_ROOT = Path(getattr(_cfg, "OUTPUT_ROOT", "."))

PATIENT_LEVEL_DIR = OUTPUT_ROOT / "output" / f"patient_level_data_{SITE_NAME}"

# Year window for this run (config/config.py, code/year_window.py, code/analysis_variants.py).
# The extract keeps every year; this is where the figures in this script are restricted,
# matching 02's tables and 05's hazard models for the SAME --window value.
#   --window main  the config window (2019-2025)   -> <cohort>/
#   --window all   no restriction at all           -> <cohort>_allyears/
WINDOW = _args.window
YEAR_MIN, YEAR_MAX = _av.window_bounds(WINDOW, _cfg)
COHORT_DIR = _av.cohort_dir_name(COHORT_NAME, WINDOW)

OUT_DIR  = OUTPUT_ROOT / "output" / f"upload_to_box_{SITE_NAME}" / COHORT_DIR / "epi_analysis"
PLOT_DIR = OUT_DIR.parent / "plots"          # all figures for this site/cohort
# Figures with one point per patient stay on site (patient-level folder), never in the upload.
LOCAL_PLOT_DIR = PATIENT_LEVEL_DIR / "plots" / COHORT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_PLOT_DIR.mkdir(parents=True, exist_ok=True)

SITE_LOWER = SITE_NAME.lower()

# Checkpoints: this script is one long top-level sequence of analyses, so a failure gives a
# module-level traceback whose line number alone does not say which analysis was running.
# install_crash_reporter() appends the last checkpoint reached; the counter below is the
# number of checkpoints on the normal path (blocks that skip themselves make it read low).
plog.configure("04", total=26)
plog.install_crash_reporter()
plog.banner(
    f"04_epi_analysis.py - {SITE_NAME} / {COHORT_NAME} / window={WINDOW}",
    site=SITE_NAME, cohort=COHORT_NAME,
    window=f"{WINDOW} ({_av.window_label(WINDOW, _cfg)})",
    input=PATIENT_LEVEL_DIR, tables=OUT_DIR, figures=PLOT_DIR,
)
if plog.require_inputs(**{
    f"cohort_{COHORT_NAME}.parquet": PATIENT_LEVEL_DIR / f"cohort_{COHORT_NAME}.parquet",
    "features.parquet":              PATIENT_LEVEL_DIR / "features.parquet",
}):
    raise SystemExit(
        f"ERROR: 04 needs 01's output for {SITE_NAME}. Run 01_clif_extract.py (or "
        f"01b_mimic_extract.py) first, then check OUTPUT_ROOT / SITE_NAME in config/config.py."
    )
# Delete 04's previous tables and figures, so a crash below cannot leave them to be read as this
# run's. Both folders are 04's alone (02 and 05 write elsewhere in the cohort folder). After the
# input check, so a machine without this site's patient-level data never deletes anything.
for _d in (OUT_DIR, PLOT_DIR):
    if _d.exists():
        shutil.rmtree(_d)
    _d.mkdir(parents=True)

# Clip NEE at this value for visualizations (true max is a data artefact ~5001)
NEE_PLOT_CAP = 5.0

# Bins for Analysis 1 — edges and display labels
NEE_BIN_EDGES  = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, np.inf]
NEE_BIN_LABELS = ["<0.1", "0.1–0.2", "0.2–0.3", "0.3–0.5",
                  "0.5–0.7", "0.7–1.0", ">1.0"]

NE_NEE_THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5]

# NEE conversion factors: NEE = NE + EPI + PE/10 + DA/100 + VASO×2.5 + ANG×10
NEE_WEIGHTS = {
    "norepinephrine": 1.0,
    "epinephrine":    1.0,
    "phenylephrine":  0.1,
    "dopamine":       0.01,
    "vasopressin":    2.5,
    "angiotensin ii": 10.0,
}

PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
           "#59a14f", "#edc948", "#b07aa1"]

# ── load data ─────────────────────────────────────────────────────────────────
plog.checkpoint(f"Loading patient-level data (cohort={COHORT_NAME}, site={SITE_NAME})")
cohort   = pd.read_parquet(PATIENT_LEVEL_DIR / f"cohort_{COHORT_NAME}.parquet")
features = pd.read_parquet(PATIENT_LEVEL_DIR / "features.parquet")
# Filter features to this cohort's patients
features = features[features["stay_id"].isin(set(cohort["stay_id"]))].copy()
cohort, features, _, _ = _yw.filter_cohort_and_features(
    cohort, features, YEAR_MIN, YEAR_MAX, site=SITE_NAME
)
if cohort.empty:
    raise SystemExit(
        f"ERROR: no {COHORT_NAME} patients at {SITE_NAME} fall inside the analysis year "
        f"window {_av.window_label(WINDOW, _cfg)} (config/config.py)."
    )
print(f"  {len(cohort):,} patients, {len(features):,} patient-hours")

# traj_hours: UCMC clif_extract computes it; MIMIC stores trajectory_start/end instead
if "traj_hours" not in cohort.columns:
    if "trajectory_start" in cohort.columns and "trajectory_end" in cohort.columns:
        _ts = pd.to_datetime(cohort["trajectory_start"], utc=True)
        _te = pd.to_datetime(cohort["trajectory_end"],   utc=True)
        cohort["traj_hours"] = (
            (_te - _ts).dt.total_seconds() / 3600
        ).clip(lower=0).astype(int)
    else:
        cohort = cohort.merge(
            features.groupby("stay_id")["time_hour"].max()
                    .rename("traj_hours").reset_index(),
            on="stay_id", how="left",
        )

plog.checkpoint("Patient-level summaries (ever/never-vaso, prior-vaso group, mortality)")

# ── patient-level summaries ───────────────────────────────────────────────────
pat = features.groupby("stay_id").agg(
    max_nee       = ("nee",         "max"),
    mean_nee      = ("nee",         "mean"),
    mean_mbp      = ("mbp",         "mean"),
    mean_sofa     = ("sofa",        "mean"),
    max_lactate   = ("lactate",     "max"),
    ever_vaso     = ("action_vaso", "max"),
    ventil_ever   = ("ventil",      "max"),
    rrt_ever      = ("rrt",         "max"),
    steroid_ever  = ("steroid",     "max"),
).reset_index()

# "At initiation" = the clinical state in the HOUR BEFORE vasopressin started (hour t-1, where t is the first
# vasopressin hour): the information the clinician was looking at before acting. The first vasopressin hour
# itself already contains the vasopressin contribution to NEE and same-hour titration. first_vaso_hour stays t.
# Patients whose vasopressin starts in the first hour have no earlier hour (their *_at_init are missing).
_fv_hour = (features[features["action_vaso"] == 1].groupby("stay_id")["time_hour"].min()
            .rename("first_vaso_hour").reset_index())
_snap = features[["stay_id", "time_hour", "nee", "norepinephrine", "mbp", "sofa", "lactate",
                  "creatinine", "bun", "fluids", "ventil", "rrt", "steroid"]].copy()
_snap["first_vaso_hour"] = _snap["time_hour"] + 1          # the row of hour t-1, keyed to t
_snap = _snap.drop(columns=["time_hour"])
first_vaso = (
    _fv_hour.merge(_snap, on=["stay_id", "first_vaso_hour"], how="left")
    .rename(columns={
        "nee":            "nee_at_init",
        "norepinephrine": "ne_at_init",
        "mbp":            "mbp_at_init",
        "sofa":           "sofa_at_init",
        "lactate":        "lac_at_init",
        "creatinine":     "creatinine_at_init",
        "bun":            "bun_at_init",
        "fluids":         "fluids_at_init",
        "ventil":         "ventil_at_init",
        "rrt":            "rrt_at_init",
        "steroid":        "steroid_at_init",
    })
)

pat = pat.merge(first_vaso, on="stay_id", how="left")
_cohort_cols = ["stay_id", "hospital_death", "traj_hours",
                "age", "gender", "race", "weight",
                "sepsis_onset_sofa", "initial_lactate", "first_norepi_time"]
for _c in ["trajectory_start", "vaso_before_traj", "vaso_before_ne", "vaso_to_ne_hours",
           "first_vaso_time", "first_vaso_time_pretraj", "infection_dttm",
           "icu_los_days", "hospital_los_days", "traj_end_reason",
           "hospital_id", "hospital_type"]:   # hospital columns for vaso-category KM
    if _c in cohort.columns:
        _cohort_cols.append(_c)
pat = pat.merge(cohort[_cohort_cols], on="stay_id")
pat["gender_female"] = (pat["gender"] == "F").astype(float)

# Identify patients who received vasopressin before NE start
prior_vaso_ids = (
    set(pat.loc[pat["vaso_before_traj"] == 1, "stay_id"])
    if "vaso_before_traj" in pat.columns else set()
)
print(f"  {len(prior_vaso_ids):,} patients with vasopressin before NE start (prior-vaso group)")

# For prior-vaso patients, first_vaso_hour=0 is structurally misleading — vasopressin
# was running before NE start, but the hourly grid begins at t=0.  Clear it and the
# initiation-state features so analyses that use first_vaso_hour work cleanly.
if prior_vaso_ids:
    _pv = pat["stay_id"].isin(prior_vaso_ids)
    pat.loc[_pv, "first_vaso_hour"] = np.nan
    for _c in ["nee_at_init", "ne_at_init", "mbp_at_init", "sofa_at_init",
               "lac_at_init", "creatinine_at_init", "bun_at_init",
               "fluids_at_init", "ventil_at_init", "rrt_at_init", "steroid_at_init"]:
        if _c in pat.columns:
            pat.loc[_pv, _c] = np.nan

# Pre-vaso max NEE:
#   ever-vaso (NE-first)  → max NEE in hours strictly before first_vaso_hour
#   never-vaso            → max NEE over full trajectory
#   prior-vaso patients are excluded — no valid pre-vaso epoch on the grid
pre_vaso_nee = features[~features["stay_id"].isin(prior_vaso_ids)].merge(
    pat[["stay_id", "first_vaso_hour"]], on="stay_id", how="left"
)
pre_vaso_nee = pre_vaso_nee[
    pre_vaso_nee["first_vaso_hour"].isna() |
    (pre_vaso_nee["time_hour"] < pre_vaso_nee["first_vaso_hour"])
]
pre_vaso_max = pre_vaso_nee.groupby("stay_id")["nee"].max().rename("pre_vaso_max_nee")
pat = pat.merge(pre_vaso_max, on="stay_id", how="left")

# death_in_window: patient died within the 120h trajectory (vs. hospital_death which
# includes deaths after the window, incorrectly placed at t=120 in KM)
death_in_window = features.groupby("stay_id")["death"].max().rename("death_in_window")
pat = pat.merge(death_in_window, on="stay_id", how="left")
pat["death_in_window"] = pat["death_in_window"].fillna(0).astype(int)

# ── NEE at t=0 ────────────────────────────────────────────────────────────────
# Fixed baseline trait: the NEE-equivalent dose recorded at the FIRST hour of
# the trajectory (t=0 = NE start).  Using this instead of pre_vaso_max_nee for
# KM stratification avoids immortal time bias — pre_vaso_max_nee accumulates
# during the observation window and is undefined/0 for patients who got vaso at
# hour 0 or before, whereas nee_at_t0 is always available at the start.
_nee_t0 = (features[features["time_hour"] == 0][["stay_id", "nee"]]
           .rename(columns={"nee": "nee_at_t0"}))
pat = pat.merge(_nee_t0, on="stay_id", how="left")

pat["nee_t0_group"] = pd.cut(
    pat["nee_at_t0"],
    bins=NEE_BIN_EDGES,
    labels=NEE_BIN_LABELS,
    right=False,
    include_lowest=True,
)
pat["nee_t0_group"] = pd.Categorical(
    pat["nee_t0_group"], categories=NEE_BIN_LABELS, ordered=True
)

# ── Hospital vasopressin-use category ─────────────────────────────────────────
# Classify each hospital by the fraction of its patients who received
# vasopressin within the first 4 hours of NE start.  This is a fixed baseline
# trait (hospital-level) — it never changes over the observation window and
# introduces no immortal time bias in KM analyses.
#
#   early_vaso_hospital   : >50 % of patients receive vaso within 4 h
#   typical_vaso_hospital : 10–50 % receive vaso within 4 h
#   rare_vaso_hospital    : <10 % receive vaso within 4 h
_HOSP_CAT_ORDER  = ["early_vaso_hospital", "typical_vaso_hospital", "rare_vaso_hospital"]
_HOSP_CAT_LABELS = {
    "early_vaso_hospital":   ">50 % vaso ≤ 4 h (early-vaso hospital)",
    "typical_vaso_hospital": "10–50 % vaso ≤ 4 h (typical hospital)",
    "rare_vaso_hospital":    "<10 % vaso ≤ 4 h (rare-vaso hospital)",
}
if "hospital_id" in pat.columns and pat["hospital_id"].notna().any():
    _hs = (
        pat.groupby("hospital_id", observed=True)
        .apply(lambda g: pd.Series({
            "n_patients":    len(g),
            "n_early_vaso":  int(
                ((g["ever_vaso"] == 1) & (g["first_vaso_hour"].fillna(999) <= 4)).sum()
            ),
        }))
        .reset_index()
    )
    _hs["early_vaso_frac"] = _hs["n_early_vaso"] / _hs["n_patients"].clip(lower=1)
    _hs["hospital_vaso_category"] = _hs["early_vaso_frac"].apply(
        lambda f: ("early_vaso_hospital"   if f > 0.50 else
                   "typical_vaso_hospital" if f >= 0.10 else
                   "rare_vaso_hospital")
    )
    pat = pat.merge(_hs[["hospital_id", "hospital_vaso_category"]], on="hospital_id", how="left")
    _cat_counts = pat["hospital_vaso_category"].value_counts()
    print(f"  Hospital vaso categories: {_cat_counts.to_dict()}")
else:
    # Single-hospital site: treat it as "typical" so KM still runs
    pat["hospital_vaso_category"] = "typical_vaso_hospital"
    print("  No hospital_id values — all patients assigned typical_vaso_hospital")

# Approximate clock hour of vasopressin initiation.
# trajectory_start (exact) used if available; else first_norepi_time is a proxy
# (trajectory_start = first_norepi_time)
_ref_col = "trajectory_start" if "trajectory_start" in pat.columns else "first_norepi_time"
if _ref_col == "first_norepi_time":
    print("  Note: trajectory_start not in cohort — using first_norepi_time as clock-hour proxy")
_ref_dt  = pd.to_datetime(pat[_ref_col], utc=True, errors="coerce")
_fvh     = pat["first_vaso_hour"].fillna(0)
_vaso_clk = _ref_dt + pd.to_timedelta(_fvh.astype(float), unit="h")
pat["vaso_clock_hour"] = _vaso_clk.dt.hour.where(pat["ever_vaso"] == 1)

# NEE dose bins (Analysis 1 uses full-trajectory max_nee; Analysis 0 uses pre_vaso_max_nee)
pat["nee_dose_group"] = pd.cut(
    pat["max_nee"],
    bins=NEE_BIN_EDGES,
    labels=NEE_BIN_LABELS,
    right=False,
    include_lowest=True,
)
pat["nee_dose_group"] = pd.Categorical(
    pat["nee_dose_group"], categories=NEE_BIN_LABELS, ordered=True
)

pat["pre_vaso_nee_group"] = pd.cut(
    pat["pre_vaso_max_nee"],
    bins=NEE_BIN_EDGES,
    labels=NEE_BIN_LABELS,
    right=False,
    include_lowest=True,
)
pat["pre_vaso_nee_group"] = pd.Categorical(
    pat["pre_vaso_nee_group"], categories=NEE_BIN_LABELS, ordered=True
)

ever_vaso_ids  = set(pat.loc[pat["ever_vaso"] == 1, "stay_id"])
never_vaso_ids = set(pat.loc[pat["ever_vaso"] == 0, "stay_id"])
print(f"  {len(ever_vaso_ids):,} ever-vaso ({len(ever_vaso_ids)/len(cohort):.1%}), "
      f"{len(never_vaso_ids):,} never-vaso")

# ── Never-vaso mortality summary (for pressor strategy figure) ─────────────
_nv = pat[pat["ever_vaso"] == 0]
_nv_n    = len(_nv)
_nv_died = int(_nv["hospital_death"].sum()) if "hospital_death" in _nv.columns else 0
sc.suppress(pd.DataFrame([{
    "n_never_vaso": _nv_n,
    "n_died":       _nv_died,
    "n_survived":   _nv_n - _nv_died,
}]), ["n_never_vaso", "n_died", "n_survived"],      # died + survived = n: blank both together
    derived=["n_died", "n_survived"]).to_csv(OUT_DIR / "never_vaso_mortality.csv", index=False)
print(f"  Saved never_vaso_mortality.csv "
      f"({_nv_n:,} never-vaso: {_nv_n - _nv_died:,} survived, {_nv_died:,} died)")


# ── helpers ───────────────────────────────────────────────────────────────────
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test


def fmt_p(p):
    """Format p-value for annotation."""
    if p < 0.001:
        return "p<0.001"
    if p < 0.01:
        return f"p={p:.3f}"
    if p < 0.05:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


def bracket(ax, x1, x2, y_top, h_rel, text, fontsize=8.5):
    """Draw a significance bracket spanning x1→x2 at y_top; h_rel is tick height."""
    ax.plot([x1, x1, x2, x2], [y_top, y_top + h_rel, y_top + h_rel, y_top],
            lw=1.1, color="black", clip_on=False)
    ax.text((x1 + x2) / 2, y_top + h_rel * 1.3, text,
            ha="center", va="bottom", fontsize=fontsize)
def smd_continuous(a, b):
    a, b = a.dropna(), b.dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled_sd = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    return (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else 0.0


def smd_binary(a, b):
    a, b = a.dropna(), b.dropna()
    p1, p2  = a.mean(), b.mean()
    p_pool  = (a.sum() + b.sum()) / (len(a) + len(b))
    denom   = np.sqrt(p_pool * (1 - p_pool))
    return (p1 - p2) / denom if denom > 0 else 0.0


def mean_ci(df, col, group_col="rel_hour"):
    g = df.groupby(group_col)[col].agg(["mean", "sem"]).reset_index()
    g["ci_lo"] = g["mean"] - 1.96 * g["sem"]
    g["ci_hi"] = g["mean"] + 1.96 * g["sem"]
    return g


_KM_TICK_TIMES = [0, 24, 48, 72, 96, 120]


def _at_risk_counts(kmf, tick_times=_KM_TICK_TIMES):
    """Number at risk at each tick time from a fitted KaplanMeierFitter."""
    et = kmf.event_table
    n0 = int(et["at_risk"].iloc[0]) if len(et) else 0
    counts = []
    for t in tick_times:
        sub = et[et.index <= t]
        counts.append(int(sub["at_risk"].iloc[-1]) if len(sub) else n0)
    return counts


def _add_risk_table(ax_risk, group_risk, tick_times, xlim):
    """Populate a pre-created axes with the at-risk table (no x-tick labels).

    group_risk: list of (label, color, counts_at_ticks)
    """
    n_groups = len(group_risk)
    ax_risk.patch.set_visible(False)
    ax_risk.set_xlim(xlim)
    ax_risk.set_ylim(-0.6, n_groups + 0.4)
    label_x = -0.14
    ax_risk.text(label_x, n_groups + 0.1, "No. at risk",
                 transform=ax_risk.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=9, style="italic", color="#555",
                 clip_on=False)
    for gi, (label, color, counts) in enumerate(group_risk):
        y = n_groups - 1 - gi
        ax_risk.text(label_x, y, label,
                     transform=ax_risk.get_yaxis_transform(),
                     ha="right", va="center", fontsize=9, color=color,
                     fontweight="bold", clip_on=False)
        for t, cnt in zip(tick_times, counts):
            if cnt is not None:
                ax_risk.text(t, y, f"{cnt:,}", ha="center", va="center", fontsize=9)
    ax_risk.set_yticks([])
    ax_risk.set_xticks(tick_times)
    ax_risk.tick_params(axis="x", labelbottom=False, bottom=False)
    for spine in ax_risk.spines.values():
        spine.set_visible(False)


# =============================================================================
# Analysis 0.5: Who receives vasopressin before NE start?
# =============================================================================
plog.checkpoint("Analysis 0.5: Prior-vasopressin group characterization")

# ── Assign vasopressin timing group ──────────────────────────────────────────
if "vaso_before_traj" in pat.columns:
    pat["vaso_group"] = np.where(
        pat["vaso_before_traj"] == 1, "vaso_first",
        np.where(pat["ever_vaso"] == 1, "ne_first_then_vaso", "never_vaso"),
    )
else:
    pat["vaso_group"] = np.where(pat["ever_vaso"] == 1, "ne_first_then_vaso", "never_vaso")

_n_vf  = (pat["vaso_group"] == "vaso_first").sum()
_n_nfv = (pat["vaso_group"] == "ne_first_then_vaso").sum()
_n_nv  = (pat["vaso_group"] == "never_vaso").sum()
print(f"  vaso_first={_n_vf}  ne_first_then_vaso={_n_nfv}  never_vaso={_n_nv}")

# ── Comparison table ──────────────────────────────────────────────────────────
_tbl_vars_cont = {
    "age":               "Age (years)",
    "weight":            "Weight (kg)",
    "sepsis_onset_sofa": "SOFA at NE start",
    "initial_lactate":   "Lactate at NE start (mmol/L)",
    "traj_hours":        "Trajectory hours",
    "icu_los_days":      "ICU LOS (days)",
    "hospital_los_days": "Hospital LOS (days)",
}
_tbl_vars_bin = {
    "hospital_death": "Hospital mortality",
}

def _n_lbl(n):
    return f"n<{sc.MIN_CELL}" if sc.is_small(n) else f"n={n}"


_grp_specs_05 = [
    ("vaso_first",       f"Vaso first ({_n_lbl(_n_vf)})"),
    ("ne_first_then_vaso", f"NE first → vaso ({_n_lbl(_n_nfv)})"),
    ("never_vaso",       f"Never vaso ({_n_lbl(_n_nv)})"),
]
_grp_dfs_05 = {lbl: pat[pat["vaso_group"] == grp] for grp, lbl in _grp_specs_05}

_tbl_rows_05 = []
for var, label in _tbl_vars_cont.items():
    row = {"Variable": label}
    for lbl, gdf in _grp_dfs_05.items():
        col = gdf[var].dropna() if var in gdf.columns else pd.Series(dtype=float)
        if len(col) >= 2:
            row[lbl] = f"{col.median():.1f} [{col.quantile(0.25):.1f}–{col.quantile(0.75):.1f}]"
        else:
            row[lbl] = "—"
    _tbl_rows_05.append(row)

_SUPPRESS_K_05 = sc.MIN_CELL
for var, label in _tbl_vars_bin.items():
    row = {"Variable": label}
    for lbl, gdf in _grp_dfs_05.items():
        col = gdf[var].dropna() if var in gdf.columns else pd.Series(dtype=float)
        if len(gdf) < _SUPPRESS_K_05 or sc.is_small(col.sum()):
            row[lbl] = f"n<{_SUPPRESS_K_05}"
        elif len(col) > 0:
            row[lbl] = f"{col.mean():.1%} ({int(col.sum())}/{len(gdf)})"
        else:
            row[lbl] = "—"
    _tbl_rows_05.append(row)

if "traj_end_reason" in pat.columns:
    for _reason in ["death", "discharge", "hour_cap"]:
        row = {"Variable": f"  Trajectory end: {_reason}"}
        for lbl, gdf in _grp_dfs_05.items():
            if len(gdf) < _SUPPRESS_K_05:
                row[lbl] = f"n<{_SUPPRESS_K_05}"
            else:
                _col = gdf["traj_end_reason"].dropna() if "traj_end_reason" in gdf.columns else pd.Series()
                _n = int((_col == _reason).sum())
                _pct = _n / len(gdf) if len(gdf) > 0 else 0
                row[lbl] = f"n<{_SUPPRESS_K_05}" if sc.is_small(_n) else f"{_pct:.1%} ({_n})"
        _tbl_rows_05.append(row)

_compare_df_05 = pd.DataFrame(_tbl_rows_05)
_compare_df_05.to_csv(OUT_DIR / f"{SITE_LOWER}_analysis05_vaso_group_table.csv", index=False)

# ── Timing plot: drug starts relative to infection onset ──────────────────────
_has_timing = "infection_dttm" in pat.columns and "first_norepi_time" in pat.columns
if _has_timing:
    from scipy.stats import gaussian_kde as _kde

    _inf_dt = pd.to_datetime(pat["infection_dttm"], utc=True, errors="coerce").dt.tz_localize(None)
    _ne_dt  = pd.to_datetime(pat["first_norepi_time"], utc=True, errors="coerce").dt.tz_localize(None)
    pat["_h_ne_inf"]   = (_ne_dt - _inf_dt).dt.total_seconds() / 3600

    # NE-first-then-vaso: approximate vaso start from grid hour
    _nfv_mask = pat["vaso_group"] == "ne_first_then_vaso"
    pat["_h_vaso_inf"] = np.nan
    pat.loc[_nfv_mask, "_h_vaso_inf"] = (
        pat.loc[_nfv_mask, "_h_ne_inf"] + pat.loc[_nfv_mask, "first_vaso_hour"]
    )

    # Vaso-first: use the saved vasopressin timestamp.  Prefer
    # first_vaso_time_pretraj — the episode inside the 24 h window adjacent to
    # NE start — over first_vaso_time, which is the first vasopressin anywhere
    # in the hospitalization and may belong to an earlier, separate course.
    _fvt_col = ("first_vaso_time_pretraj"
                if "first_vaso_time_pretraj" in pat.columns
                else "first_vaso_time")
    if _fvt_col in pat.columns:
        _fvt = pd.to_datetime(pat[_fvt_col], utc=True, errors="coerce").dt.tz_localize(None)
        _vf_mask = pat["vaso_group"] == "vaso_first"
        pat.loc[_vf_mask, "_h_vaso_inf"] = (
            _fvt.loc[_vf_mask] - _inf_dt.loc[_vf_mask]
        ).dt.total_seconds() / 3600

    _XLIM   = (-72, 168)
    _BINS   = np.arange(_XLIM[0], _XLIM[1] + 4, 4)
    _X_KDE  = np.linspace(_XLIM[0], _XLIM[1], 400)
    _C_NE   = "#4e79a7"
    _C_VASO = "#f28e2b"

    fig05, axes05 = plt.subplots(1, 2, figsize=(14, 5))

    for ax05, grp_code, title05 in [
        (axes05[0], "ne_first_then_vaso", "NE-first → vasopressin"),
        (axes05[1], "vaso_first",         "Vasopressin-first → NE"),
    ]:
        _sub = pat[pat["vaso_group"] == grp_code]
        _ne_t   = _sub["_h_ne_inf"].dropna()
        _ne_t   = _ne_t[_ne_t.between(_XLIM[0], _XLIM[1])]
        _vaso_t = _sub["_h_vaso_inf"].dropna()
        _vaso_t = _vaso_t[_vaso_t.between(_XLIM[0], _XLIM[1])]

        if len(_ne_t) > 0:
            ax05.hist(_ne_t, bins=_BINS, alpha=0.45, color=_C_NE, density=True,
                      label=f"First NE (n={len(_ne_t)})")
        if len(_vaso_t) > 0:
            ax05.hist(_vaso_t, bins=_BINS, alpha=0.45, color=_C_VASO, density=True,
                      label=f"First vasopressin (n={len(_vaso_t)})")
        if len(_ne_t) > 5:
            ax05.plot(_X_KDE, _kde(_ne_t)(_X_KDE), color=_C_NE, linewidth=2)
        if len(_vaso_t) > 5:
            ax05.plot(_X_KDE, _kde(_vaso_t)(_X_KDE), color=_C_VASO, linewidth=2)

        ax05.axvline(0, color="black", linewidth=1.5, linestyle="--", label="Infection onset")
        ax05.set_xlabel("Hours relative to infection onset", fontsize=11)
        ax05.set_ylabel("Density", fontsize=11)
        ax05.set_title(f"{SITE_NAME}: {title05}\n(n={len(_sub):,})", fontsize=11)
        ax05.set_xlim(_XLIM)
        ax05.legend(fontsize=9)

    fig05.suptitle(
        "Timing of first NE and first vasopressin relative to infection onset",
        fontsize=12,
    )
    fig05.tight_layout()
    _timing_png = PLOT_DIR / f"{SITE_LOWER}_analysis05_ne_vaso_timing_infection.png"
    fig05.savefig(_timing_png, dpi=300, bbox_inches="tight")
    plt.close(fig05)
    print("  Saved timing plot")

    # ── Prior-vaso swimlane: per-patient NE vs vaso timing (PHI, local only) ──
    import io as _io
    import base64 as _b64
    _vf = pat[pat["vaso_group"] == "vaso_first"].copy()
    _vf = _vf.dropna(subset=["_h_vaso_inf", "_h_ne_inf"])
    if len(_vf) > 0:
        _vf = _vf.sort_values(["_h_vaso_inf", "_h_ne_inf"],
                               ascending=[True, True]).reset_index(drop=True)
        _n_vf_sw = len(_vf)
        _ne_t_sw   = _vf["_h_ne_inf"].values
        _vaso_t_sw = _vf["_h_vaso_inf"].values

        _fig_h_sw = max(8, min(22, _n_vf_sw * 0.016))
        _fig_sw, _ax_sw = plt.subplots(figsize=(13, _fig_h_sw))

        for _i in range(_n_vf_sw):
            _vt, _nt = _vaso_t_sw[_i], _ne_t_sw[_i]
            _lc = "#d62728" if _vt < _nt else "#2ca02c"
            _ax_sw.plot([_vt, _nt], [_i, _i],
                        color=_lc, linewidth=0.55, alpha=0.6, zorder=2)

        _ax_sw.scatter(_ne_t_sw, np.arange(_n_vf_sw),
                       marker="o", s=5, color="#2ca02c", zorder=4, alpha=0.75,
                       label="First NE dose")
        _ax_sw.scatter(_vaso_t_sw, np.arange(_n_vf_sw),
                       marker="*", s=16, color="#d62728", zorder=5, alpha=0.80,
                       label="First vasopressin dose")

        _ax_sw.axvline(0, color="black", linestyle="--", linewidth=1.5,
                       alpha=0.8, label="Infection onset (x = 0)")
        _ax_sw.set_yticks([])
        _ax_sw.set_xlabel("Hours relative to suspected infection onset (x = 0)", fontsize=11)
        _ax_sw.set_ylabel(
            f"Individual patients  (n={_n_vf_sw:,}, sorted by vasopressin start time)",
            fontsize=10,
        )
        _ax_sw.set_title(
            f"{SITE_NAME}: Prior-vasopressin group — NE and vasopressin timing relative to infection\n"
            f"(vaso_before_traj = 1; vasopressin in 24 h before NE start)  [{COHORT_NAME}]",
            fontsize=11,
        )
        _ax_sw.set_xlim(
            min(-72, float(_vaso_t_sw.min()) - 5),
            max(72, float(_ne_t_sw.max()) + 5),
        )
        _ax_sw.legend(fontsize=10, loc="upper right")
        _fig_sw.tight_layout()

        # Encode directly from memory — avoids any file I/O round-trip
        _sw_buf = _io.BytesIO()
        _fig_sw.savefig(_sw_buf, dpi=150, bbox_inches="tight", format="png")
        _sw_buf.seek(0)

        # PHI — per-patient rows: save locally only, never to upload_to_box
        PATIENT_LEVEL_DIR.mkdir(parents=True, exist_ok=True)
        _sw_path = PATIENT_LEVEL_DIR / f"{SITE_LOWER}_prior_vaso_swimlane_{COHORT_NAME}.png"
        with open(_sw_path, "wb") as _fh:
            _fh.write(_sw_buf.read())
        plt.close(_fig_sw)
        print(f"  Saved swimlane (local only — PHI): {_n_vf_sw:,} patients → {_sw_path}")

    # ── HTML report (embeds both the population timing plot and the swimlane) ──
    with open(_timing_png, "rb") as _fh:
        _img_b64 = _b64.b64encode(_fh.read()).decode()

    # Swimlane is PHI (per-patient rows) — omitted from this shared HTML report.
    # The PNG is saved locally to PATIENT_LEVEL_DIR for local review only.
    _sw_section = ""

    _tbl_html = _compare_df_05.to_html(index=False, border=0, classes="tbl")
    _html_05 = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>{SITE_NAME} — Vasopressin vs NE Timing ({COHORT_NAME})</title>
<style>
  body{{font-family:Arial,sans-serif;margin:2em;max-width:1400px}}
  h1{{color:#333}}h2{{color:#555;margin-top:2em}}
  .tbl{{border-collapse:collapse;width:100%;margin-bottom:1.5em}}
  .tbl th,.tbl td{{border:1px solid #ccc;padding:8px 14px;text-align:left}}
  .tbl th{{background:#4e79a7;color:#fff}}
  .tbl tr:nth-child(even){{background:#f5f5f5}}
  p.meta{{color:#777;font-size:.9em}}
</style></head><body>
<h1>{SITE_NAME} — Who Receives Vasopressin Before NE?</h1>
<p class="meta">Cohort: {COHORT_NAME} &nbsp;|&nbsp;
  Vaso-first: {_n_lbl(_n_vf)} &nbsp;|&nbsp;
  NE-first → vaso: {_n_lbl(_n_nfv)} &nbsp;|&nbsp;
  Never-vaso: {_n_lbl(_n_nv)}</p>
<h2>Group comparison (median [IQR] or % (n/N))</h2>
{_tbl_html}
<h2>Population-level timing of drug starts relative to infection onset (x = 0)</h2>
<img src="data:image/png;base64,{_img_b64}" style="max-width:100%;border:1px solid #ddd">
{_sw_section}
</body></html>"""

    _html_path_05 = PLOT_DIR / f"{SITE_LOWER}_analysis05_prior_vaso.html"
    _html_path_05.write_text(_html_05, encoding="utf-8")
    print(f"  Saved {_html_path_05.name}")

    # ── Aggregate timing histogram for multisite pooled plot ─────────────────
    _TIMING_BINS = np.arange(-72, 170, 2)   # 2-hour bins covering −72 to +168 h
    _timing_rows = []
    for _grp_codes, _grp_label in [
        (["ne_first_then_vaso", "never_vaso"], "no_prior_vaso"),
        (["vaso_first"],                        "prior_vaso"),
    ]:
        _sub_g = pat[pat["vaso_group"].isin(_grp_codes)]
        _n_total_g = len(_sub_g)
        if sc.is_small(_n_total_g):
            continue
        for _evt_col, _evt_label in [("_h_ne_inf", "ne_start"), ("_h_vaso_inf", "vaso_start")]:
            _vals_g = _sub_g[_evt_col].dropna()
            _vals_g = _vals_g[_vals_g.between(-72, 168)]
            _counts_g, _edges_g = np.histogram(_vals_g, bins=_TIMING_BINS)
            for _i, _cnt in enumerate(_counts_g):
                _timing_rows.append({
                    "group":          _grp_label,
                    "event":          _evt_label,
                    "bin_left_hour":  float(_edges_g[_i]),
                    "bin_right_hour": float(_edges_g[_i + 1]),
                    "count":          int(_cnt),
                    "n_patients":     _n_total_g,
                })
    sc.suppress(pd.DataFrame(_timing_rows), ["count"]).to_csv(
        OUT_DIR / "timing_infection_hist.csv", index=False)
    print("  Saved timing_infection_hist.csv")
else:
    print("  Timing plot skipped — infection_dttm not available in cohort parquet")
    print("  Re-run 01_clif_extract.py to generate updated cohort files with infection_dttm.")

print("  Saved analysis0.5")

# =============================================================================
# Analysis 0: Cumulative incidence of vasopressin initiation by pre-vaso NEE bin
# =============================================================================
plog.checkpoint("Analysis 0: Time-to-vasopressin initiation by pre-vaso NEE bin")

# Event time  = first_vaso_hour for initiators
# Censor time = traj_hours for never-vaso patients
# Binning     = pre_vaso_max_nee (max NEE before vaso started, or full traj for never-vaso)
# Prior-vaso patients are excluded: their first_vaso_hour is NaN and pre_vaso_nee_group undefined
km0 = pat[~pat["stay_id"].isin(prior_vaso_ids)][
    ["stay_id", "ever_vaso", "first_vaso_hour", "traj_hours", "pre_vaso_nee_group"]
].copy()
km0["event_time"] = np.where(
    km0["ever_vaso"] == 1,
    km0["first_vaso_hour"],
    km0["traj_hours"],
)
km0["event"] = km0["ever_vaso"].astype(int)

_km0_groups = [(grp, km0[km0["pre_vaso_nee_group"] == grp]) for grp in NEE_BIN_LABELS
               if len(km0[km0["pre_vaso_nee_group"] == grp]) >= 5]
_n_grps0 = len(_km0_groups)
fig, (ax, ax_risk) = plt.subplots(
    2, 1, figsize=(11, 6.5 + 0.35 * _n_grps0),
    gridspec_kw={"height_ratios": [4, 0.5 + 0.35 * _n_grps0], "hspace": 0.12},
)

_risk0 = []
for i, (grp, sub) in enumerate(_km0_groups):
    n_init = int(sub["event"].sum())
    kmf = KaplanMeierFitter()
    kmf.fit(sub["event_time"], event_observed=sub["event"])
    sf    = kmf.survival_function_["KM_estimate"]
    ci_lo = kmf.confidence_interval_["KM_estimate_lower_0.95"]
    ci_hi = kmf.confidence_interval_["KM_estimate_upper_0.95"]
    ax.fill_between(sf.index, 1 - ci_hi, 1 - ci_lo, alpha=0.12, color=PALETTE[i])
    ax.step(sf.index, 1 - sf, where="post", color=PALETTE[i], linewidth=2,
            label=f"{grp} μg/kg/min  (n={len(sub)}, {n_init} initiated)")
    _risk0.append((f"{grp} μg/kg/min", PALETTE[i], _at_risk_counts(kmf)))

ax.set_ylabel("Cumulative proportion started on vasopressin", fontsize=12)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_title(
    f"{SITE_NAME}: Time to vasopressin initiation by pre-vaso max NEE bin\n"
    f"(event = vaso start; censored at trajectory end; binned by NEE before vaso)",
    fontsize=12,
)
ax.set_xticks(_KM_TICK_TIMES)
ax.set_xlim(0)
ax.set_ylim(0)
ax.set_xlabel("Hours from trajectory start", fontsize=12)
ax.tick_params(axis="x", labelsize=9)
ax.legend(title="Pre-vaso max NEE", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)

_add_risk_table(ax_risk, _risk0, _KM_TICK_TIMES, ax.get_xlim())
fig.tight_layout()
fig.subplots_adjust(left=0.18)
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis0_time_to_vaso_by_nee.png",
            dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis0")

# =============================================================================
# Analysis 1: Kaplan–Meier by max NEE dose bin
# =============================================================================
plog.checkpoint("Analysis 1: KM by pre-vaso NEE dose bin")

_km1_groups = [(grp, pat[pat["pre_vaso_nee_group"] == grp]) for grp in NEE_BIN_LABELS
               if len(pat[pat["pre_vaso_nee_group"] == grp]) >= 5]
_n_grps1 = len(_km1_groups)
fig, (ax, ax_risk) = plt.subplots(
    2, 1, figsize=(11, 6.5 + 0.35 * _n_grps1),
    gridspec_kw={"height_ratios": [4, 0.5 + 0.35 * _n_grps1], "hspace": 0.12},
)

_risk1 = []
for i, (grp, sub) in enumerate(_km1_groups):
    kmf = KaplanMeierFitter()
    kmf.fit(sub["traj_hours"], event_observed=sub["death_in_window"],
            label=f"{grp} μg/kg/min (n={len(sub)})")
    kmf.plot_survival_function(ax=ax, ci_show=True, color=PALETTE[i], linewidth=2)
    _risk1.append((f"{grp} μg/kg/min", PALETTE[i], _at_risk_counts(kmf)))

_lr1_dat = pat[["pre_vaso_nee_group", "traj_hours", "death_in_window"]].dropna(subset=["pre_vaso_nee_group"])
_lr1_res = multivariate_logrank_test(_lr1_dat["traj_hours"], _lr1_dat["pre_vaso_nee_group"], _lr1_dat["death_in_window"])
ax.text(0.98, 0.02, f"Log-rank {fmt_p(_lr1_res.p_value)}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8))
ax.set_xlabel("Hours from trajectory start", fontsize=12)
ax.set_ylabel("Survival probability", fontsize=12)
ax.set_title(f"{SITE_NAME}: Kaplan–Meier survival by pre-vaso max NEE dose", fontsize=13)
ax.set_xticks(_KM_TICK_TIMES)
ax.tick_params(axis="x", labelsize=9)
ax.set_xlim(0)
ax.set_ylim(0, 1.02)
ax.legend(title="Pre-vaso max NEE bin", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)

_add_risk_table(ax_risk, _risk1, _KM_TICK_TIMES, ax.get_xlim())
fig.tight_layout()
fig.subplots_adjust(left=0.18)
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis1_km_nee_dose.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis1")

# =============================================================================
# Analysis 1.5: Kaplan–Meier ever-vaso vs never-vaso
# =============================================================================
plog.checkpoint("Analysis 1.5: KM ever-vaso vs never-vaso")

fig, (ax, ax_risk) = plt.subplots(
    2, 1, figsize=(9, 7),
    gridspec_kw={"height_ratios": [4, 1.3], "hspace": 0.12},
)

_risk15 = []
for label, mask, color in [
    ("Ever vasopressin",  pat["ever_vaso"] == 1, PALETTE[2]),
    ("Never vasopressin", pat["ever_vaso"] == 0, PALETTE[0]),
]:
    sub = pat[mask]
    kmf = KaplanMeierFitter()
    kmf.fit(sub["traj_hours"], event_observed=sub["death_in_window"],
            label=f"{label} (n={len(sub):,})")
    kmf.plot_survival_function(ax=ax, ci_show=True, color=color, linewidth=2.5)
    _risk15.append((label, color, _at_risk_counts(kmf)))

_ev15 = pat[pat["ever_vaso"] == 1]
_nv15 = pat[pat["ever_vaso"] == 0]
_lr15 = logrank_test(_ev15["traj_hours"], _nv15["traj_hours"],
                     event_observed_A=_ev15["death_in_window"],
                     event_observed_B=_nv15["death_in_window"])
ax.text(0.98, 0.02, f"Log-rank {fmt_p(_lr15.p_value)}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.8))
ax.set_xlabel("Hours from trajectory start", fontsize=12)
ax.set_ylabel("Survival probability", fontsize=12)
ax.set_title(f"{SITE_NAME}: Kaplan–Meier — ever vs never vasopressin", fontsize=13)
ax.set_xticks(_KM_TICK_TIMES)
ax.tick_params(axis="x", labelsize=9)
ax.set_xlim(0)
ax.set_ylim(0, 1.02)
ax.legend(fontsize=11)

_add_risk_table(ax_risk, _risk15, _KM_TICK_TIMES, ax.get_xlim())
fig.tight_layout()
fig.subplots_adjust(left=0.18)
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis1_5_km_evervaso.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis1_5")

# =============================================================================
# Analysis 2: NEE dose vs vasopressin use
# =============================================================================
plog.checkpoint("Analysis 2: NEE dose vs vaso use")

scat = features[["nee", "action_vaso"]].copy()
scat["nee_clipped"] = scat["nee"].clip(upper=NEE_PLOT_CAP)

# ── B: binned proportion with Wilson 95% CI ───────────────────────────────────
bin_edges = np.arange(0, NEE_PLOT_CAP + 0.05, 0.1)
scat["nee_bin"] = pd.cut(scat["nee_clipped"], bins=bin_edges)
binned = (scat.groupby("nee_bin", observed=True)["action_vaso"]
          .agg(["sum", "count"]).reset_index())
binned = binned[binned["count"] >= 20]
binned["prop"] = binned["sum"] / binned["count"]
z = 1.96
n, p = binned["count"].values, binned["prop"].values
denom = 1 + z**2 / n
centre = p + z**2 / (2 * n)
spread = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
binned["ci_lo"] = np.maximum((centre - spread) / denom, 0.0)
binned["ci_hi"] = np.minimum((centre + spread) / denom, 1.0)
binned["x"] = binned["nee_bin"].apply(lambda b: (b.left + b.right) / 2)

fig, ax = plt.subplots(figsize=(11, 5))
ax.errorbar(
    binned["x"], binned["prop"],
    yerr=[np.maximum(binned["prop"] - binned["ci_lo"], 0),
          np.maximum(binned["ci_hi"] - binned["prop"], 0)],
    fmt="o", color=PALETTE[0], ecolor="#aaaaaa", capsize=3, markersize=5,
)
ax.set_xlabel("NEE dose bin midpoint (μg/kg/min, bin width = 0.1)", fontsize=11)
ax.set_ylabel("Proportion of patient-hours on vasopressin", fontsize=11)
ax.set_title(f"{SITE_NAME}: Proportion on vasopressin by NEE dose (≥20 obs per bin, Wilson 95% CI)",
             fontsize=12)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2_B.png", dpi=500)
plt.close(fig)
print("  Saved analysis2_B")

# ── 2A: proportion of patients ever on vasopressin by pre-vaso max NEE bin ───
plog.checkpoint("Analysis 2A: proportion ever on vasopressin by NEE bin")
_pat_2a = (
    pat.groupby("pre_vaso_nee_group", observed=True, sort=True)
    .agg(n_total=("stay_id", "count"), n_vaso=("ever_vaso", "sum"))
    .reset_index()
)
_pat_2a = _pat_2a[_pat_2a["n_total"] >= 5].copy()
_pat_2a["prop"] = _pat_2a["n_vaso"] / _pat_2a["n_total"]
_z2a = 1.96
_n2a, _p2a = _pat_2a["n_total"].values.astype(float), _pat_2a["prop"].values
_den2a = 1 + _z2a**2 / _n2a
_cen2a = _p2a + _z2a**2 / (2 * _n2a)
_spr2a = _z2a * np.sqrt(_p2a * (1 - _p2a) / _n2a + _z2a**2 / (4 * _n2a**2))
_pat_2a["ci_lo"] = np.maximum((_cen2a - _spr2a) / _den2a, 0.0)
_pat_2a["ci_hi"] = np.minimum((_cen2a + _spr2a) / _den2a, 1.0)

_x2a = np.arange(len(_pat_2a))
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(_x2a, _pat_2a["prop"], color=PALETTE[0], alpha=0.8, width=0.6)
ax.errorbar(
    _x2a, _pat_2a["prop"],
    yerr=[np.maximum(_pat_2a["prop"] - _pat_2a["ci_lo"], 0),
          np.maximum(_pat_2a["ci_hi"] - _pat_2a["prop"], 0)],
    fmt="none", ecolor="black", capsize=4,
)
ax.set_xticks(_x2a)
ax.set_xticklabels(
    [f"{g}\nn={int(r.n_total):,}" for g, r in zip(_pat_2a["pre_vaso_nee_group"], _pat_2a.itertuples())],
    rotation=30, ha="right",
)
ax.set_xlabel("Pre-vaso max NEE bin (μg/kg/min)", fontsize=11)
ax.set_ylabel("Proportion of patients ever on vasopressin", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_ylim(0)
ax.set_title(
    f"{SITE_NAME}: Proportion of patients ever on vasopressin by pre-vaso max NEE bin\n"
    f"(patient-level; Wilson 95% CI; annotated with n per bin)",
    fontsize=12,
)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2_A.png", dpi=500)
plt.close(fig)
print("  Saved analysis2_A")

# ── 2B_annotated: same as 2B with obs count annotated on each point ──────────
plog.checkpoint("Analysis 2B_annotated: annotating n obs on the 2B plot")
fig, ax = plt.subplots(figsize=(11, 5))
ax.errorbar(
    binned["x"], binned["prop"],
    yerr=[np.maximum(binned["prop"] - binned["ci_lo"], 0),
          np.maximum(binned["ci_hi"] - binned["prop"], 0)],
    fmt="o", color=PALETTE[0], ecolor="#aaaaaa", capsize=3, markersize=5,
)
for _, _row in binned.iterrows():
    ax.annotate(
        f"n={int(_row['count']):,}", (_row["x"], _row["prop"]),
        textcoords="offset points", xytext=(0, 8),
        ha="center", fontsize=6, color="#555555",
    )
ax.set_xlabel("NEE dose bin midpoint (μg/kg/min, bin width = 0.1)", fontsize=11)
ax.set_ylabel("Proportion of patient-hours on vasopressin", fontsize=11)
ax.set_title(
    f"{SITE_NAME}: Proportion on vasopressin by NEE dose (n patient-hours per bin)",
    fontsize=12,
)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2_B_annotated.png", dpi=500)
plt.close(fig)
print("  Saved analysis2_B_annotated")

# ── 2B_stratified: proportion on vaso by NEE bin, coloured by location ───────
plog.checkpoint("Analysis 2B_stratified: proportion on vaso by NEE, by location")

# Requires location_type / location_category in cohort
_loc_col = None
for _c in ["location_type", "location_category"]:
    if _c in cohort.columns:
        _loc_col = _c
        break

if _loc_col is not None:
    _loc_pat = pat.merge(cohort[["stay_id", _loc_col]], on="stay_id", how="left")
    _loc_pat[_loc_col] = _loc_pat[_loc_col].fillna("unknown")
    _loc_groups = sorted(_loc_pat[_loc_col].unique())
    _loc_colors = PALETTE[:len(_loc_groups)]

    fig, ax = plt.subplots(figsize=(11, 5))
    _z = 1.96
    for _lg, _lc in zip(_loc_groups, _loc_colors):
        _lp = _loc_pat[_loc_pat[_loc_col] == _lg]
        _feat_loc = features[features["stay_id"].isin(_lp["stay_id"])].copy()
        _feat_loc["nee_clipped"] = _feat_loc["nee"].clip(upper=NEE_PLOT_CAP)
        _feat_loc["nee_bin"] = pd.cut(_feat_loc["nee_clipped"], bins=bin_edges)
        _bl = (_feat_loc.groupby("nee_bin", observed=True)["action_vaso"]
               .agg(["sum", "count"]).reset_index())
        _bl = _bl[_bl["count"] >= 10]
        _bl["prop"] = _bl["sum"] / _bl["count"]
        _bl["x"] = _bl["nee_bin"].apply(lambda b: (b.left + b.right) / 2)
        _n_a = _bl["count"].values.astype(float)
        _p_a = _bl["prop"].values
        _den = 1 + _z**2 / _n_a
        _cen = _p_a + _z**2 / (2 * _n_a)
        _spr = _z * np.sqrt(_p_a * (1 - _p_a) / _n_a + _z**2 / (4 * _n_a**2))
        _ci_lo = np.maximum((_cen - _spr) / _den, 0.0)
        _ci_hi = np.minimum((_cen + _spr) / _den, 1.0)
        ax.errorbar(
            _bl["x"], _bl["prop"],
            yerr=[np.maximum(_bl["prop"] - _ci_lo, 0), np.maximum(_ci_hi - _bl["prop"], 0)],
            fmt="o", color=_lc, ecolor=_lc, capsize=3, markersize=5, alpha=0.85,
            label=f"{_lg} (n={len(_lp):,})",
        )

    ax.set_xlabel("NEE dose bin midpoint (μg/kg/min)", fontsize=11)
    ax.set_ylabel("Proportion of patient-hours on vasopressin", fontsize=11)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(title=_loc_col, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    ax.set_title(
        f"{SITE_NAME}: Proportion on vasopressin by NEE dose, stratified by {_loc_col}",
        fontsize=12,
    )
    fig.tight_layout()
    savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2B_stratified.png",
                dpi=500, bbox_inches="tight")
    plt.close(fig)
    print("  Saved analysis2B_stratified")
else:
    print("  Skipped analysis2B_stratified (location_type/location_category not in cohort)")

# ── C: Stacked bar — patient-hours by NEE × vasopressin state ─────────────────
plog.checkpoint("Analysis 2_C: stacked bar by NEE bin and vaso state")

# Hour-level classification (based on this hour's state, not overall patient fate):
#   never_on  — action_vaso == 0 AND never been on vaso yet (cummax == 0) → grey
#   on_vaso   — action_vaso == 1 (currently on vaso this hour)            → blue
#   came_off  — action_vaso == 0 BUT was on vaso at an earlier hour       → red
feat_2c = features[["stay_id", "time_hour", "nee", "action_vaso"]].copy()
feat_2c = feat_2c.sort_values(["stay_id", "time_hour"])
feat_2c["cummax_vaso"] = feat_2c.groupby("stay_id")["action_vaso"].cummax()

feat_2c["vaso_state"] = "never_on"   # grey default
feat_2c.loc[feat_2c["action_vaso"] == 1, "vaso_state"] = "on_vaso"    # blue
feat_2c.loc[
    (feat_2c["action_vaso"] == 0) & (feat_2c["cummax_vaso"] == 1),
    "vaso_state"
] = "came_off"                                                          # red

feat_2c["nee_clipped"] = feat_2c["nee"].clip(upper=NEE_PLOT_CAP)
bin_edges_2c = np.arange(0, NEE_PLOT_CAP + 0.05, 0.1)
feat_2c["nee_bin"] = pd.cut(feat_2c["nee_clipped"], bins=bin_edges_2c)

binned_2c = (
    feat_2c.groupby(["nee_bin", "vaso_state"], observed=True)
    .size().unstack(fill_value=0).reset_index()
)
for _cat in ["never_on", "on_vaso", "came_off"]:
    if _cat not in binned_2c.columns:
        binned_2c[_cat] = 0

binned_2c["total"] = binned_2c[["never_on", "on_vaso", "came_off"]].sum(axis=1)
binned_2c = binned_2c[binned_2c["total"] >= 20]
binned_2c["prop_never_on"] = binned_2c["never_on"]  / binned_2c["total"]
binned_2c["prop_on_vaso"]  = binned_2c["on_vaso"]   / binned_2c["total"]
binned_2c["prop_came_off"] = binned_2c["came_off"]  / binned_2c["total"]
binned_2c["x"] = binned_2c["nee_bin"].apply(lambda b: (b.left + b.right) / 2)

fig, ax = plt.subplots(figsize=(11, 5))
_w = 0.09
ax.bar(binned_2c["x"], binned_2c["prop_never_on"],
       width=_w, color="lightgrey", label="Not on vaso, never been on",
       align="center")
ax.bar(binned_2c["x"], binned_2c["prop_on_vaso"],
       bottom=binned_2c["prop_never_on"],
       width=_w, color=PALETTE[0], label="On vasopressin this hour",
       align="center")
ax.bar(binned_2c["x"], binned_2c["prop_came_off"],
       bottom=binned_2c["prop_never_on"] + binned_2c["prop_on_vaso"],
       width=_w, color=PALETTE[2], label="Was on vaso, came off",
       align="center")

ax.set_xlabel("NEE dose bin midpoint (μg/kg/min, bin width = 0.1)", fontsize=11)
ax.set_ylabel("Proportion of patient-hours", fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.set_xlim(left=0)
ax.set_ylim(0, 1)
ax.set_title(
    f"{SITE_NAME}: Patient-hours by NEE dose and vasopressin state  (≥20 obs per bin)\n"
    f"grey = never been on vaso  |  blue = on vaso this hour  |  red = was on vaso, came off",
    fontsize=12,
)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2_C.png", dpi=500)
plt.close(fig)
print("  Saved analysis2_C")

# =============================================================================
# Analysis 2_D: NEE component drugs stacked bar — proportion of patients on
#   each drug by hour BEFORE vasopressin initiation (vaso patients only).
#   X-axis = hour relative to vaso start (negative), y-axis = proportion.
# =============================================================================
plog.checkpoint("Analysis 2_D: NEE component drugs pre-vaso stacked bar")

_COMP_COLS = ["norepinephrine", "epinephrine", "phenylephrine", "dopamine", "angiotensin ii"]
_COMP_LABELS = ["Norepinephrine", "Epinephrine", "Phenylephrine", "Dopamine", "Angiotensin II"]
_COMP_COLORS = [PALETTE[0], PALETTE[2], PALETTE[1], PALETTE[3], PALETTE[4]]

# Check which component columns exist in features
_comp_avail = [c for c in _COMP_COLS if c in features.columns]

# ── Pressor strategy x vasopressin receipt x outcome crosstab ─────────────────
# One row per (vasopressin received, survived/died, mutually exclusive pressor
# combination). The combination is defined over each patient's pre-vasopressin window --
# the hours before their first vasopressin hour, or the whole trajectory for patients who
# never received it -- so the same categories apply to both groups. A patient falls in
# exactly one combination, so the four blocks partition every NE-initiating patient.
_PS_MIN_CELL = sc.MIN_CELL
# Dose-floor variants of the same crosstab. None keeps every NE initiator; a float keeps only
# patients whose PEAK NEE during the pre-vasopressin window exceeded that value -- i.e. whose
# shock was severe enough to reach that dose before the vasopressin decision was made. The
# peak is taken over the pre-vasopressin window, not the whole trajectory, because post-
# vasopressin NEE is itself affected by vasopressin and so cannot define pre-decision
# severity. A patient started on vasopressin in their first hour has no pre-vasopressin
# window and therefore cannot clear any floor; such patients drop out of the restricted
# variants by construction.
_PS_DOSE_VARIANTS = [(None, "pressor_strategy_outcome_crosstab.csv"),
                     (0.15, "pressor_strategy_outcome_crosstab_nee015.csv")]
_ps_vcol = "vaso_dose" if "vaso_dose" in features.columns else None
if _ps_vcol and _comp_avail and "hospital_death" in pat.columns:
    _ps_cols = ["stay_id", "time_hour", _ps_vcol] + _comp_avail
    _ps_has_nee = "nee" in features.columns
    if _ps_has_nee:
        _ps_cols = _ps_cols + ["nee"]
    _ps_f = features[_ps_cols].copy()
    _ps_first = _ps_f.loc[_ps_f[_ps_vcol] > 0].groupby("stay_id")["time_hour"].min()
    _ps_f["_vstart"] = _ps_f["stay_id"].map(_ps_first)
    _ps_pre = _ps_f[_ps_f["_vstart"].isna() | (_ps_f["time_hour"] < _ps_f["_vstart"])]

    _ps_used = _ps_pre.groupby("stay_id")[_comp_avail].max() > 0
    _ps_peak = _ps_pre.groupby("stay_id")["nee"].max() if _ps_has_nee else None
    _ps_non_ne = [c for c in _comp_avail if c != "norepinephrine"]
    _ps_k = _ps_used[_ps_non_ne].sum(axis=1) if _ps_non_ne else 0

    def _ps_label(sid):
        k = int(_ps_k.loc[sid]) if _ps_non_ne else 0
        if k == 0:
            return "NE only"
        if k == 1:
            drug = next(c for c in _ps_non_ne if bool(_ps_used.loc[sid, c]))
            return f"NE + {drug}"
        return "NE + >=2 others"

    _ps_cat = pd.Series({sid: _ps_label(sid) for sid in _ps_used.index}, name="combination")
    _ps_base = (pat[["stay_id", "ever_vaso", "hospital_death"]]
                .merge(_ps_cat.rename_axis("stay_id").reset_index(), on="stay_id", how="left"))
    _ps_base["combination"] = _ps_base["combination"].fillna("NE only")
    _ps_base["vaso_group"] = np.where(_ps_base["ever_vaso"] == 1, "vasopressin", "no_vasopressin")
    _ps_base["outcome"] = np.where(_ps_base["hospital_death"] == 1, "died", "survived")

    for _ps_floor, _ps_fname in _PS_DOSE_VARIANTS:
        if _ps_floor is not None and not _ps_has_nee:
            print(f"  SKIP {_ps_fname}: features has no nee column")
            continue
        if _ps_floor is None:
            _ps = _ps_base
        else:
            _ps_ok = set(_ps_peak.index[_ps_peak > _ps_floor])
            _ps = _ps_base[_ps_base["stay_id"].isin(_ps_ok)]
        _ps_total = len(_ps)
        if _ps_total == 0:
            print(f"  SKIP {_ps_fname}: no patients above the dose floor")
            continue
        _ps_rows = []
        for (_vg, _oc, _cb), _g in _ps.groupby(["vaso_group", "outcome", "combination"]):
            _n = len(_g)
            _ps_rows.append({
                "vaso_group": _vg, "outcome": _oc, "combination": _cb,
                "n_patients": _n if _n >= _PS_MIN_CELL else None,
                "n_suppressed": None if _n >= _PS_MIN_CELL else 1,
                "pct_of_all": round(100 * _n / _ps_total, 2) if _n >= _PS_MIN_CELL and _ps_total else None,
                "n_all_ne_initiating": _ps_total,
                "nee_floor": _ps_floor,
            })
        pd.DataFrame(_ps_rows).sort_values(["vaso_group", "outcome", "combination"]).to_csv(
            OUT_DIR / _ps_fname, index=False)
        _ps_kept = sum(1 for r in _ps_rows if r["n_patients"] is not None)
        _ps_desc = "all NE initiators" if _ps_floor is None else f"peak pre-vaso NEE > {_ps_floor}"
        print(f"  Saved {_ps_fname} "
              f"({_ps_kept} of {len(_ps_rows)} cells >= {_PS_MIN_CELL}; "
              f"{_ps_total:,} patients; {_ps_desc})")
else:
    print("  SKIP pressor_strategy_outcome_crosstab.csv: need vaso_dose, pressor components "
          "and hospital_death")
_comp_labels_avail = [_COMP_LABELS[_COMP_COLS.index(c)] for c in _comp_avail]
_comp_colors_avail = [_COMP_COLORS[_COMP_COLS.index(c)] for c in _comp_avail]

if _comp_avail and len(ever_vaso_ids) > 0:
    _fv = features[features["stay_id"].isin(ever_vaso_ids)].merge(
        pat[["stay_id", "first_vaso_hour"]], on="stay_id"
    ).copy()
    # Hours before vaso initiation only (rel_hour < 0)
    _fv["rel_hour"] = _fv["time_hour"] - _fv["first_vaso_hour"]
    _pre = _fv[(_fv["rel_hour"] >= -24) & (_fv["rel_hour"] < 0)].copy()

    if len(_pre) > 0:
        _WINDOW_PRE = 24
        _prop_rows = []
        for _rh in range(-_WINDOW_PRE, 0):
            _slice = _pre[_pre["rel_hour"] == _rh]
            _n = len(_slice)
            if _n == 0:
                continue
            _row = {"rel_hour": _rh, "n": _n}
            for _c in _comp_avail:
                _row[_c] = (_slice[_c] > 0).mean()
            _prop_rows.append(_row)
        _prop_df = pd.DataFrame(_prop_rows)

        fig, ax = plt.subplots(figsize=(12, 5))
        # Full-height lightgrey background = "no vasopressor" visible above drug stacks
        ax.bar(_prop_df["rel_hour"], np.ones(len(_prop_df)), width=0.85,
               color="lightgrey", label="No vasopressor")
        _bottom = np.zeros(len(_prop_df))
        for _c, _lbl, _clr in zip(_comp_avail, _comp_labels_avail, _comp_colors_avail):
            _vals = _prop_df[_c].values
            ax.bar(_prop_df["rel_hour"], _vals, bottom=_bottom,
                   width=0.85, color=_clr, label=_lbl)
            _bottom = _bottom + _vals

        ax.set_xlabel("Hours before vasopressin initiation (0 = vaso start)", fontsize=11)
        ax.set_ylabel("Proportion of patients", fontsize=11)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_xlim(-_WINDOW_PRE - 0.5, -0.5)
        ax.set_ylim(0, 1.0)
        ax.axvline(-1, color="black", linestyle="--", linewidth=1, alpha=0.5,
                   label="Hour before vaso start")
        ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
        ax.set_title(
            f"{SITE_NAME}: Vasopressor drug mix in 24h before vasopressin initiation\n"
            f"(ever-vaso patients, n={len(ever_vaso_ids):,}; stacked = proportion on each drug per hour)",
            fontsize=12,
        )
        fig.tight_layout()
        savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2D_nee_components_prevaso.png",
                    dpi=500, bbox_inches="tight")
        plt.close(fig)
        print("  Saved analysis2D_nee_components_prevaso")

        # ── 2D_dose: mean NEE-equivalent contribution by rel_hour (same x-axis) ─
        plog.checkpoint("Analysis 2D_dose: mean NEE-equivalent contribution vs rel_hour")
        _dose_time_rows = []
        for _rh in range(-_WINDOW_PRE, 0):
            _s = _pre[_pre["rel_hour"] == _rh]
            if len(_s) == 0:
                continue
            _rd = {"rel_hour": _rh, "n": len(_s)}
            for _c in _comp_avail:
                _rd[f"nee_{_c}"] = _s[_c].mean() * NEE_WEIGHTS.get(_c, 1.0)
            _dose_time_rows.append(_rd)
        _dose_time_df = pd.DataFrame(_dose_time_rows)

        if len(_dose_time_df) > 0:
            fig, ax = plt.subplots(figsize=(12, 5))
            _bot_d = np.zeros(len(_dose_time_df))
            for _c, _lbl, _clr in zip(_comp_avail, _comp_labels_avail, _comp_colors_avail):
                _vals_d = _dose_time_df[f"nee_{_c}"].values
                ax.bar(_dose_time_df["rel_hour"], _vals_d, bottom=_bot_d,
                       width=0.85, color=_clr, label=_lbl)
                _bot_d = _bot_d + _vals_d
            ax.set_xlabel("Hours before vasopressin initiation (0 = vaso start)", fontsize=11)
            ax.set_ylabel("Mean NEE-equivalent contribution (μg/kg/min)", fontsize=11)
            ax.set_xlim(-_WINDOW_PRE - 0.5, -0.5)
            ax.set_ylim(bottom=0)
            ax.axvline(-1, color="black", linestyle="--", linewidth=1, alpha=0.5)
            ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
            ax.set_title(
                f"{SITE_NAME}: Mean NEE-equivalent contribution per drug in 24h before vasopressin initiation\n"
                f"(ever-vaso patients, n={len(ever_vaso_ids):,}; stacked; weights: NE×1, EPI×1, PE×0.1, DA×0.01, ANG×10)",
                fontsize=12,
            )
            fig.tight_layout()
            savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2D_dose_prevaso.png",
                        dpi=500, bbox_inches="tight")
            plt.close(fig)
            print("  Saved analysis2D_dose_prevaso")

            # Federated-safe aggregate backing the plot above (per-hour n + mean
            # NEE-equivalent contribution per drug) — lets the coordinating site
            # pool this across sites the same n-weighted way it already pools the
            # KM curves, instead of only ever showing this PNG per-site.
            _dose_time_df.loc[~sc.is_small(_dose_time_df["n"]),
                              ["rel_hour", "n"] + [f"nee_{_c}" for _c in _comp_avail]].to_csv(
                OUT_DIR / "dose_contribution_by_hour.csv", index=False
            )
            print("  Saved dose_contribution_by_hour.csv")

            # ── Pressor count / dose distribution in the FULL pre-vaso window
            # (NE start -> vaso start; unlike the 24h-window plot above, this
            # isn't clipped to the last 24h — it's the entire trajectory before
            # vaso start). "Distinct pressor count" = how many of _comp_avail
            # (including NE itself) a patient was ever dosed on (>0) at any
            # hour in that window, not necessarily concurrently.
            plog.checkpoint("Analysis 2D_pressor_summary: pressor count, dose, "
                            "enrichment, mortality, PSM and survival before vaso")
            _MIN_CELL = sc.MIN_CELL  # suppress cells derived from fewer than this many patients/patient-hours
            _full_pre = _fv[_fv["rel_hour"] < 0]
            if len(_full_pre) > 0:
                _drug_used_per_pt = _full_pre.groupby("stay_id")[_comp_avail].apply(lambda d: (d > 0).any())
                _n_drugs_per_pt = _drug_used_per_pt.sum(axis=1)
                _n_pt = len(_n_drugs_per_pt)
                _ok_n = _n_pt >= _MIN_CELL
                pd.DataFrame([{
                    "n_ever_vaso": _n_pt,
                    "mean_n_pressors": float(_n_drugs_per_pt.mean()) if _ok_n else None,
                    "sd_n_pressors": float(_n_drugs_per_pt.std()) if _ok_n else None,
                    "median_n_pressors": float(_n_drugs_per_pt.median()) if _ok_n else None,
                    "q25_n_pressors": float(_n_drugs_per_pt.quantile(0.25)) if _ok_n else None,
                    "q75_n_pressors": float(_n_drugs_per_pt.quantile(0.75)) if _ok_n else None,
                }]).to_csv(OUT_DIR / "pressor_count_summary.csv", index=False)

                _count_rows = []
                for _k in range(1, len(_comp_avail) + 1):
                    _cnt = int((_n_drugs_per_pt == _k).sum())
                    _ok_k = _cnt >= _MIN_CELL and _ok_n
                    _count_rows.append({
                        "n_pressors": _k, "n_total": _n_pt,
                        "n_patients": _cnt if _ok_k else None,
                        "pct": round(_cnt / _n_pt * 100, 1) if _ok_k else None,
                    })
                pd.DataFrame(_count_rows).to_csv(OUT_DIR / "pressor_count_distribution.csv", index=False)

                # ── Which non-NE drug(s) make up each pressor-count level ──────────
                # e.g. of patients on exactly 2 pressors (NE + 1 other), what % had
                # each specific other drug — marginal presence, so at k=2 the drugs'
                # percentages are mutually exclusive (~sum to 100%), while at k>=3
                # they overlap (a patient on 3 pressors counts toward 2 drugs' %).
                _non_ne_drugs = [c for c in _comp_avail if c != "norepinephrine"]
                _combo_rows = []
                for _k in range(2, len(_comp_avail) + 1):
                    _mask_k = _n_drugs_per_pt == _k
                    _n_at_k = int(_mask_k.sum())
                    if _n_at_k < _MIN_CELL:
                        continue
                    for _c in _non_ne_drugs:
                        _n_with = int(_drug_used_per_pt.loc[_mask_k, _c].sum())
                        _ok_combo = _n_with >= _MIN_CELL
                        _combo_rows.append({
                            "n_pressors": _k, "drug": _c, "n_total_at_k": _n_at_k,
                            "n_with_drug": _n_with if _ok_combo else None,
                            "pct": round(_n_with / _n_at_k * 100, 1) if _ok_combo else None,
                        })
                pd.DataFrame(_combo_rows).to_csv(OUT_DIR / "pressor_combo_breakdown.csv", index=False)

                _dose_rows = []
                for _c in _comp_avail:
                    if _c == "norepinephrine":
                        continue
                    _vals = _full_pre.loc[_full_pre[_c] > 0, _c]
                    _n_hrs = len(_vals)
                    _ok_c = _n_hrs >= _MIN_CELL
                    _dose_rows.append({
                        "drug": _c, "n_patient_hours": _n_hrs,
                        "mean": float(_vals.mean()) if _ok_c else None,
                        "sd": float(_vals.std()) if _ok_c else None,
                        "median": float(_vals.median()) if _ok_c else None,
                        "q25": float(_vals.quantile(0.25)) if _ok_c else None,
                        "q75": float(_vals.quantile(0.75)) if _ok_c else None,
                    })
                sc.suppress(pd.DataFrame(_dose_rows), ["n_patient_hours"]).to_csv(
                    OUT_DIR / "pressor_dose_distribution.csv", index=False)
                print("  Saved pressor_count_summary.csv, pressor_count_distribution.csv, "
                      "pressor_combo_breakdown.csv, pressor_dose_distribution.csv")

                # ── Mortality: other pressor before vaso vs direct (NE only) ─────────
                if "hospital_death" in pat.columns:
                    _mort_df = (
                        _drug_used_per_pt.reset_index()
                        .merge(pat[["stay_id", "hospital_death"]], on="stay_id", how="left")
                    )
                    _non_ne = [c for c in _comp_avail if c != "norepinephrine"]
                    _used_other = _mort_df[_non_ne].any(axis=1) if _non_ne else pd.Series(False, index=_mort_df.index)
                    _mort_rows = []
                    for _gl, _mask in [
                        ("other_pressor_before_vaso", _used_other),
                        ("direct_to_vaso",            ~_used_other),
                    ]:
                        _sub = _mort_df.loc[_mask, "hospital_death"]
                        _n, _nd = len(_sub), int(_sub.sum())
                        _ok = _n >= _MIN_CELL
                        _mort_rows.append({
                            "group": _gl, "drug": None,
                            "n_patients": _n  if _ok else None,
                            "n_deaths":   _nd if _ok else None,
                            "mortality_pct": round(_nd / _n * 100, 1) if (_ok and _n > 0) else None,
                        })
                    for _c in _non_ne:
                        _sub = _mort_df.loc[_mort_df[_c], "hospital_death"]
                        _n, _nd = len(_sub), int(_sub.sum())
                        _ok = _n >= _MIN_CELL
                        _mort_rows.append({
                            "group": "drug_specific", "drug": _c,
                            "n_patients": _n  if _ok else None,
                            "n_deaths":   _nd if _ok else None,
                            "mortality_pct": round(_nd / _n * 100, 1) if (_ok and _n > 0) else None,
                        })
                    sc.suppress(pd.DataFrame(_mort_rows), ["n_patients", "n_deaths"], ["mortality_pct"]).to_csv(
                        OUT_DIR / "pressor_mortality_comparison.csv", index=False)
                    print("  Saved pressor_mortality_comparison.csv")

                # ── Pressor enrichment by hospital type ─────────────────────
                _non_ne_enrich = [c for c in _comp_avail if c != "norepinephrine"]
                _ht_src = (
                    pat[["stay_id", "hospital_type"]] if "hospital_type" in pat.columns
                    else cohort[["stay_id", "hospital_type"]] if "hospital_type" in cohort.columns
                    else None
                )
                if _ht_src is not None:
                    _enrich_ht = (
                        _drug_used_per_pt.reset_index()
                        .merge(_ht_src, on="stay_id", how="left")
                    )
                    _enrich_ht["_other"] = (
                        _enrich_ht[_non_ne_enrich].any(axis=1) if _non_ne_enrich
                        else pd.Series(False, index=_enrich_ht.index)
                    )
                    _enrich_ht_rows = []
                    for _ht, _g in _enrich_ht.groupby("hospital_type", dropna=True):
                        _n, _no = len(_g), int(_g["_other"].sum())
                        _ok = _n >= _MIN_CELL
                        _enrich_ht_rows.append({
                            "hospital_type": _ht,
                            "n_ever_vaso": _n if _ok else None,
                            "n_other_pressor": _no if _ok else None,
                            "pct_other_pressor": round(_no / _n * 100, 1) if (_ok and _n > 0) else None,
                        })
                    sc.suppress(pd.DataFrame(_enrich_ht_rows), ["n_ever_vaso", "n_other_pressor"],
                                ["pct_other_pressor"]).to_csv(
                        OUT_DIR / "pressor_enrichment_by_hospital_type.csv", index=False
                    )
                    print("  Saved pressor_enrichment_by_hospital_type.csv")

                # ── Pressor enrichment by ICU type ───────────────────────────
                _loc_col_e = next(
                    (c for c in ["location_type", "location_category"]
                     if c in pat.columns or c in cohort.columns), None
                )
                if _loc_col_e:
                    _loc_src_e = (
                        pat[["stay_id", _loc_col_e]] if _loc_col_e in pat.columns
                        else cohort[["stay_id", _loc_col_e]]
                    )
                    _enrich_icu = (
                        _drug_used_per_pt.reset_index()
                        .merge(_loc_src_e, on="stay_id", how="left")
                    )
                    _enrich_icu["_other"] = (
                        _enrich_icu[_non_ne_enrich].any(axis=1) if _non_ne_enrich
                        else pd.Series(False, index=_enrich_icu.index)
                    )
                    _enrich_icu_rows = []
                    for _icu, _g in _enrich_icu.groupby(_loc_col_e, dropna=True):
                        _n, _no = len(_g), int(_g["_other"].sum())
                        _ok = _n >= _MIN_CELL
                        _enrich_icu_rows.append({
                            "icu_type": str(_icu),
                            "n_ever_vaso": _n if _ok else None,
                            "n_other_pressor": _no if _ok else None,
                            "pct_other_pressor": round(_no / _n * 100, 1) if (_ok and _n > 0) else None,
                        })
                    sc.suppress(pd.DataFrame(_enrich_icu_rows), ["n_ever_vaso", "n_other_pressor"],
                                ["pct_other_pressor"]).to_csv(
                        OUT_DIR / "pressor_enrichment_by_icu_type.csv", index=False
                    )
                    print("  Saved pressor_enrichment_by_icu_type.csv")

                # ── Mortality × pressor strategy × stratum cross-tab ─────────
                if "hospital_death" in pat.columns:
                    _mort_src = pat[["stay_id", "hospital_death"]]
                    _enrich_mort_rows = []
                    _strat_pairs = [
                        (True,  "other_pressor_before_vaso"),
                        (False, "direct_to_vaso"),
                    ]

                    if _ht_src is not None:
                        _eht_m = (
                            _drug_used_per_pt.reset_index()
                            .merge(_ht_src, on="stay_id", how="left")
                            .merge(_mort_src, on="stay_id", how="left")
                        )
                        _eht_m["_other"] = (
                            _eht_m[_non_ne_enrich].any(axis=1) if _non_ne_enrich
                            else pd.Series(False, index=_eht_m.index)
                        )
                        for _ht_v, _gp in _eht_m.groupby("hospital_type", dropna=True):
                            for _is_oth, _strat_lbl in _strat_pairs:
                                _gs = _gp[_gp["_other"] == _is_oth]
                                _n, _nd = len(_gs), int(_gs["hospital_death"].sum())
                                _ok = _n >= _MIN_CELL
                                _enrich_mort_rows.append({
                                    "stratum_type": "hospital_type",
                                    "stratum": str(_ht_v),
                                    "pressor_strategy": _strat_lbl,
                                    "n_ever_vaso": _n if _ok else None,
                                    "n_deaths": _nd if _ok else None,
                                    "mortality_pct": round(_nd / _n * 100, 1) if (_ok and _n > 0) else None,
                                })

                    if _loc_col_e:
                        _eicu_m = (
                            _drug_used_per_pt.reset_index()
                            .merge(_loc_src_e, on="stay_id", how="left")
                            .merge(_mort_src, on="stay_id", how="left")
                        )
                        _eicu_m["_other"] = (
                            _eicu_m[_non_ne_enrich].any(axis=1) if _non_ne_enrich
                            else pd.Series(False, index=_eicu_m.index)
                        )
                        for _icu_v, _gp in _eicu_m.groupby(_loc_col_e, dropna=True):
                            for _is_oth, _strat_lbl in _strat_pairs:
                                _gs = _gp[_gp["_other"] == _is_oth]
                                _n, _nd = len(_gs), int(_gs["hospital_death"].sum())
                                _ok = _n >= _MIN_CELL
                                _enrich_mort_rows.append({
                                    "stratum_type": "icu_type",
                                    "stratum": str(_icu_v),
                                    "pressor_strategy": _strat_lbl,
                                    "n_ever_vaso": _n if _ok else None,
                                    "n_deaths": _nd if _ok else None,
                                    "mortality_pct": round(_nd / _n * 100, 1) if (_ok and _n > 0) else None,
                                })

                    if _enrich_mort_rows:
                        sc.suppress(pd.DataFrame(_enrich_mort_rows), ["n_ever_vaso", "n_deaths"],
                                    ["mortality_pct"]).to_csv(
                            OUT_DIR / "pressor_enrichment_mortality.csv", index=False
                        )
                        print("  Saved pressor_enrichment_mortality.csv")

                # ── Adjusted logistic regression + propensity score matching ──
                # Tests whether "other pressor before vaso" is independently
                # associated with mortality after adjusting for severity
                # (severity-at-initiation confounders).
                try:
                    import statsmodels.api as _sm_psm

                    # ── Build shared analytic dataset ───────────────────────
                    _adf_reset = _drug_used_per_pt.reset_index()
                    _adf = _adf_reset[["stay_id"]].copy()
                    _adf["other_pressor"] = (
                        _adf_reset[_non_ne_enrich].any(axis=1).astype(int)
                        if _non_ne_enrich else 0
                    )
                    _adf_cont = [c for c in ["sofa_at_init", "ne_at_init",
                                             "mbp_at_init", "lac_at_init", "age"]
                                 if c in pat.columns]
                    _adf = _adf.merge(
                        pat[["stay_id", "hospital_death"] + _adf_cont],
                        on="stay_id", how="left",
                    )
                    if _ht_src is not None:
                        _adf = _adf.merge(_ht_src, on="stay_id", how="left")
                    if _loc_col_e:
                        _adf = _adf.merge(_loc_src_e, on="stay_id", how="left")

                    # Dummy-encode categorical confounders
                    _cat_dummy_cols: list = []
                    for _cat_c, _pfx in [("hospital_type", "ht"), (_loc_col_e, "icu")]:
                        if _cat_c and _cat_c in _adf.columns:
                            _dums = pd.get_dummies(
                                _adf[_cat_c], prefix=_pfx, drop_first=True, dtype=float
                            )
                            _adf = pd.concat([_adf, _dums], axis=1)
                            _cat_dummy_cols += list(_dums.columns)

                    _adf_clean = _adf.dropna(
                        subset=["other_pressor", "hospital_death"] + _adf_cont
                    ).reset_index(drop=True)

                    # Drop dummy columns that are near-constant in the analytic sample
                    # (fewer than _MIN_CELL positives or negatives) — these cause
                    # quasi-complete separation and a PerfectSeparationError in statsmodels.
                    _safe_dummies = [
                        c for c in _cat_dummy_cols
                        if _MIN_CELL <= int(_adf_clean[c].fillna(0).sum()) <= len(_adf_clean) - _MIN_CELL
                    ]
                    _all_cov = _adf_cont + _safe_dummies
                    _ok_var = _adf_clean["other_pressor"].nunique() == 2
                    _ok_n   = len(_adf_clean) >= 2 * _MIN_CELL

                    # ── Adjusted logistic regression ────────────────────────
                    if _ok_var and _ok_n:
                        _X_lr = _sm_psm.add_constant(
                            _adf_clean[["other_pressor"] + _all_cov]
                            .astype(float).fillna(0)
                        )
                        _mod_lr = _sm_psm.Logit(
                            _adf_clean["hospital_death"].astype(float), _X_lr
                        ).fit(disp=False, maxiter=200)
                        _c_lr  = _mod_lr.params["other_pressor"]
                        _se_lr = _mod_lr.bse["other_pressor"]
                        _pv_lr = float(_mod_lr.pvalues["other_pressor"])
                        pd.DataFrame([{
                            "n_obs":       int(_mod_lr.nobs),
                            "or_est":      round(float(np.exp(_c_lr)), 3),
                            "or_lo":       round(float(np.exp(_c_lr - 1.96 * _se_lr)), 3),
                            "or_hi":       round(float(np.exp(_c_lr + 1.96 * _se_lr)), 3),
                            "pval":        round(_pv_lr, 4),
                            "covariates":  "; ".join(_all_cov),
                        }]).to_csv(
                            OUT_DIR / "pressor_strategy_mortality_logreg.csv", index=False
                        )
                        print("  Saved pressor_strategy_mortality_logreg.csv")
                    else:
                        print("  Skipped pressor_strategy logreg (insufficient data)")

                    # ── Propensity score matching ───────────────────────────
                    if _ok_var and _ok_n:
                        # PS model uses continuous severity only (not hospital_type);
                        # also exclude near-constant ICU dummies (same rule as logreg).
                        _ps_cov = [c for c in _adf_cont
                                   if _adf_clean[c].notna().mean() > 0.8]
                        _ps_X_cols = _ps_cov + [
                            c for c in _safe_dummies if c.startswith("icu_")
                        ]
                        _ps_df = _adf_clean.dropna(subset=_ps_X_cols).copy()

                        _X_ps = _sm_psm.add_constant(
                            _ps_df[_ps_X_cols].astype(float)
                        )
                        _ps_mod = _sm_psm.Logit(
                            _ps_df["other_pressor"].astype(int), _X_ps
                        ).fit(disp=False, maxiter=200)
                        _ps_df["_ps"] = _ps_mod.predict(_X_ps).clip(0.01, 0.99)
                        _ps_df["_lps"] = np.log(
                            _ps_df["_ps"] / (1 - _ps_df["_ps"])
                        )

                        _caliper = 0.2 * float(_ps_df["_lps"].std())
                        _trt = _ps_df[_ps_df["other_pressor"] == 1].reset_index(drop=True)
                        _ctl = _ps_df[_ps_df["other_pressor"] == 0].reset_index(drop=True)
                        _lps_c = _ctl["_lps"].values.copy()
                        _used_c = np.zeros(len(_ctl), dtype=bool)
                        _m_ti, _m_ci = [], []
                        for _ti, _lt in enumerate(_trt["_lps"].values):
                            _d = np.abs(_lps_c - _lt)
                            _d[_used_c] = np.inf
                            _ci_best = int(np.argmin(_d))
                            if _d[_ci_best] <= _caliper:
                                _m_ti.append(_ti)
                                _m_ci.append(_ci_best)
                                _used_c[_ci_best] = True

                        _n_pairs = len(_m_ti)
                        if _n_pairs >= _MIN_CELL:
                            _mt = _trt.iloc[_m_ti]
                            _mc = _ctl.iloc[_m_ci]

                            # Outcomes in matched sample
                            sc.suppress(pd.DataFrame([
                                {"group": "other_pressor_before_vaso",
                                 "n_matched": _n_pairs,
                                 "n_deaths": int(_mt["hospital_death"].sum()),
                                 "mortality_pct": round(
                                     _mt["hospital_death"].mean() * 100, 1)},
                                {"group": "direct_to_vaso",
                                 "n_matched": _n_pairs,
                                 "n_deaths": int(_mc["hospital_death"].sum()),
                                 "mortality_pct": round(
                                     _mc["hospital_death"].mean() * 100, 1)},
                            ]), ["n_deaths"], ["mortality_pct"]).to_csv(
                                OUT_DIR / "pressor_strategy_psm_outcomes.csv", index=False
                            )

                            # Covariate balance before/after matching
                            _bal_rows = []
                            _t_all = _ps_df[_ps_df["other_pressor"] == 1]
                            _c_all = _ps_df[_ps_df["other_pressor"] == 0]
                            for _bc in _ps_cov:
                                _sp_b = np.sqrt(
                                    (_t_all[_bc].var() + _c_all[_bc].var()) / 2
                                )
                                _smd_b = (
                                    abs(_t_all[_bc].mean() - _c_all[_bc].mean()) / _sp_b
                                    if _sp_b > 0 else None
                                )
                                _sp_a = np.sqrt(
                                    (_mt[_bc].var() + _mc[_bc].var()) / 2
                                )
                                _smd_a = (
                                    abs(_mt[_bc].mean() - _mc[_bc].mean()) / _sp_a
                                    if _sp_a > 0 else None
                                )
                                _bal_rows.append({
                                    "covariate": _bc,
                                    "mean_other_pressor_before": round(
                                        _t_all[_bc].mean(), 3),
                                    "mean_direct_before": round(
                                        _c_all[_bc].mean(), 3),
                                    "smd_before": round(_smd_b, 3)
                                        if _smd_b is not None else None,
                                    "mean_other_pressor_after": round(
                                        _mt[_bc].mean(), 3),
                                    "mean_direct_after": round(
                                        _mc[_bc].mean(), 3),
                                    "smd_after": round(_smd_a, 3)
                                        if _smd_a is not None else None,
                                })
                            pd.DataFrame(_bal_rows).to_csv(
                                OUT_DIR / "pressor_strategy_psm_balance.csv",
                                index=False,
                            )
                            print(f"  Saved pressor_strategy_psm_outcomes.csv + "
                                  f"psm_balance.csv ({_n_pairs} matched pairs)")
                        else:
                            print(f"  PSM: {_n_pairs} pairs within caliper — skipping")

                except Exception as _e_psm_lr:
                    import traceback as _tb
                    print(f"  pressor_strategy logreg/PSM failed: {_e_psm_lr}")
                    print(_tb.format_exc())

                # ── Pressor-strategy survival table (federated-safe) ──────────
                # Produces KM summary at fixed time points — no patient IDs,
                # just aggregate at-risk / event / survival-estimate columns.
                print("  Pressor strategy survival table...")
                if "death_in_window" in pat.columns and "traj_hours" in pat.columns:
                    _non_ne_s = [c for c in _comp_avail if c != "norepinephrine"]
                    _used_other_s = (
                        _drug_used_per_pt[_non_ne_s].any(axis=1)
                        if _non_ne_s
                        else pd.Series(False, index=_drug_used_per_pt.index)
                    )
                    _surv_pairs = [
                        ("other_pressor_before_vaso", _used_other_s),
                        ("direct_to_vaso",            ~_used_other_s),
                    ]
                    _TIME_PTS = list(range(0, 121, 6))   # 0, 6, 12, ..., 120 h
                    _surv_rows = []
                    for _sname, _smask in _surv_pairs:
                        _ids = set(_used_other_s.index[_smask])
                        _gp = pat[pat["stay_id"].isin(_ids)][
                            ["stay_id", "traj_hours", "death_in_window"]
                        ].copy()
                        if len(_gp) < _MIN_CELL:
                            continue
                        try:
                            _kmf_s = KaplanMeierFitter()
                            _kmf_s.fit(
                                _gp["traj_hours"],
                                event_observed=_gp["death_in_window"],
                                label=_sname,
                            )
                            _et  = _kmf_s.event_table
                            _sf  = _kmf_s.survival_function_
                            _ci  = _kmf_s.confidence_interval_survival_function_
                            for _tp in _TIME_PTS:
                                _prev_et = _et[_et.index <= _tp]
                                if len(_prev_et) == 0:
                                    _nar, _nev = len(_gp), 0
                                    _km_val, _ci_lo, _ci_hi = 1.0, 1.0, 1.0
                                else:
                                    _nar = int(_prev_et["at_risk"].iloc[-1])
                                    _nev = int(_prev_et["observed"].sum())
                                    _sf_prev = _sf[_sf.index <= _tp]
                                    _ci_prev = _ci[_ci.index <= _tp]
                                    _km_val = float(_sf_prev.iloc[-1, 0])
                                    _ci_lo  = float(_ci_prev.iloc[-1, 0])
                                    _ci_hi  = float(_ci_prev.iloc[-1, 1])
                                _surv_rows.append({
                                    "pressor_strategy": _sname,
                                    "time_point":        _tp,
                                    "n_total":           len(_gp),
                                    "n_at_risk":         _nar,
                                    "n_events_cumulative": _nev,
                                    "km_survival":       round(_km_val, 4),
                                    "km_ci_lower":       round(_ci_lo,  4),
                                    "km_ci_upper":       round(_ci_hi,  4),
                                })
                        except Exception as _e_ks:
                            print(f"    KM for {_sname} failed: {_e_ks}")
                    if _surv_rows:
                        _surv_df = pd.DataFrame(_surv_rows)
                        _surv_df[~(sc.is_small(_surv_df["n_at_risk"])
                                   | sc.is_small(_surv_df["n_events_cumulative"]))].to_csv(
                            OUT_DIR / "pressor_strategy_survival.csv", index=False
                        )
                        print("  Saved pressor_strategy_survival.csv")
                else:
                    print("  Skipped pressor_strategy_survival "
                          "(death_in_window or traj_hours not in pat)")

            else:
                print("  Skipped pressor_count/dose distribution (no pre-vaso hours found)")
    else:
        print("  Skipped analysis2D (no pre-vaso hours found)")
else:
    print("  Skipped analysis2D (NEE component columns not in features)")

# ── 2D_dose_by_nee / 2D_prop_by_nee: drug mix by NEE dose bin (all hours) ────
plog.checkpoint("Analysis 2D by NEE dose bin: dose contribution and proportion per bin")
if _comp_avail:
    _feat_all_d = features[["nee"] + _comp_avail].copy()
    _feat_all_d["nee_clipped"] = _feat_all_d["nee"].clip(upper=NEE_PLOT_CAP)
    _feat_all_d["nee_bin"] = pd.cut(
        _feat_all_d["nee_clipped"], bins=bin_edges, right=False, include_lowest=True,
    )

    _dose_nee_rows, _prop_nee_rows = [], []
    for _nee_b, _grp in _feat_all_d.groupby("nee_bin", observed=True):
        if len(_grp) < 20 or not hasattr(_nee_b, "left"):
            continue
        _xmid = (_nee_b.left + _nee_b.right) / 2
        _rd = {"nee_bin": _nee_b, "x": _xmid, "n": len(_grp)}
        _rp = {"nee_bin": _nee_b, "x": _xmid, "n": len(_grp)}
        for _c in _comp_avail:
            _rd[_c] = _grp[_c].mean() * NEE_WEIGHTS.get(_c, 1.0)  # NEE-equivalent
            _rp[_c] = (_grp[_c] > 0).mean()
        _dose_nee_rows.append(_rd)
        _prop_nee_rows.append(_rp)
    _dose_nee_df = pd.DataFrame(_dose_nee_rows)
    _prop_nee_df = pd.DataFrame(_prop_nee_rows)

    if len(_dose_nee_df) > 0:
        fig, ax = plt.subplots(figsize=(12, 5))
        _w_nee = 0.09
        _bot_n = np.zeros(len(_dose_nee_df))
        for _c, _lbl, _clr in zip(_comp_avail, _comp_labels_avail, _comp_colors_avail):
            _vals = _dose_nee_df[_c].values
            ax.bar(_dose_nee_df["x"], _vals, bottom=_bot_n,
                   width=_w_nee, color=_clr, label=_lbl, align="center")
            _bot_n = _bot_n + _vals
        ax.set_xlabel("NEE dose bin midpoint (μg/kg/min, bin width = 0.1)", fontsize=11)
        ax.set_ylabel("Mean NEE-equivalent contribution (μg/kg/min)", fontsize=11)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
        ax.set_title(
            f"{SITE_NAME}: Mean NEE-equivalent contribution per drug by NEE dose bin\n"
            f"(all patient-hours; stacked; weights: NE×1, EPI×1, PE×0.1, DA×0.01, ANG×10)",
            fontsize=12,
        )
        fig.tight_layout()
        savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2D_dose_by_nee.png",
                    dpi=500, bbox_inches="tight")
        plt.close(fig)
        print("  Saved analysis2D_dose_by_nee")

        # Federated-safe aggregate backing the plot above (per-bin n + mean
        # NEE-equivalent contribution per drug) for cross-site pooling.
        _dose_nee_df.loc[~sc.is_small(_dose_nee_df["n"]), ["x", "n"] + _comp_avail].to_csv(
            OUT_DIR / "dose_contribution_by_nee_bin.csv", index=False
        )
        print("  Saved dose_contribution_by_nee_bin.csv")

    if len(_prop_nee_df) > 0:
        fig, ax = plt.subplots(figsize=(12, 5))
        _bot_p = np.zeros(len(_prop_nee_df))
        for _c, _lbl, _clr in zip(_comp_avail, _comp_labels_avail, _comp_colors_avail):
            _vals = _prop_nee_df[_c].values
            ax.bar(_prop_nee_df["x"], _vals, bottom=_bot_p,
                   width=0.09, color=_clr, label=_lbl, align="center")
            _bot_p = _bot_p + _vals
        ax.set_xlabel("NEE dose bin midpoint (μg/kg/min, bin width = 0.1)", fontsize=11)
        ax.set_ylabel("Proportion of patient-hours", fontsize=11)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1)
        ax.legend(title="Drug", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
        ax.set_title(
            f"{SITE_NAME}: Proportion of patient-hours on each vasopressor drug by NEE dose bin\n"
            f"(all patient-hours; stacked proportions)",
            fontsize=12,
        )
        fig.tight_layout()
        savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis2D_prop_by_nee.png",
                    dpi=500, bbox_inches="tight")
        plt.close(fig)
        print("  Saved analysis2D_prop_by_nee")
else:
    print("  Skipped analysis2D by NEE dose (no drug component columns)")

# ── pressor_counts_full_traj.csv ──────────────────────────────────────────────
# Full 120-h trajectory (ALL patients in cohort), per trajectory-hour from NE
# start (t=0).  Federated-safe aggregate: per-hour total patients present
# (n_total) + count of patients with drug > 0 (n_<drug>) at that hour.
# Including vasopressin (action_vaso column, any dose > 0).
# Coordinating site pools by summing counts across sites — no weighting needed.
plog.checkpoint("Aggregate: pressor_counts_full_traj.csv")
if _comp_avail:
    _VASO_COL = "action_vaso"
    _has_vaso_col = _VASO_COL in features.columns
    _ft_drug_cols = _comp_avail + ([_VASO_COL] if _has_vaso_col else [])
    _ft = features[["time_hour"] + _ft_drug_cols].copy()
    _ft_n = _ft.groupby("time_hour").size().rename("n_total")
    # Count of patients with drug > 0 at each trajectory hour (binary presence)
    _ft_on = (_ft[_ft_drug_cols] > 0).astype(int)
    _ft_on["time_hour"] = _ft["time_hour"]
    _ft_counts = _ft_on.groupby("time_hour")[_ft_drug_cols].sum()
    _traj_df = pd.concat([_ft_n, _ft_counts], axis=1).reset_index().rename(
        columns={"time_hour": "traj_hour"}
    )
    _rename_map = {_c: f"n_{_c}" for _c in _comp_avail}
    if _has_vaso_col:
        _rename_map[_VASO_COL] = "n_vasopressin"
    _traj_df = _traj_df.rename(columns=_rename_map)
    _traj_out_cols = ["traj_hour", "n_total"] + [f"n_{_c}" for _c in _comp_avail]
    if _has_vaso_col:
        _traj_out_cols.append("n_vasopressin")
    _traj_df = _traj_df[~sc.is_small(_traj_df["n_total"])]
    sc.suppress(_traj_df.sort_values("traj_hour")[_traj_out_cols], _traj_out_cols[2:]).to_csv(
        OUT_DIR / "pressor_counts_full_traj.csv", index=False
    )
    print("  Saved pressor_counts_full_traj.csv")
else:
    print("  Skipped pressor_counts_full_traj (no drug component columns in features)")

# =============================================================================
# Analysis 3: Boxplots — feature distributions by NEE bin × vaso status
#   X-axis order per feature: <0.1 never, <0.1 ever, 0.1-0.2 never, 0.1-0.2 ever …
# =============================================================================
plog.checkpoint("Analysis 3: boxplots by NEE bin × vaso status")

from matplotlib.patches import Patch

BOX3_FEATURES = [
    ("age",               "Age (years)"),
    ("weight",            "Weight (kg)"),
    ("sepsis_onset_sofa", "SOFA at sepsis onset"),
    ("initial_lactate",   "Initial lactate (mmol/L)"),
    ("mean_mbp",          "Mean MAP (mmHg)"),
    ("mean_sofa",         "Mean SOFA"),
    ("max_lactate",       "Max lactate (mmol/L)"),
]

NCOLS3 = 2
NROWS3 = (len(BOX3_FEATURES) + NCOLS3 - 1) // NCOLS3
fig, axes = plt.subplots(NROWS3, NCOLS3, figsize=(16, 4.5 * NROWS3))
axes = np.array(axes).flatten()

BIN_STEP = 3.2   # distance from the start of one bin-pair to the next

for ax_idx, (col, label) in enumerate(BOX3_FEATURES):
    ax = axes[ax_idx]
    tick_positions, tick_labels = [], []
    _max_ann_y = -np.inf

    for bin_idx, grp in enumerate(NEE_BIN_LABELS):
        sub   = pat[pat["pre_vaso_nee_group"] == grp]
        n_dat = sub[sub["ever_vaso"] == 0][col].dropna().values
        v_dat = sub[sub["ever_vaso"] == 1][col].dropna().values

        x_never = bin_idx * BIN_STEP
        x_ever  = bin_idx * BIN_STEP + 1.1

        def _draw_box(dat, pos, color, ax=ax):
            if len(dat) < 5:
                return
            ax.boxplot(
                dat, positions=[pos], widths=0.8,
                patch_artist=True, showfliers=False,
                boxprops=dict(facecolor=color, alpha=0.8),
                medianprops=dict(color="black", linewidth=2),
                whiskerprops=dict(linewidth=1),
                capprops=dict(linewidth=1),
            )

        _draw_box(n_dat, x_never, PALETTE[0])   # blue = never vaso
        _draw_box(v_dat, x_ever,  PALETTE[2])   # red  = ever vaso

        if len(n_dat) >= 5 and len(v_dat) >= 5:
            _, _mw_p = scipy_stats.mannwhitneyu(n_dat, v_dat, alternative="two-sided")
            _stars = ("***" if _mw_p < 0.001 else "**" if _mw_p < 0.01
                      else "*" if _mw_p < 0.05 else "")
            if _stars:
                _y95 = max(np.percentile(n_dat, 95), np.percentile(v_dat, 95))
                _max_ann_y = max(_max_ann_y, _y95)
                ax.text((x_never + x_ever) / 2, _y95, _stars,
                        ha="center", va="bottom", fontsize=10, color="black")

        tick_positions.append(bin_idx * BIN_STEP + 0.55)
        tick_labels.append(grp)

        if bin_idx < len(NEE_BIN_LABELS) - 1:
            ax.axvline(bin_idx * BIN_STEP + 2.1, color="lightgray",
                       linewidth=0.8, linestyle="-")

    if _max_ann_y > -np.inf:
        _lo, _hi = ax.get_ylim()
        ax.set_ylim(_lo, max(_hi, _max_ann_y + (_hi - _lo) * 0.2))

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(label, fontsize=10)
    ax.set_title(label, fontsize=10)
    ax.legend(
        handles=[Patch(facecolor=PALETTE[0], alpha=0.8, label="Never vasopressin"),
                 Patch(facecolor=PALETTE[2], alpha=0.8, label="Ever vasopressin")],
        fontsize=8, loc="upper right",
    )

for idx in range(len(BOX3_FEATURES), len(axes)):
    axes[idx].set_visible(False)

fig.suptitle(
    f"{SITE_NAME}: Feature distributions by pre-vaso NEE bin and vasopressin status\n"
    f"Each bin: blue (never-vaso) then red (ever-vaso)  |  median + IQR + whiskers",
    fontsize=13,
)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis3.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis3")

# =============================================================================
# Analysis 3_TOD: Features at vasopressin initiation by time of day
#   Continuous features: 2-D density heatmap, column-normalised per clock hour
#   Binary features:     proportion bar chart per clock hour
# =============================================================================
plog.checkpoint("Analysis 3_TOD: features at vaso initiation by time of day")

from statsmodels.nonparametric.smoothers_lowess import lowess as sm_lowess

# (col, display_label, y_bin_size, y_max)
TOD_FEATURES_CONT = [
    ("ne_at_init",         "NE at initiation (μg/kg/min)",      0.10,  3.0),
    ("nee_at_init",        "NEE at initiation (μg/kg/min)",     0.20,  5.0),
    ("mbp_at_init",        "MAP at initiation (mmHg)",           5.0, 160.0),
    ("sofa_at_init",       "SOFA at initiation",                 1.0,  24.0),
    ("lac_at_init",        "Lactate at initiation (mmol/L)",     0.5,  15.0),
    ("creatinine_at_init", "Creatinine at initiation (mg/dL)",   0.5,  10.0),
    ("bun_at_init",        "BUN at initiation (mg/dL)",          5.0, 100.0),
    ("fluids_at_init",     "Fluids at initiation (mL/hr)",     250.0, 3000.0),
]
TOD_FEATURES_BIN = [
    ("ventil_at_init",  "Ventilated at initiation"),
    ("rrt_at_init",     "On RRT at initiation"),
    ("steroid_at_init", "On steroid at initiation"),
]
# Combined list (col, label) used in save_aggregates CSVs
TOD_FEATURES = [(c, l) for c, l, *_ in TOD_FEATURES_CONT] + TOD_FEATURES_BIN

tod_init = pat[pat["ever_vaso"] == 1].copy()
tod_init = tod_init.dropna(subset=["vaso_clock_hour"])
tod_init["vaso_clock_hour"] = tod_init["vaso_clock_hour"].astype(int)

NCOLS_TOD = 3
NROWS_TOD = (len(TOD_FEATURES) + NCOLS_TOD - 1) // NCOLS_TOD   # 4 rows

fig, axes = plt.subplots(NROWS_TOD, NCOLS_TOD,
                         figsize=(5.5 * NCOLS_TOD, 4.5 * NROWS_TOD))
axes = np.array(axes).flatten()

x_edges = np.arange(-0.5, 24.5, 1.0)   # 24 bins centred on hours 0–23

# ── continuous: column-normalised 2-D density heatmap ────────────────────────
for ax_idx, (col, label, bin_size, y_max) in enumerate(TOD_FEATURES_CONT):
    ax = axes[ax_idx]
    sub = tod_init[["vaso_clock_hour", col]].dropna()
    if len(sub) < 10:
        ax.set_title(label + "\n(insufficient data)", fontsize=9)
        continue

    y_edges = np.arange(0, y_max + bin_size, bin_size)
    x = sub["vaso_clock_hour"].values.astype(float)
    y = sub[col].values.astype(float).clip(0, y_max)

    H, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    col_sums = H.sum(axis=1, keepdims=True)
    col_sums[col_sums == 0] = 1
    H_norm = H / col_sums   # each clock-hour column sums to 1

    im = ax.pcolormesh(x_edges, y_edges, H_norm.T, cmap="Blues", shading="flat")
    fig.colorbar(im, ax=ax, label="Density\n(col-norm)", fraction=0.03, pad=0.03)

    # Annotate top of each clock-hour column with n (patients that hour)
    hr_n = H.sum(axis=1).astype(int)   # shape: (24,)
    y_top = y_edges[-1]
    for _hr, _n in enumerate(hr_n):
        if _n > 0:
            ax.text(_hr, y_top, str(_n), ha="center", va="bottom",
                    fontsize=5, color="black", clip_on=False)

    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xticklabels(["0\n(midnight)", "6", "12\n(noon)", "18"], fontsize=7)
    ax.set_xlabel("Hour of day at vaso initiation", fontsize=8)
    ax.set_ylabel(label, fontsize=9)
    ax.set_title(label, fontsize=10)

# ── binary: proportion bar chart per clock hour ───────────────────────────────
for rel_idx, (col, label) in enumerate(TOD_FEATURES_BIN):
    ax = axes[len(TOD_FEATURES_CONT) + rel_idx]
    sub = tod_init[["vaso_clock_hour", col]].dropna()
    hours = np.arange(24)
    props = np.array([
        sub[sub["vaso_clock_hour"] == h][col].mean()
        if (sub["vaso_clock_hour"] == h).sum() >= 3 else np.nan
        for h in hours
    ])
    ax.bar(hours, np.nan_to_num(props), width=0.8, color=PALETTE[0], alpha=0.75)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xticklabels(["0\n(midnight)", "6", "12\n(noon)", "18"], fontsize=7)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_xlabel("Hour of day at vaso initiation", fontsize=8)
    ax.set_ylabel("Proportion", fontsize=9)
    ax.set_title(label, fontsize=10)

for idx in range(len(TOD_FEATURES), len(axes)):
    axes[idx].set_visible(False)

_ref_note = ("trajectory_start" if "trajectory_start" in pat.columns
             else "first_norepi_time (proxy)")
fig.suptitle(
    f"{SITE_NAME}: Features at vasopressin initiation by time of day\n"
    f"(n={len(tod_init):,} initiators; clock hour from {_ref_note}; "
    f"continuous = column-normalised density  |  binary = proportion)",
    fontsize=12,
)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis3_TOD.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis3_TOD")

# =============================================================================
# Analysis 4a: Distribution of time-to-vasopressin initiation
# =============================================================================
plog.checkpoint("Analysis 4a: time-to-vaso histogram")

vaso_timing = pat[~pat["stay_id"].isin(prior_vaso_ids) & (pat["ever_vaso"] == 1)]["first_vaso_hour"].dropna()
med_h = vaso_timing.median()
p75_h = vaso_timing.quantile(0.75)

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(vaso_timing, bins=np.arange(0, 122, 2),
        color=PALETTE[0], edgecolor="white", linewidth=0.4)
ax.axvline(med_h, color=PALETTE[2], linewidth=2, linestyle="--",
           label=f"Median: {med_h:.0f} h")
ax.axvline(p75_h, color=PALETTE[3], linewidth=1.5, linestyle=":",
           label=f"75th pct: {p75_h:.0f} h")
ax.set_xlabel("Hour of first vasopressin administration", fontsize=11)
ax.set_ylabel("Number of patients", fontsize=11)
ax.set_title(f"{SITE_NAME}: When is vasopressin started? (n={len(vaso_timing):,} patients)", fontsize=12)
ax.legend(fontsize=11)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis4a_time_to_vaso.png", dpi=500)
plt.close(fig)
print("  Saved analysis4a")

# =============================================================================
# Analysis 4d: Waiting time — hours above thresholds before vasopressin
#   Multiple NE/NEE thresholds; SOFA delta (6h before → at start); SOFA >5 hours
# =============================================================================
plog.checkpoint("Analysis 4d: waiting time before vaso (per-patient loop)")

vaso_pat_df = pat[pat["ever_vaso"] == 1].set_index("stay_id")
feat_vaso_only = features[features["stay_id"].isin(ever_vaso_ids)].copy()

_HAS_NE_COL = "norepinephrine" in features.columns

wait_rows = []
for stay_id, row in vaso_pat_df.iterrows():
    fvh = row["first_vaso_hour"]
    if pd.isna(fvh):
        continue
    pre = feat_vaso_only[
        (feat_vaso_only["stay_id"] == stay_id) &
        (feat_vaso_only["time_hour"] < fvh)
    ]
    _row = {"stay_id": stay_id, "first_vaso_hour": fvh}

    for _t in NE_NEE_THRESHOLDS:
        _tkey = f"{round(_t * 100):03d}"
        if _HAS_NE_COL:
            _row[f"hrs_ne_gt{_tkey}"]  = int((pre["norepinephrine"] > _t).sum())
        _row[f"hrs_nee_gt{_tkey}"] = int((pre["nee"] > _t).sum())

    _row["hrs_map_lt65"] = int((pre["mbp"]     < 65.0).sum())
    _row["hrs_lac_gt2"]  = int((pre["lactate"] > 2.0).sum())
    _row["hrs_sofa_gt5"] = int((pre["sofa"]    > 5.0).sum())

    # Delta SOFA: sofa in the hour before vaso start − sofa at earliest hour in final 6h window
    _sofa_init_vals = feat_vaso_only[
        (feat_vaso_only["stay_id"] == stay_id) &
        (feat_vaso_only["time_hour"] == fvh - 1)       # hour before initiation
    ]["sofa"].dropna().values
    _sofa_at_init = float(_sofa_init_vals[0]) if len(_sofa_init_vals) > 0 else np.nan

    _pre_6h = pre[pre["time_hour"] >= fvh - 6].sort_values("time_hour")
    _sofa_6h_vals = _pre_6h["sofa"].dropna().values
    _sofa_6h_before = float(_sofa_6h_vals[0]) if len(_sofa_6h_vals) > 0 else np.nan

    _row["delta_sofa_6h"] = (
        _sofa_at_init - _sofa_6h_before
        if not (np.isnan(_sofa_at_init) or np.isnan(_sofa_6h_before))
        else np.nan
    )

    wait_rows.append(_row)

wait_df = pd.DataFrame(wait_rows)

# ── Figure A: NE/NEE thresholds — boxplots across threshold levels ────────────
_nee_threshold_data = [
    wait_df[f"hrs_nee_gt{round(t*100):03d}"].dropna().values
    for t in NE_NEE_THRESHOLDS
]
_n_thresh_panels = 2 if _HAS_NE_COL else 1
fig, axes_th = plt.subplots(1, _n_thresh_panels,
                             figsize=(6 * _n_thresh_panels, 5), sharey=False)
if _n_thresh_panels == 1:
    axes_th = [axes_th]

# NEE panel
_ax_nee = axes_th[-1]
_bp_nee = _ax_nee.boxplot(
    _nee_threshold_data,
    positions=range(len(NE_NEE_THRESHOLDS)),
    patch_artist=True, showfliers=False, widths=0.55,
)
for _patch in _bp_nee["boxes"]:
    _patch.set_facecolor(PALETTE[0])
    _patch.set_alpha(0.7)
for _i, (_med_line, _data) in enumerate(zip(_bp_nee["medians"], _nee_threshold_data)):
    _med_val = float(np.median(_data)) if len(_data) else 0.0
    _ax_nee.text(_i, _med_val, f"{_med_val:.1f}", ha="center", va="bottom", fontsize=8, color="black")
_ax_nee.set_xticks(range(len(NE_NEE_THRESHOLDS)))
_ax_nee.set_xticklabels([f">{t}" for t in NE_NEE_THRESHOLDS], rotation=30, ha="right")
_ax_nee.set_xlabel("NEE threshold (μg/kg/min)", fontsize=10)
_ax_nee.set_ylabel("Hours above threshold before vasopressin", fontsize=10)
_ax_nee.set_title("Hours with NEE above threshold\nbefore vasopressin initiation", fontsize=10)

# NE panel (if available)
if _HAS_NE_COL:
    _ne_threshold_data = [
        wait_df[f"hrs_ne_gt{round(t*100):03d}"].dropna().values
        for t in NE_NEE_THRESHOLDS
    ]
    _ax_ne = axes_th[0]
    _bp_ne = _ax_ne.boxplot(
        _ne_threshold_data,
        positions=range(len(NE_NEE_THRESHOLDS)),
        patch_artist=True, showfliers=False, widths=0.55,
    )
    for _patch in _bp_ne["boxes"]:
        _patch.set_facecolor(PALETTE[1])
        _patch.set_alpha(0.7)
    for _i, (_med_line, _data) in enumerate(zip(_bp_ne["medians"], _ne_threshold_data)):
        _med_val = float(np.median(_data)) if len(_data) else 0.0
        _ax_ne.text(_i, _med_val, f"{_med_val:.1f}", ha="center", va="bottom", fontsize=8, color="black")
    _ax_ne.set_xticks(range(len(NE_NEE_THRESHOLDS)))
    _ax_ne.set_xticklabels([f">{t}" for t in NE_NEE_THRESHOLDS], rotation=30, ha="right")
    _ax_ne.set_xlabel("NE threshold (μg/kg/min)", fontsize=10)
    _ax_ne.set_ylabel("Hours above threshold before vasopressin", fontsize=10)
    _ax_ne.set_title("Hours with NE above threshold\nbefore vasopressin initiation", fontsize=10)

fig.suptitle(
    f"{SITE_NAME}: Hours above NE/NEE threshold before vasopressin\n"
    f"(n={len(wait_df):,} vasopressin patients; median + IQR + whiskers)",
    fontsize=12,
)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis4d_nee_thresholds.png",
            dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis4d_nee_thresholds")

# ── Figure B: MAP, lactate, SOFA>5, delta SOFA ───────────────────────────────
panels = [
    ("hrs_map_lt65",  "Hours with MAP < 65 mmHg\nbefore vasopressin"),
    ("hrs_lac_gt2",   "Hours with lactate > 2 mmol/L\nbefore vasopressin"),
    ("hrs_sofa_gt5",  "Hours with SOFA > 5\nbefore vasopressin"),
    ("delta_sofa_6h", "ΔSOFA (at start − 6h before)\nat vasopressin initiation"),
]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()

for ax, (col, label) in zip(axes, panels):
    data = wait_df[col].dropna()
    if len(data) == 0:
        ax.set_visible(False)
        continue
    if col == "delta_sofa_6h":
        _lo = max(data.min() - 1, -15)
        _hi = min(data.max() + 1, 15)
        ax.hist(data, bins=np.arange(_lo - 0.5, _hi + 1.5, 1),
                color=PALETTE[3], edgecolor="white", linewidth=0.3)
        ax.axvline(0, color="black", linewidth=1.2, linestyle="--", alpha=0.6)
    else:
        max_bin = min(int(data.max()) + 2, 60)
        ax.hist(data, bins=range(0, max_bin + 1),
                color=PALETTE[0], edgecolor="white", linewidth=0.3)
    med_val = data.median()
    ax.axvline(med_val, color=PALETTE[2], linewidth=2, linestyle="--",
               label=f"Median: {med_val:.1f}")
    ax.set_xlabel(label, fontsize=10)
    ax.set_ylabel("Patients", fontsize=10)
    ax.set_title(label, fontsize=10)
    ax.legend(fontsize=9)

fig.suptitle(
    f"{SITE_NAME}: How long did clinicians wait? "
    f"(n={len(wait_df):,} vasopressin patients)",
    fontsize=13,
)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis4d_wait_time.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis4d")

# =============================================================================
# Analysis 4d_tod: KM survival curves by time-of-day of vasopressin initiation
#   TOD bins: 4-hour chunks (midnight–4am, 4–8am, ..., 8pm–midnight)
#   Population: vasopressin initiators only
# =============================================================================
plog.checkpoint("Analysis 4d_tod: KM survival by TOD of vasopressin initiation")

TOD_BIN_EDGES  = [0, 4, 8, 12, 16, 20, 24]
TOD_BIN_LABELS_KM = [
    "midnight–4am", "4–8am", "8am–noon",
    "noon–4pm", "4–8pm", "8pm–midnight",
]

tod_km = pat[pat["ever_vaso"] == 1].dropna(subset=["vaso_clock_hour"]).copy()
tod_km["tod_bin"] = pd.cut(
    tod_km["vaso_clock_hour"],
    bins=TOD_BIN_EDGES,
    labels=TOD_BIN_LABELS_KM,
    include_lowest=True,
    right=False,
)

fig, ax = plt.subplots(figsize=(11, 6))
_tod_pal = PALETTE[:len(TOD_BIN_LABELS_KM)]
for _lbl, _clr in zip(TOD_BIN_LABELS_KM, _tod_pal):
    _sub = tod_km[tod_km["tod_bin"] == _lbl]
    if len(_sub) < 5:
        continue
    _kmf_tod = KaplanMeierFitter()
    _kmf_tod.fit(_sub["traj_hours"], event_observed=_sub["death_in_window"],
                 label=f"{_lbl} (n={len(_sub)})")
    _kmf_tod.plot_survival_function(ax=ax, ci_show=True, color=_clr, linewidth=2)

ax.set_xlabel("Hours from trajectory start", fontsize=12)
ax.set_ylabel("Survival probability", fontsize=12)
ax.set_title(
    f"{SITE_NAME}: KM survival by time-of-day of vasopressin initiation\n"
    f"(ever-vaso patients, n={len(tod_km):,}; 4-hour bins)",
    fontsize=12,
)
ax.set_xlim(0)
ax.set_ylim(0, 1.02)
ax.legend(title="TOD of vaso start", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis4d_tod_km.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis4d_tod_km")

# =============================================================================
# Analysis 5_A/B/C: Why do some patients start vasopressin at low NEE?
#   Population : vasopressin initiators only (n ≈ 1,150)
#   Grouping   : quartiles of NEE at the moment vasopressin was started (nee_at_init)
#                Q1 = started at lowest NE dose  →  Q4 = waited for highest NE dose
#
#   5_A  Violin plots — one panel per feature, 4 violins (Q1–Q4)
#   5_B  Binned median + IQR ribbon — across 7 NEE bins, one panel per feature
#   5_C  Heatmap — rows = features, cols = Q1–Q4, color = row-z-scored median
#        Annotated with actual medians; compact single-figure summary
# =============================================================================
plog.checkpoint("Analysis 5_A/B/C: patient profile by NEE dose at vaso initiation")

# ── build initiator-level dataset ─────────────────────────────────────────────
initiators = pat[pat["ever_vaso"] == 1].copy()

# GCS at the initiation hour (not stored in pat; pull from features)
gcs_init = (
    features[features["stay_id"].isin(ever_vaso_ids)]
    .merge(pat[["stay_id", "first_vaso_hour"]], on="stay_id")
)
gcs_init = gcs_init[gcs_init["time_hour"] == gcs_init["first_vaso_hour"] - 1]     # hour before initiation
gcs_init = (
    gcs_init.groupby("stay_id")["gcs"].first()
    .reset_index().rename(columns={"gcs": "gcs_at_init"})
)
initiators = initiators.merge(gcs_init, on="stay_id", how="left")

# Quartile bins of nee_at_init
q25, q50, q75 = initiators["nee_at_init"].quantile([0.25, 0.50, 0.75])
Q_EDGES  = [-np.inf, q25, q50, q75, np.inf]
Q_LABELS = [
    f"Q1  ≤{q25:.2f}",
    f"Q2  {q25:.2f}–{q50:.2f}",
    f"Q3  {q50:.2f}–{q75:.2f}",
    f"Q4  ≥{q75:.2f}",
]
initiators["nee_init_q"] = pd.Categorical(
    pd.cut(initiators["nee_at_init"], bins=Q_EDGES,
           labels=Q_LABELS, right=True, include_lowest=True)
    if len(set(Q_EDGES)) == len(Q_EDGES)
    # tied quartiles (many identical doses) give duplicate edges: split the ties by rank instead
    else pd.qcut(initiators["nee_at_init"].rank(method="first"), 4, labels=Q_LABELS),
    categories=Q_LABELS, ordered=True,
)

# 7-bin version for Option B
initiators["nee_init_bin"] = pd.cut(
    initiators["nee_at_init"],
    bins=NEE_BIN_EDGES, labels=NEE_BIN_LABELS,
    right=False, include_lowest=True,
)

INIT_FEATURES = [
    ("ne_at_init",          "NE at initiation (μg/kg/min)"),
    ("nee_at_init",         "NEE at initiation (μg/kg/min)"),
    ("mbp_at_init",         "MAP at initiation (mmHg)"),
    ("sofa_at_init",        "SOFA at initiation"),
    ("lac_at_init",         "Lactate at initiation (mmol/L)"),
    ("creatinine_at_init",  "Creatinine at initiation (mg/dL)"),
    ("bun_at_init",         "BUN at initiation (mg/dL)"),
    ("fluids_at_init",      "Fluids at initiation (mL/hr)"),
    ("ventil_at_init",      "Ventilated at initiation"),
    ("rrt_at_init",         "On RRT at initiation"),
    ("steroid_at_init",     "On steroid at initiation"),
]

Q_COLORS = [PALETTE[0], PALETTE[1], PALETTE[3], PALETTE[2]]


# ─────────────────────────────────────────────────────────────────────────────
# 5_A: Violin plots by NEE-at-initiation quartile + statistical tests
#   Overall: Kruskal-Wallis H (p shown in panel title)
#   Pairwise Q1 vs Q4: Mann-Whitney U (bracket annotation, Bonferroni × 9)
# ─────────────────────────────────────────────────────────────────────────────
N_TESTS = len(INIT_FEATURES)   # Bonferroni denominator
NCOLS5  = 3
NROWS5  = (len(INIT_FEATURES) + NCOLS5 - 1) // NCOLS5
fig, axes = plt.subplots(NROWS5, NCOLS5, figsize=(5.5 * NCOLS5, 5.0 * NROWS5))
axes = np.array(axes).flatten()

rng5 = np.random.default_rng(42)

for ax_idx, (col, label) in enumerate(INIT_FEATURES):
    ax = axes[ax_idx]
    grp_data  = [initiators[initiators["nee_init_q"] == q][col].dropna().values
                 for q in Q_LABELS]
    valid_idx = [i for i, d in enumerate(grp_data) if len(d) >= 5]
    if not valid_idx:                 # feature not recorded at this site (e.g. no MAP or lactate)
        ax.set_title(f"{label}\n(no data)", fontsize=9)
        continue

    if valid_idx:
        parts = ax.violinplot(
            [grp_data[i] for i in valid_idx],
            positions=[i + 1 for i in valid_idx],
            showmedians=True, showextrema=False, widths=0.7,
        )
        for pc, i in zip(parts["bodies"], valid_idx):
            pc.set_facecolor(Q_COLORS[i])
            pc.set_alpha(0.75)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(2.5)

        # ── individual points (jittered) ──────────────────────────────────────
        for i in valid_idx:
            jitter = rng5.uniform(-0.12, 0.12, size=len(grp_data[i]))
            ax.scatter(
                np.full(len(grp_data[i]), i + 1) + jitter,
                grp_data[i],
                s=6, color="black", alpha=0.7, zorder=3, linewidths=0,
            )

    # ── Kruskal-Wallis across all valid groups ────────────────────────────────
    kw_groups = [grp_data[i] for i in valid_idx if len(grp_data[i]) >= 5]
    kw_sig    = False
    kw_label  = label
    if len(kw_groups) >= 2:
        _, kw_p = scipy_stats.kruskal(*kw_groups)
        if kw_p < 0.05:
            kw_sig   = True
            kw_label = f"{label}\nKruskal-Wallis {fmt_p(kw_p)}"

    # ── Mann-Whitney Q1 vs Q4 (Bonferroni-corrected, only if KW significant) ──
    d1, d4 = grp_data[0], grp_data[3]
    all_vals = np.concatenate([grp_data[i] for i in valid_idx])
    y_max    = np.nanpercentile(all_vals, 98)
    y_range  = np.nanpercentile(all_vals, 98) - np.nanpercentile(all_vals, 2)
    h        = y_range * 0.05

    if kw_sig and len(d1) >= 5 and len(d4) >= 5:
        _, mw_p  = scipy_stats.mannwhitneyu(d1, d4, alternative="two-sided")
        mw_p_adj = min(mw_p * N_TESTS, 1.0)
        if mw_p_adj < 0.05:
            bracket(ax, 1, 4, y_max + h * 0.5, h,
                    f"Q1 vs Q4: {fmt_p(mw_p_adj)} (Bonf.)")
            ax.set_ylim(top=y_max + h * 5)

    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(
        [f"Q{i+1}\n{q.split('  ')[1]}" for i, q in enumerate(Q_LABELS)],
        fontsize=8,
    )
    ax.set_xlabel("NEE at vaso initiation (μg/kg/min)", fontsize=8)
    ax.set_ylabel(label, fontsize=9)
    ax.set_title(kw_label, fontsize=9)

for idx in range(len(INIT_FEATURES), len(axes)):
    axes[idx].set_visible(False)

fig.suptitle(
    f"{SITE_NAME}  —  5_A: Patient features by NEE dose at vasopressin initiation\n"
    f"Q1 = started at lowest NE  →  Q4 = highest NE  (n={len(initiators):,} initiators)  |  "
    f"brackets = Q1 vs Q4 Mann-Whitney, Bonferroni × {N_TESTS}",
    fontsize=12,
)
fig.tight_layout()
savefig_robust(fig,LOCAL_PLOT_DIR / f"{SITE_LOWER}_analysis5_A.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis5_A")

# ─────────────────────────────────────────────────────────────────────────────
# 5_B: Binned median + IQR ribbon across 7 NEE bins at initiation
#   Binary features (ventil/rrt/steroid) use mean ± 95% CI instead of
#   median + IQR, because median of a <50%-prevalent binary variable is 0.
# ─────────────────────────────────────────────────────────────────────────────
_BINARY_INIT_COLS = {"ventil_at_init", "rrt_at_init", "steroid_at_init"}

valid_bins_5B = [g for g in NEE_BIN_LABELS
                 if (initiators["nee_init_bin"] == g).sum() >= 5]

fig, axes = plt.subplots(NROWS5, NCOLS5, figsize=(5.5 * NCOLS5, 4.0 * NROWS5))
axes = np.array(axes).flatten()

for ax_idx, (col, label) in enumerate(INIT_FEATURES):
    ax = axes[ax_idx]
    is_binary = col in _BINARY_INIT_COLS
    xs, centers, lows, highs = [], [], [], []

    for b_idx, grp in enumerate(valid_bins_5B):
        sub = initiators[initiators["nee_init_bin"] == grp][col].dropna()
        if len(sub) < 5:
            continue
        xs.append(b_idx)
        if is_binary:
            # Wilson 95% CI for a proportion
            _p = sub.mean()
            _n = len(sub)
            _z = 1.96
            _den = 1 + _z**2 / _n
            _cen = _p + _z**2 / (2 * _n)
            _spr = _z * np.sqrt(_p * (1 - _p) / _n + _z**2 / (4 * _n**2))
            centers.append(_p)
            lows.append(max((_cen - _spr) / _den, 0.0))
            highs.append(min((_cen + _spr) / _den, 1.0))
        else:
            centers.append(sub.median())
            lows.append(sub.quantile(0.25))
            highs.append(sub.quantile(0.75))

    xs, centers, lows, highs = (np.array(a) for a in (xs, centers, lows, highs))
    ax.fill_between(xs, lows, highs, alpha=0.22, color=PALETTE[0])
    ax.plot(xs, centers, "o-", color=PALETTE[0], linewidth=2.2, markersize=7)
    if is_binary:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    ax.set_xticks(range(len(valid_bins_5B)))
    ax.set_xticklabels(valid_bins_5B, rotation=35, ha="right", fontsize=8)
    ax.set_xlabel("NEE bin at vaso initiation (μg/kg/min)", fontsize=8)
    ax.set_ylabel(label, fontsize=9)
    ax.set_title(label, fontsize=10)

for idx in range(len(INIT_FEATURES), len(axes)):
    axes[idx].set_visible(False)

fig.suptitle(
    f"{SITE_NAME}  —  5_B: Features by NEE dose at vasopressin initiation\n"
    f"continuous: median (IQR ribbon)  |  binary: mean (Wilson 95% CI ribbon)\n"
    f"(vasopressin initiators only, n={len(initiators):,}; bins with <5 patients suppressed)",
    fontsize=13,
)
fig.tight_layout()
savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis5_B.png", dpi=500, bbox_inches="tight")
plt.close(fig)
print("  Saved analysis5_B")

# =============================================================================
# Analysis 5_D: Rate of change in key features vs NEE-at-initiation quartile
#   For each initiator, compute slope (hrs -6 to 0 before vaso start) for
#   SOFA, lactate, MAP. Compare across Q1–Q4 to see if late initiators (Q4)
#   were rapidly deteriorating.
# =============================================================================
plog.checkpoint("Analysis 5_D: rate of change in features before vaso, by quartile")

_RC_FEATURES = [
    ("sofa",    "SOFA score"),
    ("lactate", "Lactate (mmol/L)"),
    ("mbp",     "MAP (mmHg)"),
]
_RC_WINDOW = 6   # hours before vaso initiation

_slope_rows = []
_feat_rc = features[features["stay_id"].isin(ever_vaso_ids)].merge(
    initiators[["stay_id", "first_vaso_hour", "nee_init_q"]], on="stay_id"
)
for _sid, _grp in _feat_rc.groupby("stay_id"):
    _fvh = _grp["first_vaso_hour"].iloc[0]
    _q   = _grp["nee_init_q"].iloc[0]
    _pre = _grp[(_grp["time_hour"] >= _fvh - _RC_WINDOW) &
                (_grp["time_hour"] < _fvh)].sort_values("time_hour")
    _row = {"stay_id": _sid, "nee_init_q": _q}
    for _col, _ in _RC_FEATURES:
        _y = _pre[_col].dropna().values
        if len(_y) >= 2:
            _x = np.arange(len(_y), dtype=float)
            _slope, *_ = np.polyfit(_x, _y, 1)
            _row[f"slope_{_col}"] = _slope
        else:
            _row[f"slope_{_col}"] = np.nan
    _slope_rows.append(_row)

_slope_df = pd.DataFrame(_slope_rows)

if len(_slope_df) > 0:
    _nc5d = len(_RC_FEATURES)
    fig, axes = plt.subplots(1, _nc5d, figsize=(5 * _nc5d, 5))
    if _nc5d == 1:
        axes = [axes]

    for _ax, (_col, _lbl) in zip(axes, _RC_FEATURES):
        _scol = f"slope_{_col}"
        _grp_data = [_slope_df[_slope_df["nee_init_q"] == _q][_scol].dropna().values
                     for _q in Q_LABELS]
        _valid = [i for i, d in enumerate(_grp_data) if len(d) >= 5]
        if _valid:
            _ax.violinplot(
                [_grp_data[i] for i in _valid],
                positions=[i + 1 for i in _valid],
                showmedians=True, showextrema=False, widths=0.7,
            )

        # Kruskal-Wallis across all valid quartile groups
        _kw5d_grps = [_grp_data[i] for i in _valid]
        _kw5d_label = _lbl
        _kw5d_sig = False
        if len(_kw5d_grps) >= 2:
            _, _kw5d_p = scipy_stats.kruskal(*_kw5d_grps)
            if _kw5d_p < 0.05:
                _kw5d_sig = True
                _kw5d_label = f"{_lbl}\nKruskal-Wallis {fmt_p(_kw5d_p)}"

        # Q1 vs Q4 Mann-Whitney (Bonferroni × n features)
        _d5d_q1, _d5d_q4 = _grp_data[0], _grp_data[3]
        if _kw5d_sig and len(_d5d_q1) >= 5 and len(_d5d_q4) >= 5:
            _all5d = np.concatenate([_grp_data[i] for i in _valid])
            _y5d_max = np.nanpercentile(_all5d, 95)
            _y5d_rng = np.nanpercentile(_all5d, 95) - np.nanpercentile(_all5d, 5)
            _h5d = _y5d_rng * 0.05
            _, _mw5d_p = scipy_stats.mannwhitneyu(_d5d_q1, _d5d_q4, alternative="two-sided")
            _mw5d_adj = min(_mw5d_p * len(_RC_FEATURES), 1.0)
            if _mw5d_adj < 0.05:
                bracket(_ax, 1, 4, _y5d_max + _h5d * 0.5, _h5d,
                        f"Q1 vs Q4: {fmt_p(_mw5d_adj)} (Bonf.)")
                _ax.set_ylim(top=_y5d_max + _h5d * 5)

        _ax.axhline(0, color="black", linestyle="--", linewidth=1, alpha=0.5)
        _ax.set_xticks([1, 2, 3, 4])
        _ax.set_xticklabels(
            [f"Q{i+1}\n{q.split('  ')[1]}" for i, q in enumerate(Q_LABELS)],
            fontsize=8,
        )
        _ax.set_xlabel("NEE at vaso initiation (μg/kg/min)", fontsize=9)
        _ax.set_ylabel(f"Δ{_lbl} per hour\n(slope in {_RC_WINDOW}h pre-vaso)", fontsize=9)
        _ax.set_title(_kw5d_label, fontsize=9)

    fig.suptitle(
        f"{SITE_NAME}  —  5_D: Rate of change in features before vasopressin initiation\n"
        f"(linear slope over final {_RC_WINDOW}h; positive = worsening for SOFA/lactate, "
        f"negative = worsening for MAP; n={len(_slope_df):,} initiators)",
        fontsize=12,
    )
    fig.tight_layout()
    savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis5_D_rate_of_change.png",
                dpi=500, bbox_inches="tight")
    plt.close(fig)
    print("  Saved analysis5_D")

# =============================================================================
# Analysis 5_E: Time of day of vasopressin initiation vs SOFA at initiation
# =============================================================================
plog.checkpoint("Analysis 5_E: TOD of vaso initiation vs SOFA at initiation")

_tod_sofa = pat[pat["ever_vaso"] == 1][["vaso_clock_hour", "sofa_at_init"]].dropna()
if len(_tod_sofa) >= 10:
    from statsmodels.nonparametric.smoothers_lowess import lowess as _sm_lowess
    fig, ax = plt.subplots(figsize=(10, 5))
    rng_e = np.random.default_rng(99)
    _jit = rng_e.uniform(-0.3, 0.3, size=len(_tod_sofa))
    ax.scatter(_tod_sofa["vaso_clock_hour"] + _jit, _tod_sofa["sofa_at_init"],
               s=8, alpha=0.35, color=PALETTE[0], rasterized=True, label="Patient")
    # LOWESS smoothed line
    _sm = _sm_lowess(_tod_sofa["sofa_at_init"].values,
                     _tod_sofa["vaso_clock_hour"].values,
                     frac=0.4, return_sorted=True)
    ax.plot(_sm[:, 0], _sm[:, 1], color=PALETTE[2], linewidth=2.5,
            label="LOWESS", zorder=5)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xticklabels(["0\n(midnight)", "6", "12\n(noon)", "18", "23"], fontsize=9)
    ax.set_xlabel("Clock hour of vasopressin initiation", fontsize=11)
    ax.set_ylabel("SOFA score at vasopressin initiation", fontsize=11)
    ax.set_title(
        f"{SITE_NAME}  —  5_E: Time of day vs SOFA at vasopressin initiation\n"
        f"(n={len(_tod_sofa):,} initiators; jittered ±0.3 h; LOWESS frac=0.4)",
        fontsize=12,
    )
    ax.legend(fontsize=10)
    fig.tight_layout()
    savefig_robust(fig,LOCAL_PLOT_DIR / f"{SITE_LOWER}_analysis5_E_tod_vs_sofa.png",
                dpi=500, bbox_inches="tight")
    plt.close(fig)
    print("  Saved analysis5_E")
else:
    print("  Skipped analysis5_E (insufficient data)")

# =============================================================================
# Analysis: Dwell time at NE dose before changing — and MAP correlation
#   For each ever-vaso patient, identify consecutive "plateaus" at the same
#   NE dose.  Measure dwell duration and MAP change over each plateau.
# =============================================================================
plog.checkpoint("Analysis dwell_time: how long clinicians wait at each NE dose")

_DWELL_DOSE_COL = "norepinephrine" if "norepinephrine" in features.columns else None

if _DWELL_DOSE_COL is not None:
    _fd = (
        features[features["stay_id"].isin(ever_vaso_ids)]
        [["stay_id", "time_hour", _DWELL_DOSE_COL, "mbp"]]
        .sort_values(["stay_id", "time_hour"])
        .reset_index(drop=True)
        .copy()
    )
    _fd["dose_r"] = _fd[_DWELL_DOSE_COL].round(2)
    # Mark start of each new plateau (dose change OR new patient)
    _fd["_changed"] = (
        (_fd["dose_r"] != _fd["dose_r"].shift(1)) |
        (_fd["stay_id"] != _fd["stay_id"].shift(1))
    )
    _fd["plateau_id"] = _fd["_changed"].cumsum()

    # Aggregate plateau-level stats (excluding dose == 0)
    _plat_base = (
        _fd.groupby("plateau_id")
        .agg(
            stay_id      =("stay_id",   "first"),
            dose         =("dose_r",    "first"),
            duration_hrs =("time_hour", "count"),
        )
        .reset_index()   # plateau_id becomes a regular column
    )
    # MAP start / end from non-null values
    _map_agg = (
        _fd.dropna(subset=["mbp"])
        .groupby("plateau_id")["mbp"]
        .agg(map_start="first", map_end="last")
        .reset_index()
    )
    _plat = _plat_base.merge(
        _map_agg[["plateau_id", "map_start", "map_end"]],
        on="plateau_id", how="left",
    ).reset_index(drop=True)
    _plat["delta_map"] = _plat["map_end"] - _plat["map_start"]
    _plat = _plat[_plat["dose"] > 0].copy()

    if len(_plat) > 0:
        _plat["dose_bin"] = pd.cut(
            _plat["dose"],
            bins=NEE_BIN_EDGES,
            labels=NEE_BIN_LABELS,
            right=False, include_lowest=True,
        )
        _valid_dbins = [g for g in NEE_BIN_LABELS
                        if (_plat["dose_bin"] == g).sum() >= 5]

        # ── Plot A: dwell time distribution by NE dose bin ───────────────────
        _ncols_dw = min(len(_valid_dbins), 4)
        _nrows_dw = (len(_valid_dbins) + _ncols_dw - 1) // _ncols_dw
        fig, axes_dw = plt.subplots(_nrows_dw, _ncols_dw,
                                     figsize=(4.5 * _ncols_dw, 4 * _nrows_dw),
                                     sharey=False)
        axes_dw = np.array(axes_dw).flatten()

        for _ax_dw, _bl in zip(axes_dw, _valid_dbins):
            _d = _plat[_plat["dose_bin"] == _bl]["duration_hrs"].dropna()
            _max_b = min(int(_d.max()) + 2, 48)
            _ax_dw.hist(_d, bins=range(1, _max_b + 1),
                       color=PALETTE[0], edgecolor="white", linewidth=0.3)
            _ax_dw.axvline(_d.median(), color=PALETTE[2], linewidth=1.8,
                          linestyle="--", label=f"Median: {_d.median():.0f} h")
            _ax_dw.set_title(f"NE {_bl} μg/kg/min\n(n={len(_d):,} episodes)", fontsize=9)
            _ax_dw.set_xlabel("Dwell time (h)", fontsize=8)
            _ax_dw.set_ylabel("Episodes", fontsize=8)
            _ax_dw.legend(fontsize=7)

        for _idx_dw in range(len(_valid_dbins), len(axes_dw)):
            axes_dw[_idx_dw].set_visible(False)

        fig.suptitle(
            f"{SITE_NAME}: How long do clinicians wait at each NE dose before changing?\n"
            f"(consecutive same-dose plateaus; ever-vaso patients, n={len(pat[pat['ever_vaso']==1]):,})",
            fontsize=11,
        )
        fig.tight_layout()
        savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis_dwell_time_by_dose.png",
                    dpi=500, bbox_inches="tight")
        plt.close(fig)
        print("  Saved analysis_dwell_time_by_dose")

        # ── Plot B: dwell time vs MAP change ─────────────────────────────────
        _sc_df = _plat[
            (_plat["duration_hrs"] >= 2) &
            _plat["delta_map"].notna()
        ].copy()

        if len(_sc_df) >= 50:
            fig, axes_sc = plt.subplots(1, 2, figsize=(14, 5))

            # Panel A: scatter dwell time vs delta MAP, colored by NE dose
            _sc = axes_sc[0].scatter(
                _sc_df["duration_hrs"].clip(upper=48),
                _sc_df["delta_map"].clip(-50, 50),
                c=_sc_df["dose"].clip(upper=NEE_PLOT_CAP),
                cmap="viridis", alpha=0.3, s=5, rasterized=True,
            )
            plt.colorbar(_sc, ax=axes_sc[0], label="NE dose (μg/kg/min)")
            axes_sc[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
            axes_sc[0].set_xlabel("Dwell time (h, capped at 48)", fontsize=10)
            axes_sc[0].set_ylabel("ΔMAP over dwell period (mmHg)", fontsize=10)
            axes_sc[0].set_title("Dwell time vs MAP change\n(colored by NE dose)", fontsize=10)

            # Panel B: median delta MAP by dose bin
            _dmap_grp = _sc_df.groupby("dose_bin", observed=True)["delta_map"]
            _med_dmap = pd.concat([
                _dmap_grp.median().rename("median"),
                _dmap_grp.quantile(0.25).rename("q25"),
                _dmap_grp.quantile(0.75).rename("q75"),
                _dmap_grp.count().rename("n"),
            ], axis=1).reset_index()
            _med_dmap = _med_dmap[_med_dmap["dose_bin"].isin(_valid_dbins)]
            _x_idx = np.arange(len(_med_dmap))
            axes_sc[1].bar(_x_idx, _med_dmap["median"], color=PALETTE[0], alpha=0.8,
                           width=0.6)
            axes_sc[1].errorbar(
                _x_idx, _med_dmap["median"],
                yerr=[np.maximum(_med_dmap["median"] - _med_dmap["q25"], 0),
                      np.maximum(_med_dmap["q75"] - _med_dmap["median"], 0)],
                fmt="none", ecolor="black", capsize=4,
            )
            axes_sc[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
            axes_sc[1].set_xticks(_x_idx)
            axes_sc[1].set_xticklabels(
                [str(b) for b in _med_dmap["dose_bin"]], rotation=30, ha="right", fontsize=8,
            )
            axes_sc[1].set_xlabel("NE dose bin (μg/kg/min)", fontsize=10)
            axes_sc[1].set_ylabel("Median ΔMAP (mmHg, IQR bars)", fontsize=10)
            axes_sc[1].set_title("Median MAP change by NE dose bin\n(IQR bars)", fontsize=10)

            fig.suptitle(
                f"{SITE_NAME}: NE dose dwell time and MAP change\n"
                f"(plateau episodes with ≥2h at same dose, n={len(_sc_df):,})",
                fontsize=12,
            )
            fig.tight_layout()
            savefig_robust(fig,PLOT_DIR / f"{SITE_LOWER}_analysis_dwell_vs_map.png",
                        dpi=500, bbox_inches="tight")
            plt.close(fig)
            print("  Saved analysis_dwell_vs_map")
        else:
            print("  Skipped dwell vs MAP scatter (insufficient plateaus)")
    else:
        print("  Skipped dwell-time analysis (no valid plateau data)")
else:
    print("  Skipped dwell-time analysis (norepinephrine column not in features)")

print(f"\nAll figures written to: {PLOT_DIR}")

# =============================================================================
# Save aggregates — federated-safe CSVs + plot copies for upload_to_box_{SITE}
# =============================================================================
plog.checkpoint("Saving aggregate CSVs (15 federated-safe tables)")
AGG_DIR = OUTPUT_ROOT / "output" / f"upload_to_box_{SITE_NAME}" / COHORT_DIR / "epi_analysis"
AGG_DIR.mkdir(parents=True, exist_ok=True)


# ── 1. km_cif_by_nee_bin.csv ─────────────────────────────────────────────────
_rows = []
for _grp in NEE_BIN_LABELS:
    _sub = km0[km0["pre_vaso_nee_group"] == _grp]
    if len(_sub) < sc.MIN_CELL or sc.is_small(_sub["event"].sum()):
        continue
    _n_total  = len(_sub)
    _n_events = int(_sub["event"].sum())
    _kmf = KaplanMeierFitter()
    _kmf.fit(_sub["event_time"], event_observed=_sub["event"])
    _sf   = _kmf.survival_function_["KM_estimate"]
    _cilo = _kmf.confidence_interval_["KM_estimate_lower_0.95"]
    _cihi = _kmf.confidence_interval_["KM_estimate_upper_0.95"]
    _nar  = _kmf.event_table["at_risk"].reindex(_sf.index, method="ffill")
    for _t in _sf.index:
        if sc.is_small(_nar[_t]):
            continue
        _rows.append(dict(nee_bin=_grp, time_hour=_t,
                          cif=1-_sf[_t], ci_lo=1-_cihi[_t], ci_hi=1-_cilo[_t],
                          n_at_risk=int(_nar[_t]), n_total=_n_total, n_events=_n_events))
pd.DataFrame(_rows).to_csv(AGG_DIR / "km_cif_by_nee_bin.csv", index=False)
print("  1/15 km_cif_by_nee_bin.csv")

# ── 2. km_survival_by_nee_bin.csv ────────────────────────────────────────────
# Stratified by nee_t0_group (NEE-equivalent dose at t=0, the very first hour
# of observation).  This is a fixed baseline trait — no immortal time bias.
# Previous versions used pre_vaso_max_nee, which accumulated during the window.
_rows = []
for _grp in NEE_BIN_LABELS:
    _sub = pat[pat["nee_t0_group"] == _grp].dropna(subset=["traj_hours", "death_in_window"])
    if len(_sub) < sc.MIN_CELL:
        continue
    _n_total = len(_sub)
    _kmf = KaplanMeierFitter()
    _kmf.fit(_sub["traj_hours"], event_observed=_sub["death_in_window"])
    _sf   = _kmf.survival_function_["KM_estimate"]
    _cilo = _kmf.confidence_interval_["KM_estimate_lower_0.95"]
    _cihi = _kmf.confidence_interval_["KM_estimate_upper_0.95"]
    _nar  = _kmf.event_table["at_risk"].reindex(_sf.index, method="ffill")
    for _t in _sf.index:
        if sc.is_small(_nar[_t]):
            continue
        _rows.append(dict(nee_bin=_grp, time_hour=_t,
                          km_survival=_sf[_t], ci_lo=_cilo[_t], ci_hi=_cihi[_t],
                          n_at_risk=int(_nar[_t]), n_total=_n_total))
pd.DataFrame(_rows).to_csv(AGG_DIR / "km_survival_by_nee_bin.csv", index=False)
print("  2/15 km_survival_by_nee_bin.csv  [stratified by NEE at t=0]")

# ── 3. km_survival_ever_never_vaso.csv ───────────────────────────────────────
# Stratified by hospital_vaso_category (hospital-level fraction of patients
# receiving vasopressin within the first 4 hours of NE start).
# This replaces ever/never vasopressin stratification, which carries immortal
# time bias: a patient who gets vaso at hour 6 cannot have died before hour 6,
# artificially favouring the "ever vaso" group in early follow-up.
# Hospital category is a fixed baseline trait assigned before follow-up begins.
_rows = []
for _cat in _HOSP_CAT_ORDER:
    _sub = pat[pat["hospital_vaso_category"] == _cat].dropna(
        subset=["traj_hours", "death_in_window"]
    )
    if len(_sub) < sc.MIN_CELL:
        continue
    _n_total = len(_sub)
    _kmf = KaplanMeierFitter()
    _kmf.fit(_sub["traj_hours"], event_observed=_sub["death_in_window"])
    _sf   = _kmf.survival_function_["KM_estimate"]
    _cilo = _kmf.confidence_interval_["KM_estimate_lower_0.95"]
    _cihi = _kmf.confidence_interval_["KM_estimate_upper_0.95"]
    _nar  = _kmf.event_table["at_risk"].reindex(_sf.index, method="ffill")
    for _t in _sf.index:
        if sc.is_small(_nar[_t]):
            continue
        _rows.append(dict(group=_cat, time_hour=_t,
                          km_survival=_sf[_t], ci_lo=_cilo[_t], ci_hi=_cihi[_t],
                          n_at_risk=int(_nar[_t]), n_total=_n_total))
pd.DataFrame(_rows).to_csv(AGG_DIR / "km_survival_ever_never_vaso.csv", index=False)
print("  3/15 km_survival_ever_never_vaso.csv  [stratified by hospital_vaso_category]")

# ── 4. nee_proportion_on_vaso.csv ────────────────────────────────────────────
(binned[["x", "count", "prop", "ci_lo", "ci_hi"]]
 .rename(columns={"x": "nee_bin_mid", "count": "n_obs"})
 .to_csv(AGG_DIR / "nee_proportion_on_vaso.csv", index=False))
print("  4/15 nee_proportion_on_vaso.csv")

# ── 5. nee_vaso_state_hours.csv ──────────────────────────────────────────────
(binned_2c[["x", "total", "prop_never_on", "prop_on_vaso", "prop_came_off"]]
 .rename(columns={"x": "nee_bin_mid", "total": "n_total"})
 .to_csv(AGG_DIR / "nee_vaso_state_hours.csv", index=False))
print("  5/15 nee_vaso_state_hours.csv")

# ── 6. feature_dist_nee_vaso.csv ─────────────────────────────────────────────
_rows = []
for _col, _label in BOX3_FEATURES:
    for _grp in NEE_BIN_LABELS:
        _sub = pat[pat["pre_vaso_nee_group"] == _grp]
        for _status, _smask in [("never_vaso", _sub["ever_vaso"] == 0),
                                 ("ever_vaso",  _sub["ever_vaso"] == 1)]:
            _d = _sub[_smask][_col].dropna()
            if len(_d) < sc.MIN_CELL:
                continue
            _rows.append(dict(feature=_col, nee_bin=_grp, vaso_status=_status,
                              n=len(_d),
                              p5=_d.quantile(0.05), q1=_d.quantile(0.25),
                              median=_d.median(), q3=_d.quantile(0.75),
                              p95=_d.quantile(0.95)))
pd.DataFrame(_rows).to_csv(AGG_DIR / "feature_dist_nee_vaso.csv", index=False)
print("  6/15 feature_dist_nee_vaso.csv")

# ── 7. tod_init_features_binned.csv ──────────────────────────────────────────
_rows = []
for _col, _label in TOD_FEATURES:
    for _h in range(24):
        _d = tod_init[tod_init["vaso_clock_hour"] == _h][_col].dropna()
        if len(_d) < sc.MIN_CELL:
            continue
        _rows.append(dict(feature=_col, clock_hour=_h, n=len(_d),
                          q1=_d.quantile(0.25), median=_d.median(),
                          q3=_d.quantile(0.75), mean=_d.mean()))
pd.DataFrame(_rows, columns=["feature", "clock_hour", "n", "q1", "median", "q3", "mean"]).to_csv(
    AGG_DIR / "tod_init_features_binned.csv", index=False)
print("  7/15 tod_init_features_binned.csv")

# ── 8. tod_init_features_lowess.csv ──────────────────────────────────────────
# Evaluated on a fixed 0-23 h grid (not one row per initiator). Each smoothed value uses the
# nearest frac x N initiators, so N >= MIN_CELL / frac keeps >= MIN_CELL behind every point.
_LOWESS_FRAC = 0.4
_LOWESS_GRID = np.arange(24, dtype=float)
_rows = []
for _col, _label in TOD_FEATURES:
    _sub = tod_init[["vaso_clock_hour", _col]].dropna()
    if len(_sub) < max(20, sc.MIN_CELL / _LOWESS_FRAC):
        continue
    _x = _sub["vaso_clock_hour"].values.astype(float)
    _y = _sub[_col].values.astype(float)
    try:
        _smooth = sm_lowess(_y, _x, frac=_LOWESS_FRAC, xvals=_LOWESS_GRID)
        for _xi, _yi in zip(_LOWESS_GRID, _smooth):
            _rows.append(dict(feature=_col, clock_hour=_xi, lowess_y=_yi))
    except Exception:
        pass
pd.DataFrame(_rows, columns=["feature", "clock_hour", "lowess_y"]).to_csv(
    AGG_DIR / "tod_init_features_lowess.csv", index=False)
print("  8/15 tod_init_features_lowess.csv")

# ── 9. time_to_vaso_hist.csv ─────────────────────────────────────────────────
# Excludes prior-vaso patients: their vaso started before NE (before t=0 on the grid)
_pat_ne_first = pat[~pat["stay_id"].isin(prior_vaso_ids)]
_vt = _pat_ne_first[_pat_ne_first["ever_vaso"] == 1]["first_vaso_hour"].dropna()
_n_total_cohort = len(_pat_ne_first)
_n_never_vaso   = int((_pat_ne_first["ever_vaso"] == 0).sum())
_hist_bins = np.arange(0, 122, 1)  # 1-hour bins
_counts, _edges = np.histogram(_vt, bins=_hist_bins)
sc.suppress(pd.DataFrame(dict(
    bin_left_hour=_edges[:-1],
    bin_right_hour=_edges[1:],
    count=_counts,
    median_hours=_vt.median(),
    p75_hours=_vt.quantile(0.75),
    n_total_cohort=_n_total_cohort,
    n_never_vaso=_n_never_vaso,
)), ["count", "n_total_cohort", "n_never_vaso"]).to_csv(AGG_DIR / "time_to_vaso_hist.csv", index=False)
print("  9/15 time_to_vaso_hist.csv")

# ── 10. wait_time_histograms.csv ─────────────────────────────────────────────
_wait_metric_cols = (
    [f"hrs_nee_gt{round(t*100):03d}" for t in NE_NEE_THRESHOLDS] +
    ([f"hrs_ne_gt{round(t*100):03d}" for t in NE_NEE_THRESHOLDS] if _HAS_NE_COL else []) +
    ["hrs_map_lt65", "hrs_lac_gt2", "hrs_sofa_gt5", "delta_sofa_6h"]
)
_rows = []
for _col in _wait_metric_cols:
    if _col not in wait_df.columns:
        continue
    _d = wait_df[_col].dropna()
    if len(_d) == 0:
        continue
    _is_delta = _col == "delta_sofa_6h"
    if _is_delta:
        _lo_b = max(int(_d.min()) - 1, -15)
        _hi_b = min(int(_d.max()) + 2, 15)
        _bins = list(range(_lo_b, _hi_b + 1))
    else:
        _max_bin = min(int(_d.max()) + 2, 60)
        _bins = list(range(0, _max_bin + 1))
    _counts, _edges = np.histogram(_d, bins=_bins)
    _med = _d.median()
    for _edge, _cnt in zip(_edges[:-1], _counts):
        _rows.append(dict(metric=_col, hours=float(_edge), count=int(_cnt),
                          median=_med, mean=_d.mean()))
sc.suppress(pd.DataFrame(_rows), ["count"]).to_csv(AGG_DIR / "wait_time_histograms.csv", index=False)
print("  10/15 wait_time_histograms.csv")

# ── 11. init_features_by_quartile.csv ────────────────────────────────────────
_rows = []
for _col, _label in INIT_FEATURES:
    _grp_data = [initiators[initiators["nee_init_q"] == _q][_col].dropna().values
                 for _q in Q_LABELS]
    _valid = [_d for _d in _grp_data if len(_d) >= 5]
    _kw_p = np.nan
    _mw_bonf = np.nan
    if len(_valid) >= 2:
        _, _kw_p = scipy_stats.kruskal(*_valid)
    if len(_grp_data[0]) >= 5 and len(_grp_data[3]) >= 5:
        _, _mw_p = scipy_stats.mannwhitneyu(_grp_data[0], _grp_data[3],
                                             alternative="two-sided")
        _mw_bonf = min(_mw_p * N_TESTS, 1.0)
    for _i, (_q, _d) in enumerate(zip(Q_LABELS, _grp_data)):
        if len(_d) < 11:
            continue
        _lo = Q_EDGES[_i];   _hi = Q_EDGES[_i + 1]
        _sem_q = np.std(_d, ddof=1) / np.sqrt(len(_d)) if len(_d) > 1 else np.nan
        _rows.append(dict(
            feature=_col, quartile_label=_q,
            nee_lo=None if not np.isfinite(_lo) else _lo,
            nee_hi=None if not np.isfinite(_hi) else _hi,
            n=len(_d),
            mean=float(np.mean(_d)),
            ci_lo_mean=float(np.mean(_d) - 1.96 * _sem_q) if not np.isnan(_sem_q) else np.nan,
            ci_hi_mean=float(np.mean(_d) + 1.96 * _sem_q) if not np.isnan(_sem_q) else np.nan,
            p5=np.percentile(_d, 5), q1=np.percentile(_d, 25),
            median=np.median(_d),    q3=np.percentile(_d, 75),
            p95=np.percentile(_d, 95),
            kw_p=_kw_p, mw_q1q4_p_bonf=_mw_bonf,
        ))
pd.DataFrame(_rows).to_csv(AGG_DIR / "init_features_by_quartile.csv", index=False)
print("  11/15 init_features_by_quartile.csv")

# ── 12. init_features_by_nee_bin.csv ─────────────────────────────────────────
_rows = []
for _col, _label in INIT_FEATURES:
    for _grp in NEE_BIN_LABELS:
        _d = initiators[initiators["nee_init_bin"] == _grp][_col].dropna()
        if len(_d) < 11:
            continue
        _sem_b = _d.std(ddof=1) / np.sqrt(len(_d)) if len(_d) > 1 else np.nan
        _rows.append(dict(
            feature=_col, nee_bin=_grp, n=len(_d),
            mean=_d.mean(),
            ci_lo_mean=_d.mean() - 1.96 * _sem_b if not np.isnan(_sem_b) else np.nan,
            ci_hi_mean=_d.mean() + 1.96 * _sem_b if not np.isnan(_sem_b) else np.nan,
            p5=_d.quantile(0.05), q1=_d.quantile(0.25),
            median=_d.median(), q3=_d.quantile(0.75),
            p95=_d.quantile(0.95),
        ))
pd.DataFrame(_rows).to_csv(AGG_DIR / "init_features_by_nee_bin.csv", index=False)
print("  12/15 init_features_by_nee_bin.csv")

# ── 13. vasopressor_combinations.csv ─────────────────────────────────────────
_DRUG_DEFS_13 = [
    ("action_vaso",    "VASO"),
    ("norepinephrine", "NE"),
    ("phenylephrine",  "PHENYL"),
    ("dopamine",       "DOPA"),
    ("epinephrine",    "EPI"),
    ("angiotensin ii", "ANGII"),
]
_avail_drugs_13 = [(col, name) for col, name in _DRUG_DEFS_13 if col in features.columns]
if _avail_drugs_13:
    _N13 = len(pat)
    _combo13 = pat[["stay_id"]].copy()
    for _col13, _name13 in _avail_drugs_13:
        _any13 = features.groupby("stay_id")[_col13].max() > 0
        _combo13[f"any_{_name13}"] = _combo13["stay_id"].map(_any13).fillna(False)
    _ac13 = [f"any_{n}" for _, n in _avail_drugs_13]
    _combo13["n_drug_types"] = _combo13[_ac13].sum(axis=1)
    _fh13 = {}
    for _col13, _name13 in _avail_drugs_13:
        _pos13 = features.loc[features[_col13] > 0].groupby("stay_id")["time_hour"].min()
        _fh13[_name13] = _combo13["stay_id"].map(_pos13)
    _first13 = pd.DataFrame(_fh13, index=_combo13.index)
    # idxmin raises ValueError on all-NA rows (patients with no positive dose
    # recorded for any drug — e.g., NE trajectory is all-zero for that patient).
    # Apply row-wise, returning NaN for patients with no drug data.
    _combo13["first_drug"] = _first13.apply(
        lambda row: row.idxmin() if row.notna().any() else np.nan, axis=1
    )
    _rows13 = []
    for _col13, _name13 in _avail_drugs_13:
        _ac_i = f"any_{_name13}"
        _n_any13    = int(_combo13[_ac_i].sum())
        _n_single13 = int((_combo13[_ac_i] & (_combo13["n_drug_types"] == 1)).sum())
        _n_first13  = int((_combo13["first_drug"] == _name13).sum())
        _row13 = dict(
            drug=_name13,
            n_any_use=_n_any13,         pct_any_use=round(_n_any13/_N13*100, 1) if _N13 else None,
            n_single_agent=_n_single13, pct_single_agent=round(_n_single13/_N13*100, 1) if _N13 else None,
            n_first_agent=_n_first13,   pct_first_agent=round(_n_first13/_N13*100, 1) if _N13 else None,
            n_total_patients=_N13,
        )
        for _col2_13, _name2_13 in _avail_drugs_13:
            _ac_j = f"any_{_name2_13}"
            if _name2_13 == _name13:
                _row13[f"n_combined_{_name2_13}"]   = None
                _row13[f"pct_combined_{_name2_13}"] = None
            else:
                _nb13 = int((_combo13[_ac_i] & _combo13[_ac_j]).sum())
                _row13[f"n_combined_{_name2_13}"]   = _nb13
                _row13[f"pct_combined_{_name2_13}"] = round(_nb13/_N13*100, 1) if _N13 else None
        _rows13.append(_row13)
    _df13 = pd.DataFrame(_rows13)
    for _nc in [c for c in _df13 if c.startswith("n_") and c != "n_total_patients"]:
        _df13 = sc.suppress(_df13, [_nc], ["pct_" + _nc[2:]])
    _df13.to_csv(AGG_DIR / "vasopressor_combinations.csv", index=False)
    print("  13/15 vasopressor_combinations.csv")

    # ── 13b. vaso_timing_summary.csv ─────────────────────────────────────────
    # Federated-safe aggregate: for vasopressin recipients, per-drug summary of
    # timing difference (first co-drug dose − first vasopressin dose).
    # Negative = co-drug started before vasopressin;
    # positive = co-drug started after vasopressin.
    #
    # NE is handled separately from the other co-drugs.  Every other drug is
    # timed off the hourly grid, which begins at t=0 = NE start, so a grid-based
    # NE row is degenerate (first NE hour is 0 for essentially everyone) and
    # structurally cannot see vasopressin that started BEFORE NE.  The NE rows
    # below instead use the cohort timestamps (first_norepi_time,
    # first_vaso_time), which cover the whole hospitalization, so:
    #   direction == "before" → NE first, then vasopressin (the usual order)
    #   direction == "after"  → VASOPRESSIN GIVEN BEFORE NE; n is the count of
    #                           such patients and median_h/IQR the lead time
    _TIMING_SUPPRESS_K = sc.MIN_CELL

    def _timing_row(drug, direction, series, basis):
        _n = len(series)
        if _n < _TIMING_SUPPRESS_K:
            return {"drug": drug, "direction": direction, "n": None if sc.is_small(_n) else _n,
                    "suppressed": True, "median_h": None,
                    "q25_h": None, "q75_h": None, "basis": basis}
        return {"drug": drug, "direction": direction, "n": _n,
                "suppressed": False,
                "median_h": round(float(series.median()), 2),
                "q25_h":   round(float(series.quantile(0.25)), 2),
                "q75_h":   round(float(series.quantile(0.75)), 2),
                "basis": basis}

    if "VASO" in _first13.columns:
        _vaso_mask13 = _combo13["any_VASO"]
        _timing_sum_rows = []
        for _, _name13 in _avail_drugs_13:
            if _name13 in ("VASO", "NE"):
                continue
            _ac_j13 = f"any_{_name13}"
            if _ac_j13 not in _combo13.columns:
                continue
            _both_mask13 = _vaso_mask13 & _combo13[_ac_j13]
            _diff13 = (
                _first13.loc[_both_mask13, _name13] - _first13.loc[_both_mask13, "VASO"]
            ).dropna()
            if len(_diff13) == 0:
                continue
            for _direction, _sub in [
                ("before", _diff13[_diff13 < 0]),
                ("after",  _diff13[_diff13 > 0]),
                ("all",    _diff13),
            ]:
                _timing_sum_rows.append(
                    _timing_row(_name13, _direction, _sub, "hourly_grid")
                )

        # ── NE vs vasopressin from cohort timestamps ─────────────────────────
        if {"first_norepi_time", "first_vaso_time"} <= set(pat.columns):
            _ne_ts13 = pd.to_datetime(
                pat["first_norepi_time"], utc=True, errors="coerce"
            ).dt.tz_localize(None)
            _vs_ts13 = pd.to_datetime(
                pat["first_vaso_time"], utc=True, errors="coerce"
            ).dt.tz_localize(None)
            # Same sign convention as the grid-based rows above:
            # negative = NE before vasopressin, positive = vasopressin first.
            _ne_diff13 = ((_ne_ts13 - _vs_ts13).dt.total_seconds() / 3600).dropna()

            if len(_ne_diff13):
                for _direction, _sub in [
                    ("before", _ne_diff13[_ne_diff13 < 0]),
                    ("after",  _ne_diff13[_ne_diff13 > 0]),
                    ("all",    _ne_diff13),
                ]:
                    _timing_sum_rows.append(
                        _timing_row("NE", _direction, _sub, "cohort_timestamps")
                    )
                _n_vf13 = int((_ne_diff13 > 0).sum())
                _n_sim13 = int((_ne_diff13 == 0).sum())
                print(f"  14/15 vasopressin before NE: {_n_vf13:,} / {len(_ne_diff13):,} "
                      f"vasopressin recipients ({_n_vf13/len(_ne_diff13)*100:.1f}%)"
                      + (f"; {_n_sim13:,} simultaneous" if _n_sim13 else ""))
        else:
            print("  14/15 NE timing rows skipped (first_vaso_time not in cohort)")

        if _timing_sum_rows:
            pd.DataFrame(_timing_sum_rows).to_csv(AGG_DIR / "vaso_timing_summary.csv", index=False)
            print("  14/15 vaso_timing_summary.csv")
        else:
            print("  14/15 vaso_timing_summary empty — skipped")
    else:
        print("  14/15 skipped vaso_timing_summary (no VASO feature column)")
else:
    print("  13/15 skipped vasopressor_combinations (no drug columns in features)")

print(f"\nAggregate CSVs written to: {AGG_DIR}")

# which definition of "at initiation" these CSVs use (read by 07 / 12 / 09 so sites are never mixed)
import json as _json
_mk = OUT_DIR.parent / "definitions.json"
_cur = _json.loads(_mk.read_text(encoding="utf-8")) if _mk.exists() else {}
_cur["initiation_snapshot"] = "hour_before_initiation"
_mk.write_text(_json.dumps(_cur, indent=2), encoding="utf-8")

# ── 15. log_nee_at_init_lm.csv + log_nee_at_init_lm_std.csv ─────────────────
# OLS of log(NEE at vasopressin initiation) on demographics + clinical covariates.
# Population: vasopressin initiators with nee_at_init > 0.
# Continuous predictors standardized per 1-SD so β is comparable across sites.
try:
    import re as _re15
    import statsmodels.formula.api as _smf15

    _lm15 = initiators[
        ["stay_id", "nee_at_init", "age", "gender", "race",
         "sofa_at_init", "lac_at_init", "mbp_at_init",
         "ventil_at_init", "rrt_at_init", "steroid_at_init"]
    ].copy()
    _lm15 = _lm15[_lm15["nee_at_init"] > 0].copy()
    _lm15["log_nee"] = np.log(_lm15["nee_at_init"])

    _lm15["female"] = (
        _lm15["gender"].astype(str).str.upper().str.startswith("F")
    ).astype(float)

    _RACE_MAP_15 = {
        "white": "White",
        "black or african american": "Black",
        "black/african american": "Black",
        "black/african": "Black",
        "hispanic": "Hispanic",
        "hispanic or latino": "Hispanic",
        "asian": "Asian",
    }
    _lm15["race_cat"] = (
        _lm15["race"].str.strip().str.lower().map(_RACE_MAP_15).fillna("Other/Unknown")
    )

    _lm15_mu_sd = {}
    for _c15 in ["age", "sofa_at_init", "lac_at_init", "mbp_at_init"]:
        _mu15 = _lm15[_c15].mean()
        _sd15 = _lm15[_c15].std()
        _lm15[f"{_c15}_z"] = (_lm15[_c15] - _mu15) / _sd15 if _sd15 > 0 else 0.0
        _lm15_mu_sd[_c15] = {"mean": round(float(_mu15), 4), "sd": round(float(_sd15), 4)}

    _lm15 = _lm15.dropna(subset=[
        "log_nee", "age_z", "female", "sofa_at_init_z",
        "lac_at_init_z", "mbp_at_init_z",
        "ventil_at_init", "rrt_at_init", "steroid_at_init",
    ])

    _formula15 = (
        "log_nee ~ age_z + female"
        " + C(race_cat, Treatment('Black'))"
        " + sofa_at_init_z + lac_at_init_z + mbp_at_init_z"
        " + ventil_at_init + rrt_at_init + steroid_at_init"
    )
    _mod15 = _smf15.ols(_formula15, data=_lm15).fit()
    _ci15  = _mod15.conf_int()
    _ci15.columns = ["ci_lo", "ci_hi"]

    _LABEL_MAP_15 = {
        "age_z":           "Age per 1-SD",
        "female":          "Female vs Male",
        "sofa_at_init_z":  "SOFA at initiation per 1-SD",
        "lac_at_init_z":   "Lactate at initiation per 1-SD",
        "mbp_at_init_z":   "MAP at initiation per 1-SD",
        "ventil_at_init":  "Ventilated at initiation",
        "rrt_at_init":     "RRT at initiation",
        "steroid_at_init": "Steroid at initiation",
    }

    def _param_label_15(p):
        if p == "Intercept":
            return "Intercept"
        m = _re15.search(r"race_cat.*\[T\.(.+?)\]", p)
        if m:
            return f"Race: {m.group(1)} vs Black"
        return _LABEL_MAP_15.get(p, p)

    _lm_rows15 = []
    for _p, _coef, _cilo, _cihi, _pv in zip(
        _mod15.params.index, _mod15.params.values,
        _ci15["ci_lo"].values, _ci15["ci_hi"].values,
        _mod15.pvalues.values,
    ):
        _lm_rows15.append(dict(
            param=_p,
            label=_param_label_15(_p),
            beta=round(float(_coef), 4),
            ci_lo=round(float(_cilo), 4),
            ci_hi=round(float(_cihi), 4),
            pval=round(float(_pv), 4),
            n_obs=int(_mod15.nobs),
            r2=round(float(_mod15.rsquared), 4),
        ))
    pd.DataFrame(_lm_rows15).to_csv(AGG_DIR / "log_nee_at_init_lm.csv", index=False)
    pd.DataFrame([
        {"covariate": k, **v} for k, v in _lm15_mu_sd.items()
    ]).to_csv(AGG_DIR / "log_nee_at_init_lm_std.csv", index=False)
    print(f"  15/15 log_nee_at_init_lm.csv  (n={int(_mod15.nobs):,}; R²={_mod15.rsquared:.3f})")
except Exception as _e15:
    # A stub where the table would be, so a failed fit is visible downstream, not a missing file.
    # Error type only: the message can carry data values.
    pd.DataFrame([{"model_status": "failed", "error_type": type(_e15).__name__}]).to_csv(
        AGG_DIR / "log_nee_at_init_lm.csv", index=False)
    print(f"  15/15 FAILED log_nee_at_init_lm ({type(_e15).__name__}), wrote a failed stub: {_e15}")

plog.finish(f"tables in {AGG_DIR}, figures in {PLOT_DIR}")
