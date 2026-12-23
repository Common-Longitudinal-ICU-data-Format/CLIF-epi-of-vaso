# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
CLIF 2.1.0 cohort identification and hourly feature extraction.

Three cohorts are identified, all anchored at t=0 = first NE administration:

  Sepsis-3 (CMS): CMS qualifying IV abx + blood culture within 24 h of each other
                  + lactate > 2 mmol/L, all within ±24 h of NE start.
                  Filter cascade shows each sub-step (culture in window → abx in
                  window → paired within 24h → elevated lactate).

  Rhee/CDC ASE (hand-coded):
                  Blood culture within ±24 h of NE start
                  + first qualifying IV abx within 2 calendar days of culture
                  + ≥4 consecutive qualifying antibiotic days (≤1-day gap allowed),
                    or antibiotic course running until ≤1 day before discharge/death
                  + lactate >= 2 mmol/L within ±24 h of NE start.

  Rhee/CDC ASE (clifpy):
                  clifpy.utils.ase.compute_ase output (blood culture + QAD +
                  organ dysfunction; RIT applied), then post-filtered to keep only
                  episodes where blood_culture_dttm is within ±24 h of NE start
                  so that t=0 anchoring is consistent with the other definitions.
                  Organ-dysfunction criterion breakdown stored as NOTE: rows in the
                  filter CSV (vasopressor / IMV / AKI / thrombocytopenia /
                  hyperbilirubinemia / lactate; non-exclusive per patient).

Outputs (OUTPUT_ROOT/output/patient_level_data_<SITE_NAME>/ — PHI, local only):
  cohort_sepsis3.parquet        — Sepsis-3 cohort demographics and outcomes
  cohort_rhee.parquet           — Rhee/CDC ASE cohort demographics and outcomes
  cohort_rhee_clifpy.parquet    — Rhee/CDC ASE (clifpy) cohort
  features.parquet              — hourly features for union of all three cohorts
  cohort_filter_counts_sepsis3.csv
  cohort_filter_counts_rhee.csv
  cohort_filter_counts_rhee_clifpy.csv
"""

import sys
import io
import warnings

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
elif sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
from pathlib import Path

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))
import pipeline_log as plog              # noqa: E402  (needs the path insert above)

try:
    from clifpy import ClifOrchestrator
    from clifpy.utils.sofa import REQUIRED_SOFA_CATEGORIES_BY_TABLE, DEVICE_RANK_DICT
    from clifpy.utils.comorbidity import calculate_cci
    from clifpy.utils.ase import compute_ase
except ModuleNotFoundError:
    print("Install clifpy: pip install clifpy>=0.5.0")
    sys.exit(1)

warnings.filterwarnings("ignore")


def _load_site_config():
    """Load config/config.py by file path to avoid namespace-package collision."""
    import importlib.util as _ilu
    cfg_path = Path(__file__).parent.parent / "config" / "config.py"
    if not cfg_path.exists():
        return None
    spec = _ilu.spec_from_file_location("clif_site_config", cfg_path)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Configuration — defaults (override in config/config.py)
# ---------------------------------------------------------------------------
CLIF_DIR    = None   # REQUIRED
OUTPUT_ROOT = None   # REQUIRED
SITE_NAME   = "UCMC"
TIMEZONE = "UTC"
TRAJECTORY_HOURS = 120
NE_WINDOW_HOURS = 24   # NE start must fall within ±this many hours of the infection anchor
MIN_NE_RECORDS = 2     # ≥2 NE administrations
SOFA_THRESHOLD = 2.0   # kept for config compatibility; not used as inclusion criterion
LACTATE_THRESHOLD = 2.0
MAP_THRESHOLD = 65.0

STEROID_CATEGORIES = [
    "hydrocortisone", "dexamethasone", "methylprednisolone",
    "fludrocortisone", "prednisolone", "prednisone",
]
VASOPRESSOR_CATEGORIES = [
    "norepinephrine", "epinephrine", "phenylephrine",
    "vasopressin", "dopamine", "angiotensin ii",
]

_cfg = _load_site_config()
if _cfg is not None:
    for _k in (
        "CLIF_DIR", "OUTPUT_ROOT", "SITE_NAME", "TIMEZONE", "TRAJECTORY_HOURS",
        "NE_WINDOW_HOURS",
        "MIN_NE_RECORDS", "SOFA_THRESHOLD", "LACTATE_THRESHOLD", "MAP_THRESHOLD",
        "STEROID_CATEGORIES", "VASOPRESSOR_CATEGORIES",
    ):
        if hasattr(_cfg, _k):
            globals()[_k] = getattr(_cfg, _k)
    del _k
del _cfg

if CLIF_DIR is None or OUTPUT_ROOT is None:
    sys.exit(
        "ERROR: CLIF_DIR and OUTPUT_ROOT are not configured.\n"
        "Copy config/config.example.py to config/config.py and set your site-specific paths."
    )

PATIENT_LEVEL_DIR = OUTPUT_ROOT / "output" / f"patient_level_data_{SITE_NAME}"


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def tz_coerce(s: pd.Series, tz: str) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        if s.dt.tz is None:
            return s.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
        return s.dt.tz_convert(tz)
    return s


def tz_strip(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s) and s.dt.tz is not None:
        return s.dt.tz_localize(None)
    return s


def to_naive_utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True).dt.tz_localize(None)


def lower_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and strip every *_category column in place, so the lowercase literals in
    this script match whatever capitalisation a site uses. Maps the distinct values rather
    than every row, which keeps memory flat on large tables."""
    for c in [c for c in df.columns if c.endswith("_category")]:
        df[c] = df[c].map({v: str(v).strip().lower() for v in df[c].dropna().unique()})
    return df


# ---------------------------------------------------------------------------
# Phase A-1: NE starts — t=0 anchor
# ---------------------------------------------------------------------------
def get_all_ne_starts(clif_dir: Path) -> pd.DataFrame:
    """First NE administration per hospitalization with ≥MIN_NE_RECORDS records.

    No infection constraint — sepsis criteria are checked separately within
    a ±24 h window around this anchor.
    Returns: hospitalization_id, first_norepi_time
    """
    meds = lower_categories(pd.read_parquet(clif_dir / "clif_medication_admin_continuous.parquet"))
    ne = meds[meds["med_category"] == "norepinephrine"][
        ["hospitalization_id", "admin_dttm"]
    ].copy()
    ne["admin_dttm"] = to_naive_utc(ne["admin_dttm"])
    ne_agg = (ne.groupby("hospitalization_id")
                .agg(first_norepi_time=("admin_dttm", "min"),
                     n_ne=("admin_dttm", "count"))
                .reset_index())
    return ne_agg[ne_agg["n_ne"] >= MIN_NE_RECORDS].drop(columns="n_ne")


# ---------------------------------------------------------------------------
# Phase A-2: Shared source data helpers
# ---------------------------------------------------------------------------
def get_abx_records(clif_dir: Path) -> pd.DataFrame:
    """CMS qualifying IV antibiotics with UTC timestamp and calendar date."""
    meds_i = pd.read_parquet(clif_dir / "clif_medication_admin_intermittent.parquet")
    abx = meds_i[meds_i["med_group"].str.lower() == "cms_sepsis_qualifying_antibiotics"][
        ["hospitalization_id", "admin_dttm"]
    ].copy()
    abx["admin_dttm"] = to_naive_utc(abx["admin_dttm"])
    abx["abx_date"] = abx["admin_dttm"].dt.date
    return abx


def get_blood_cultures(clif_dir: Path) -> pd.DataFrame:
    """Blood buffy-coat culture records with UTC timestamp and calendar date."""
    cultures = lower_categories(pd.read_parquet(clif_dir / "clif_microbiology_culture.parquet"))
    blood_cx = cultures[
        (cultures["fluid_category"] == "blood_buffy") &
        cultures["collect_dttm"].notna() &
        (cultures["method_category"] == "culture")
    ][["hospitalization_id", "collect_dttm"]].copy()
    blood_cx["collect_dttm"] = to_naive_utc(blood_cx["collect_dttm"])
    blood_cx["culture_date"] = blood_cx["collect_dttm"].dt.date
    return blood_cx


# ---------------------------------------------------------------------------
# Phase A-3a: Sepsis-3 (CMS) cohort
# ---------------------------------------------------------------------------
def identify_sepsis3_cohort(
    clif_dir: Path,
    ne_df: pd.DataFrame,
    window_hours: int = 24,
) -> tuple:
    """Sepsis-3 (CMS) criteria, anchored on the infection event:
      1. Blood culture during hospitalization
      2. CMS qualifying IV abx during hospitalization
      3. Abx + culture within 24 h of each other (presumed infection)
      4. NE start within ±window_hours of the presumed infection time
      5. Lactate > LACTATE_THRESHOLD within ±window_hours of presumed infection time

    Steps 1–3 identify the infection event; step 4 then requires shock onset
    (t=0 = first NE administration) to fall within ±window_hours of it.  When a
    patient has several qualifying abx/culture pairs, candidates are first
    restricted to those within ±window_hours of NE start and the earliest
    remaining pair becomes `presumed_infection_dttm`, so a patient qualifies if
    ANY qualifying pair sits inside the window.

    Returns: (result_df, step_counts)
      result_df — hospitalization_id, presumed_infection_dttm, initial_lactate
      step_counts — list of {"step": ..., "n_hospitalizations": ...} dicts for the
        filter cascade, including exclusion rows for each sub-step.
    """
    n_ne = len(ne_df)

    abx = get_abx_records(clif_dir)
    blood_cx = get_blood_cultures(clif_dir)

    ne = ne_df[["hospitalization_id", "first_norepi_time"]].copy()
    ne["t0"] = to_naive_utc(pd.to_datetime(ne["first_norepi_time"], utc=True))

    # Infection criteria are searched across the full hospitalization; the ±window
    # constraint relative to NE start is applied to the resulting anchor below.
    abx_win = abx.merge(ne[["hospitalization_id"]], on="hospitalization_id")
    cx_win  = blood_cx.merge(ne[["hospitalization_id"]], on="hospitalization_id")

    # Sub-step counts for the cascade
    n_cx     = cx_win["hospitalization_id"].nunique()
    ids_cx   = set(cx_win["hospitalization_id"])
    ids_abx  = set(abx_win["hospitalization_id"])
    n_abx_cx = len(ids_cx & ids_abx)   # patients with BOTH during hospitalization

    # Pair abx + culture within 24 h of each other
    paired = abx_win[["hospitalization_id", "admin_dttm"]].merge(
        cx_win[["hospitalization_id", "collect_dttm"]], on="hospitalization_id"
    )
    paired["diff_h"] = (
        (paired["admin_dttm"] - paired["collect_dttm"]).dt.total_seconds().abs() / 3600
    )
    paired = paired[paired["diff_h"] <= 24].copy()
    paired["infection_anchor"] = paired[["admin_dttm", "collect_dttm"]].min(axis=1)
    n_paired = paired["hospitalization_id"].nunique()

    # NE start (t=0) must fall within ±window_hours of the presumed infection.
    # Restrict candidate pairs to that window first, then take the earliest
    # remaining pair as the anchor — a patient qualifies on ANY pair in window.
    paired = paired.merge(ne[["hospitalization_id", "t0"]], on="hospitalization_id", how="left")
    paired["ne_to_infection_h"] = (
        (paired["t0"] - paired["infection_anchor"]).dt.total_seconds().abs() / 3600
    )
    paired = paired[paired["ne_to_infection_h"] <= window_hours]

    infection = (paired.groupby("hospitalization_id")
                       .agg(presumed_infection_dttm=("infection_anchor", "min"))
                       .reset_index())
    n_ne_win = len(infection)

    def _build_steps(n_lactate: int) -> list:
        return [
            {
                "step": "No blood culture during hospitalization (excluded)",
                "n_hospitalizations": n_ne - n_cx,
            },
            {
                "step": "Blood culture during hospitalization",
                "n_hospitalizations": n_cx,
            },
            {
                "step": "No IV abx during hospitalization (excluded)",
                "n_hospitalizations": n_cx - n_abx_cx,
            },
            {
                "step": "IV abx AND blood culture during hospitalization",
                "n_hospitalizations": n_abx_cx,
            },
            {
                "step": "Abx + culture not within 24 h of each other (excluded)",
                "n_hospitalizations": n_abx_cx - n_paired,
            },
            {
                "step": "Presumed infection: abx + culture within 24 h of each other",
                "n_hospitalizations": n_paired,
            },
            {
                "step": (
                    f"NE start not within ±{window_hours} h of presumed infection (excluded)"
                ),
                "n_hospitalizations": n_paired - n_ne_win,
            },
            {
                "step": (
                    f"Presumed infection with NE start within ±{window_hours} h"
                ),
                "n_hospitalizations": n_ne_win,
            },
            {
                "step": (
                    f"Lactate ≤{LACTATE_THRESHOLD} or missing"
                    f" within ±{window_hours} h of presumed infection (excluded)"
                ),
                "n_hospitalizations": n_ne_win - n_lactate,
            },
            {
                "step": (
                    "Sepsis-3 (CMS): presumed infection + lactate"
                    f" >{LACTATE_THRESHOLD} mmol/L within ±{window_hours} h of infection"
                ),
                "n_hospitalizations": n_lactate,
            },
        ]

    if infection.empty:
        infection["initial_lactate"] = np.nan
        return infection, _build_steps(0)

    # Lactate check: within ±window_hours of presumed_infection_dttm (not NE start)
    labs = lower_categories(pd.read_parquet(clif_dir / "clif_labs.parquet"))
    lac_df = labs[labs["lab_category"] == "lactate"][
        ["hospitalization_id", "lab_result_dttm", "lab_value_numeric"]
    ].copy()
    lac_df["lab_result_dttm"] = to_naive_utc(lac_df["lab_result_dttm"])

    lac_merged = lac_df.merge(
        infection[["hospitalization_id", "presumed_infection_dttm"]], on="hospitalization_id"
    )
    lac_merged["lac_win_start"] = (
        lac_merged["presumed_infection_dttm"] - pd.Timedelta(hours=window_hours)
    )
    lac_merged["lac_win_end"] = (
        lac_merged["presumed_infection_dttm"] + pd.Timedelta(hours=window_hours)
    )
    lac_win = lac_merged[
        (lac_merged["lab_result_dttm"] >= lac_merged["lac_win_start"]) &
        (lac_merged["lab_result_dttm"] <= lac_merged["lac_win_end"]) &
        lac_merged["lab_value_numeric"].notna()
    ]

    initial_lac = (
        lac_win.sort_values("lab_result_dttm")
        .groupby("hospitalization_id")[["lab_value_numeric", "lab_result_dttm"]]
        .first()
        .reset_index()
        .rename(columns={"lab_value_numeric": "initial_lactate",
                         "lab_result_dttm": "initial_lactate_dttm"})
    )

    elevated_ids = set(lac_win.loc[lac_win["lab_value_numeric"] > LACTATE_THRESHOLD, "hospitalization_id"])
    infection = infection[infection["hospitalization_id"].isin(elevated_ids)].copy()
    infection = infection.merge(initial_lac, on="hospitalization_id", how="left")
    return infection, _build_steps(len(infection))


# ---------------------------------------------------------------------------
# Phase A-3b: Rhee/CDC ASE cohort — hand-coded ("rhee")
# ---------------------------------------------------------------------------
def identify_rhee_cohort(
    clif_dir: Path,
    ne_df: pd.DataFrame,
    mortality_df: pd.DataFrame,
    window_hours: int = 24,
) -> tuple:
    """Rhee/CDC Adult Sepsis Event criteria, anchored on the infection event:
      1. Blood culture drawn within ±window_hours of NE start (t=0)
      2. First qualifying IV abx within 2 calendar days of culture date
      3. ≥4 consecutive qualifying antibiotic calendar days (≤1-day gap allowed),
         OR antibiotic course runs until ≤1 day before discharge/death

    Candidate cultures are restricted to the ±window_hours window around NE start
    before the earliest one is chosen, so a patient qualifies if ANY blood culture
    sits within the window; the QAD logic then runs from that culture.

    Returns: (result_df, step_counts)
      result_df — hospitalization_id, blood_culture_dttm
      step_counts — filter-cascade rows for the culture window and QAD criteria
    """
    def _empty() -> tuple:
        return (
            pd.DataFrame(columns=["hospitalization_id", "blood_culture_dttm"]),
            [{"step": (f"No blood culture within ±{window_hours} h of NE start"
                       " (excluded)"),
              "n_hospitalizations": len(ne_df)},
             {"step": (f"Blood culture within ±{window_hours} h of NE start"),
              "n_hospitalizations": 0},
             {"step": ("Rhee/CDC ASE: <4 consecutive qualifying abx days"
                       " and course not ended near discharge/death (excluded)"),
              "n_hospitalizations": 0}],
        )

    abx = get_abx_records(clif_dir)
    blood_cx = get_blood_cultures(clif_dir)

    ne = ne_df[["hospitalization_id", "first_norepi_time"]].copy()
    ne["t0"] = to_naive_utc(pd.to_datetime(ne["first_norepi_time"], utc=True))

    # Step 1: Blood culture within ±window_hours of NE start (t=0)
    cx_win = blood_cx.merge(ne[["hospitalization_id", "t0"]], on="hospitalization_id").copy()
    cx_win["ne_to_culture_h"] = (
        (cx_win["t0"] - cx_win["collect_dttm"]).dt.total_seconds().abs() / 3600
    )
    cx_win = cx_win[cx_win["ne_to_culture_h"] <= window_hours]
    if cx_win.empty:
        return _empty()

    n_cx_win = cx_win["hospitalization_id"].nunique()
    steps = [
        {"step": f"No blood culture within ±{window_hours} h of NE start (excluded)",
         "n_hospitalizations": len(ne_df) - n_cx_win},
        {"step": f"Blood culture within ±{window_hours} h of NE start",
         "n_hospitalizations": n_cx_win},
    ]

    earliest_cx = (cx_win.sort_values("collect_dttm")
                         .groupby("hospitalization_id")
                         .first()
                         .reset_index()[["hospitalization_id", "collect_dttm", "culture_date"]])

    # Step 2: First qualifying IV abx within 2 calendar days of culture
    abx_cx = abx.merge(earliest_cx[["hospitalization_id", "culture_date"]], on="hospitalization_id")
    abx_cx["day_diff"] = (
        pd.to_datetime(abx_cx["abx_date"]) -
        pd.to_datetime(abx_cx["culture_date"])
    ).dt.days.abs()
    qualifying_abx = abx_cx[abx_cx["day_diff"] <= 2].copy()
    if qualifying_abx.empty:
        steps.append({
            "step": ("Rhee/CDC ASE: <4 consecutive qualifying abx days"
                     " and course not ended near discharge/death (excluded)"),
            "n_hospitalizations": n_cx_win,
        })
        return pd.DataFrame(columns=["hospitalization_id", "blood_culture_dttm"]), steps

    first_abx = (qualifying_abx.sort_values("abx_date")
                                .groupby("hospitalization_id")["abx_date"]
                                .first()
                                .reset_index()
                                .rename(columns={"abx_date": "first_abx_date"}))

    candidates = earliest_cx.merge(first_abx, on="hospitalization_id")
    if candidates.empty:
        steps.append({
            "step": ("Rhee/CDC ASE: <4 consecutive qualifying abx days"
                     " and course not ended near discharge/death (excluded)"),
            "n_hospitalizations": n_cx_win,
        })
        return pd.DataFrame(columns=["hospitalization_id", "blood_culture_dttm"]), steps

    # Step 3: ≥4 consecutive antibiotic calendar days (≤1-day gap allowed)
    cand_ids = set(candidates["hospitalization_id"])
    abx_cands = (abx[abx["hospitalization_id"].isin(cand_ids)]
                 [["hospitalization_id", "abx_date"]]
                 .drop_duplicates()
                 .merge(candidates[["hospitalization_id", "first_abx_date"]], on="hospitalization_id"))
    abx_cands = abx_cands[abx_cands["abx_date"] >= abx_cands["first_abx_date"]].copy()
    abx_cands["abx_date_dt"] = pd.to_datetime(abx_cands["abx_date"])
    abx_cands = abx_cands.sort_values(["hospitalization_id", "abx_date_dt"])

    abx_cands["prev_dt"] = (abx_cands.groupby("hospitalization_id")["abx_date_dt"]
                                      .shift(1))
    abx_cands["gap_days"] = (
        (abx_cands["abx_date_dt"] - abx_cands["prev_dt"]).dt.days.fillna(1)
    )
    # gap > 2 means >1 calendar-day gap → break in consecutive run
    abx_cands["new_run"] = (abx_cands["gap_days"] > 2).astype(int)
    first_row = abx_cands.groupby("hospitalization_id").cumcount() == 0
    abx_cands.loc[first_row, "new_run"] = 1
    abx_cands["run_id"] = abx_cands.groupby("hospitalization_id")["new_run"].cumsum()

    run_lengths = (abx_cands.groupby(["hospitalization_id", "run_id"])
                             .size()
                             .reset_index(name="run_len"))
    max_run = (run_lengths.groupby("hospitalization_id")["run_len"]
                          .max()
                          .reset_index(name="max_run_days"))
    last_abx = (abx_cands.groupby("hospitalization_id")["abx_date_dt"]
                          .max()
                          .reset_index(name="last_abx_dt"))

    # Discharge/death date for early-termination criterion
    discharge = mortality_df[["hospitalization_id", "discharge_dttm", "deathtime"]].copy()
    discharge["end_dt"] = pd.to_datetime(discharge.apply(
        lambda r: r["deathtime"] if pd.notna(r["deathtime"]) else r["discharge_dttm"],
        axis=1,
    ), utc=True).dt.tz_localize(None).dt.normalize()

    rhee_check = (max_run
                  .merge(last_abx, on="hospitalization_id")
                  .merge(discharge[["hospitalization_id", "end_dt"]], on="hospitalization_id", how="left"))

    rhee_check["days_before_end"] = (
        (rhee_check["end_dt"] - rhee_check["last_abx_dt"]).dt.days
    )
    # Criterion: ≥4 consecutive days, OR course ends within 1 day of discharge/death
    rhee_check["meets"] = (
        (rhee_check["max_run_days"] >= 4) |
        (rhee_check["days_before_end"].fillna(99) <= 1)
    )

    qualifying = set(rhee_check.loc[rhee_check["meets"], "hospitalization_id"])
    result = candidates[candidates["hospitalization_id"].isin(qualifying)].copy()
    steps.append({
        "step": ("Rhee/CDC ASE: <4 consecutive qualifying abx days"
                 " and course not ended near discharge/death (excluded)"),
        "n_hospitalizations": n_cx_win - len(result),
    })
    return (
        result[["hospitalization_id", "collect_dttm"]].rename(
            columns={"collect_dttm": "blood_culture_dttm"}
        ),
        steps,
    )


# ---------------------------------------------------------------------------
# Phase A-3c: Rhee/CDC ASE cohort — clifpy compute_ase ("rhee_clifpy")
# ---------------------------------------------------------------------------

# Organ-dysfunction dttm columns returned by clifpy and their display labels.
# These columns are non-null when the corresponding OD criterion is met for
# the episode.  Checked at runtime so the function degrades gracefully if a
# future clifpy version renames them.
_CLIFPY_OD_COLS: list[tuple[str, str]] = [
    ("vasopressor_dttm",        "Vasopressor initiation"),
    ("imv_dttm",                "Invasive mechanical ventilation (IMV)"),
    ("aki_dttm",                "Acute kidney injury (AKI)"),
    ("thrombocytopenia_dttm",   "Thrombocytopenia"),
    ("hyperbilirubinemia_dttm", "Hyperbilirubinemia"),
    ("lactate_dttm",            "Lactate ≥2 mmol/L"),
]


def identify_rhee_clifpy_cohort(
    clif_dir: Path,
    ne_df: pd.DataFrame,
    window_hours: int = 24,
) -> tuple:
    """Rhee/CDC ASE cohort via clifpy.utils.ase.compute_ase.

    Qualifying ASE episodes are restricted to those whose blood culture falls
    within ±window_hours of NE start (t=0); the earliest remaining episode is
    kept, so a patient qualifies if ANY ASE episode sits inside the window.

    Lactate >= 2 mmol/L counts as one of several organ-dysfunction criteria
    (vasopressor, IMV, AKI, thrombocytopenia, hyperbilirubinemia, lactate);
    patients without high lactate can qualify via other criteria.  14-day
    repeat-infection timeframe de-duplication applied.

    Returns: (result_df, step_counts)
      result_df — hospitalization_id, blood_culture_dttm
      step_counts — list of {"step": ..., "n_hospitalizations": ...} dicts for
        the filter cascade:
          • Retention row showing full ASE-qualifying cohort
          • NOTE: rows (one per OD criterion) showing how many patients had each
            criterion met (non-exclusive; a patient can trigger multiple criteria)
    """
    hosp_ids = ne_df["hospitalization_id"].tolist()
    ase_df = compute_ase(
        hospitalization_ids=hosp_ids,
        data_directory=str(clif_dir),
        filetype="parquet",
        timezone=TIMEZONE,
        apply_rit=True,
        include_lactate=True,
        verbose=True,
    )

    # Identify which OD dttm columns are actually present in this version of clifpy
    od_cols_present = [(c, lbl) for c, lbl in _CLIFPY_OD_COLS if c in ase_df.columns]
    if od_cols_present:
        print(f"  Rhee-clifpy: found {len(od_cols_present)} OD dttm columns: "
              f"{[c for c, _ in od_cols_present]}")
    else:
        print("  Rhee-clifpy: no OD dttm columns found in compute_ase output — "
              "OD criterion breakdown will be omitted.")

    keep_cols = (["hospitalization_id", "blood_culture_dttm"]
                 + [c for c, _ in od_cols_present])
    sepsis_rows = ase_df[ase_df["sepsis"] == 1][keep_cols].copy()
    n_all_ase = sepsis_rows["hospitalization_id"].nunique()

    sepsis_rows["blood_culture_dttm"] = to_naive_utc(
        pd.to_datetime(sepsis_rows["blood_culture_dttm"], utc=True)
    )

    # NE start (t=0) must fall within ±window_hours of the episode's blood culture.
    ne_t0 = ne_df[["hospitalization_id", "first_norepi_time"]].copy()
    ne_t0["t0"] = to_naive_utc(pd.to_datetime(ne_t0["first_norepi_time"], utc=True))
    sepsis_rows = sepsis_rows.merge(
        ne_t0[["hospitalization_id", "t0"]], on="hospitalization_id", how="left"
    )
    sepsis_rows["ne_to_culture_h"] = (
        (sepsis_rows["t0"] - sepsis_rows["blood_culture_dttm"]).dt.total_seconds().abs() / 3600
    )
    sepsis_rows = sepsis_rows[sepsis_rows["ne_to_culture_h"] <= window_hours]
    n_in_window = sepsis_rows["hospitalization_id"].nunique()

    # One row per patient: earliest qualifying episode within the window
    final = (sepsis_rows
             .sort_values("blood_culture_dttm")
             .groupby("hospitalization_id")
             .first()
             .reset_index())

    # Build step counts for filter cascade
    step_counts: list[dict] = [
        {
            "step": (
                "Rhee/CDC ASE (clifpy): blood culture + QAD"
                " + organ dysfunction (RIT applied)"
            ),
            "n_hospitalizations": n_all_ase,
        },
        {
            "step": (
                f"NE start not within ±{window_hours} h of ASE blood culture (excluded)"
            ),
            "n_hospitalizations": n_all_ase - n_in_window,
        },
        {
            "step": (
                f"Rhee/CDC ASE (clifpy) with NE start within ±{window_hours} h"
            ),
            "n_hospitalizations": n_in_window,
        },
    ]

    # NOTE: rows — OD criterion breakdown on the per-patient post-dedup set.
    # A patient can satisfy multiple criteria; these counts are non-exclusive.
    for col, label in od_cols_present:
        n_od = int(final[col].notna().sum())
        step_counts.append({
            "step": f"NOTE: OD criterion — {label}",
            "n_hospitalizations": n_od,
        })

    return final[["hospitalization_id", "blood_culture_dttm"]].copy(), step_counts


# ---------------------------------------------------------------------------
# Phase A-4: ICU admission/discharge times from ADT
# ---------------------------------------------------------------------------
def get_icu_times(clif_dir: Path) -> pd.DataFrame:
    adt = lower_categories(pd.read_parquet(clif_dir / "clif_adt.parquet"))
    icu_rows = adt[adt["location_category"] == "icu"].sort_values("in_dttm")
    agg = (icu_rows.groupby("hospitalization_id")
           .agg(icu_intime=("in_dttm", "first"), icu_outtime=("out_dttm", "last"))
           .reset_index())
    first_loc_type = (icu_rows.groupby("hospitalization_id")
                      .first()
                      .reset_index()
                      [["hospitalization_id"] +
                       (["location_type"] if "location_type" in icu_rows.columns else [])])
    icu = agg.merge(first_loc_type, on="hospitalization_id", how="left")
    if "location_type" not in icu.columns:
        icu["location_type"] = np.nan
    return icu


def get_any_location_times(clif_dir: Path) -> pd.DataFrame:
    adt = lower_categories(pd.read_parquet(clif_dir / "clif_adt.parquet"))
    first = (adt.sort_values("in_dttm")
             .groupby("hospitalization_id")
             .first()
             .reset_index())
    cols = ["hospitalization_id", "in_dttm", "out_dttm"]
    for c in ["location_category", "location_type"]:
        if c in first.columns:
            cols.append(c)
    first = first[cols].rename(columns={"in_dttm": "first_loc_intime",
                                        "out_dttm": "first_loc_outtime"})
    for c in ["location_category", "location_type"]:
        if c not in first.columns:
            first[c] = np.nan
    return first


# location_name is the individual unit (e.g. two MICU pods charted as 9N and 9S); it is
# kept alongside location_type so unit-level variation can be examined within a type.
_LOC_T0_OPTIONAL_COLS = ["location_name", "location_type", "hospital_id", "hospital_type"]


def get_location_at_t0(clif_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    """ADT location (category, type, hospital) at t=0 (first_norepi_time) per
    patient. hospital_id/hospital_type identify the individual community or
    academic hospital within this CLIF site's data pool (a site may bundle
    multiple hospitals)."""
    adt = lower_categories(pd.read_parquet(clif_dir / "clif_adt.parquet"))
    adt["in_dttm"]  = to_naive_utc(adt["in_dttm"])
    adt["out_dttm"] = to_naive_utc(adt["out_dttm"].fillna(pd.Timestamp("2100-01-01")))

    t0 = (cohort[["stay_id", "first_norepi_time"]]
          .rename(columns={"stay_id": "hospitalization_id"})
          .copy())
    t0["t0"] = to_naive_utc(t0["first_norepi_time"])

    loc_cols = ["hospitalization_id", "in_dttm", "out_dttm", "location_category"]
    loc_cols += [c for c in _LOC_T0_OPTIONAL_COLS if c in adt.columns]

    merged = t0.merge(adt[loc_cols], on="hospitalization_id", how="left")
    active = merged[
        (merged["t0"] >= merged["in_dttm"]) &
        (merged["t0"] <  merged["out_dttm"])
    ]
    active = (active.sort_values("in_dttm")
                    .groupby("hospitalization_id")
                    .last()
                    .reset_index())

    all_cols = ["location_category"] + _LOC_T0_OPTIONAL_COLS
    keep = ["hospitalization_id"] + [c for c in all_cols if c in active.columns]
    result = active[keep].rename(columns={"hospitalization_id": "stay_id"})
    for c in all_cols:
        if c not in result.columns:
            result[c] = np.nan
    return result


def get_location_at_end(clif_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    """ADT location at trajectory_end per patient (death / ICU discharge / 120-h cap).

    Returns stay_id + location_category_end + location_type_end (and
    hospital_id_end / hospital_type_end when present in the ADT).
    """
    adt = lower_categories(pd.read_parquet(clif_dir / "clif_adt.parquet"))
    adt["in_dttm"]  = to_naive_utc(adt["in_dttm"])
    adt["out_dttm"] = to_naive_utc(adt["out_dttm"].fillna(pd.Timestamp("2100-01-01")))

    t_end = (cohort[["stay_id", "trajectory_end"]]
             .rename(columns={"stay_id": "hospitalization_id"})
             .copy())
    t_end["t_end"] = to_naive_utc(pd.to_datetime(t_end["trajectory_end"], utc=True))

    loc_cols = ["hospitalization_id", "in_dttm", "out_dttm", "location_category"]
    loc_cols += [c for c in _LOC_T0_OPTIONAL_COLS if c in adt.columns]

    merged = t_end.merge(adt[loc_cols], on="hospitalization_id", how="left")
    # Take the last ADT record the patient entered on or before trajectory_end.
    # A strict t_end < out_dttm check silently drops patients whose ADT out_dttm
    # equals their death/discharge time exactly (which is the common CLIF pattern).
    active = merged[merged["in_dttm"] <= merged["t_end"]]
    active = (active.sort_values("in_dttm")
                    .groupby("hospitalization_id")
                    .last()
                    .reset_index())

    src_cols = ["location_category"] + [c for c in _LOC_T0_OPTIONAL_COLS if c in active.columns]
    keep = ["hospitalization_id"] + src_cols
    result = active[[c for c in keep if c in active.columns]].rename(
        columns={c: f"{c}_end" for c in src_cols}
    ).rename(columns={"hospitalization_id": "stay_id"})
    for c in ["location_category_end", "location_type_end"]:
        if c not in result.columns:
            result[c] = np.nan
    return result


# ---------------------------------------------------------------------------
# Phase A-5: Mortality, demographics, trajectory helpers
# ---------------------------------------------------------------------------
def get_mortality(clif_dir: Path) -> pd.DataFrame:
    patient = pd.read_parquet(clif_dir / "clif_patient.parquet")[["patient_id", "death_dttm"]]
    hosp = pd.read_parquet(clif_dir / "clif_hospitalization.parquet")[
        ["patient_id", "hospitalization_id", "discharge_category", "discharge_dttm",
         "admission_dttm", "age_at_admission"]
    ]
    m = hosp.merge(patient, on="patient_id", how="left")
    m["hospital_death"] = (
        (m["discharge_category"] == "Expired") | m["death_dttm"].notna()
    ).astype(int)
    m["deathtime"] = m.apply(
        lambda r: r["death_dttm"] if pd.notna(r["death_dttm"])
        else (r["discharge_dttm"] if r["hospital_death"] == 1 else pd.NaT),
        axis=1,
    )
    return m[["hospitalization_id", "hospital_death", "deathtime",
              "discharge_dttm", "admission_dttm", "age_at_admission"]]


# race is reported as charted, so the lowercased value is mapped back to its mCIDE spelling.
_RACE_MCIDE = {r.lower(): r for r in [
    "White", "Black or African American", "Asian", "American Indian or Alaska Native",
    "Native Hawaiian or Other Pacific Islander", "Other", "Unknown",
]}


def get_demographics(clif_dir: Path, stay_ids: set) -> pd.DataFrame:
    patient = lower_categories(pd.read_parquet(clif_dir / "clif_patient.parquet"))[
        ["patient_id", "sex_category", "race_category", "ethnicity_category"]
    ]
    hosp = pd.read_parquet(clif_dir / "clif_hospitalization.parquet")[
        ["patient_id", "hospitalization_id"]
    ]
    demo = hosp[hosp["hospitalization_id"].isin(stay_ids)].merge(patient, on="patient_id", how="left")
    demo = demo.rename(columns={"hospitalization_id": "stay_id"})
    demo["gender"] = demo["sex_category"].map({"male": "M", "female": "F"})
    demo["race"] = demo.apply(
        lambda r: "Hispanic"
        if str(r["ethnicity_category"]).strip().lower() == "hispanic"
        else _RACE_MCIDE.get(r["race_category"], r["race_category"]),
        axis=1,
    )
    return demo[["stay_id", "gender", "race"]]


def get_vaso_pretraj(clif_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    """Vasopressin timing relative to NE start (t=0 = trajectory_start).

    Returns one row per stay_id with:
      first_vaso_time     — first vasopressin administration anywhere in the
                            hospitalization (NaT if never given).  NOT limited to
                            the 24 h pre-trajectory window, so it supports the
                            vasopressin-before-NE timing analysis in
                            04_epi_analysis.py.
      first_vaso_time_pretraj
                          — first vasopressin administration inside the 24 h
                            pre-trajectory window only (NaT otherwise).  This is
                            the vasopressin episode adjacent to NE start, which
                            is what the prior-vaso timing plots want; it differs
                            from first_vaso_time when a patient had an earlier,
                            separate vasopressin course.
      vaso_before_traj    — 1 if vasopressin was given in the 24 h immediately
                            before trajectory_start ("prior-vaso" group used for
                            group assignment downstream).
      vaso_before_ne      — 1 if first_vaso_time is strictly before
                            trajectory_start, at any lead time.  Superset of
                            vaso_before_traj (which caps the lead time at 24 h).
      vaso_to_ne_hours    — trajectory_start − first_vaso_time, in hours.
                            Positive = vasopressin started BEFORE NE;
                            negative = vasopressin started after NE.
    """
    meds = lower_categories(pd.read_parquet(clif_dir / "clif_medication_admin_continuous.parquet"))
    vaso = meds[meds["med_category"] == "vasopressin"][
        ["hospitalization_id", "admin_dttm"]
    ].copy()
    vaso = vaso.rename(columns={"hospitalization_id": "stay_id"})
    vaso["admin_dttm"] = to_naive_utc(vaso["admin_dttm"])

    bounds = cohort[["stay_id", "trajectory_start"]].copy()
    bounds["traj_start"] = pd.to_datetime(bounds["trajectory_start"], utc=True).dt.tz_localize(None)
    vaso = vaso.merge(bounds[["stay_id", "traj_start"]], on="stay_id", how="inner")

    # Prior-vaso group: vasopressin in the 24 h immediately before t=0
    in_window = (
        (vaso["admin_dttm"] >= vaso["traj_start"] - pd.Timedelta(hours=24)) &
        (vaso["admin_dttm"] <  vaso["traj_start"])
    )
    pretraj_ids = set(vaso.loc[in_window, "stay_id"])
    first_vaso_pretraj = (
        vaso.loc[in_window]
        .groupby("stay_id")["admin_dttm"].min()
        .rename("first_vaso_time_pretraj")
        .reset_index()
    )

    # First vasopressin at any point in the hospitalization
    first_vaso_time = (
        vaso.groupby("stay_id")["admin_dttm"].min()
        .rename("first_vaso_time")
        .reset_index()
    )

    result = pd.DataFrame({
        "stay_id": cohort["stay_id"],
        "vaso_before_traj": cohort["stay_id"].isin(pretraj_ids).astype(int),
    })
    result = result.merge(first_vaso_time, on="stay_id", how="left")
    result = result.merge(first_vaso_pretraj, on="stay_id", how="left")
    result = result.merge(bounds[["stay_id", "traj_start"]], on="stay_id", how="left")
    result["vaso_to_ne_hours"] = (
        (result["traj_start"] - result["first_vaso_time"]).dt.total_seconds() / 3600
    )
    result["vaso_before_ne"] = (result["vaso_to_ne_hours"] > 0).astype(int)
    return result.drop(columns=["traj_start"])


def get_weight_at_onset(clif_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    """First recorded weight_kg per patient in the hospitalization."""
    vitals = lower_categories(pd.read_parquet(clif_dir / "clif_vitals.parquet"))
    w = vitals[vitals["vital_category"] == "weight_kg"][
        ["hospitalization_id", "recorded_dttm", "vital_value"]
    ].rename(columns={"hospitalization_id": "stay_id", "vital_value": "weight"})
    w = w[w["weight"].notna() & w["stay_id"].isin(set(cohort["stay_id"]))].copy()
    w["recorded_dttm"] = to_naive_utc(w["recorded_dttm"])
    return (w.sort_values("recorded_dttm")
             .groupby("stay_id")["weight"]
             .first()
             .reset_index())


def get_cci(clif_dir: Path, hosp_ids: set) -> pd.DataFrame:
    """Charlson Comorbidity Index per hospitalization (via clifpy, ICD10CM only).

    Falls back to NaN if clif_hospital_diagnosis.parquet is absent (optional table).
    """
    path = clif_dir / "clif_hospital_diagnosis.parquet"
    if not path.exists():
        return pd.DataFrame({"stay_id": list(hosp_ids), "cci_score": np.nan})
    dx = pd.read_parquet(path)
    dx = dx[dx["hospitalization_id"].isin(hosp_ids)]
    if dx.empty:
        return pd.DataFrame({"stay_id": list(hosp_ids), "cci_score": np.nan})
    cci = calculate_cci(dx)
    return cci[["hospitalization_id", "cci_score"]].rename(
        columns={"hospitalization_id": "stay_id"}
    )


# ---------------------------------------------------------------------------
# Phase A-5b: Central venous catheter
# ---------------------------------------------------------------------------
# CPT 36556 — insertion of non-tunneled CVC, age ≥ 5 (internal jugular / subclavian / femoral)
# ICD-10-PCS 02HV33Z — insertion of infusion device into superior vena cava, percutaneous approach
_CVC_CPT      = {"36556"}
_CVC_ICD10PCS = {"02HV33Z"}


def get_cvc(clif_dir: Path, hosp_ids: set) -> pd.DataFrame:
    """CVC placement from clif_patient_procedures.parquet.

    Returns one row per stay_id with:
      cvc_during_hosp  — 1 if a qualifying CVC code was billed during the
                         hospitalization (any time), 0 otherwise.
      first_cvc_dttm   — UTC datetime of first qualifying procedure (NaT if none).

    Falls back gracefully if the procedures file is absent.
    Note: only captures CPT 36556 (non-tunneled CVC) and ICD-10-PCS 02HV33Z
    (SVC infusion device insertion).  Tunneled lines, implanted ports, and PICC
    lines are NOT included.
    """
    result = pd.DataFrame({"stay_id": list(hosp_ids),
                           "cvc_during_hosp": 0,
                           "first_cvc_dttm": pd.NaT})

    path = clif_dir / "clif_patient_procedures.parquet"
    if not path.exists():
        print("  clif_patient_procedures.parquet not found — cvc_during_hosp=0")
        return result

    procs = pd.read_parquet(
        path,
        columns=["hospitalization_id", "procedure_code",
                 "procedure_code_format", "procedure_billed_dttm"],
    )
    procs = procs[procs["hospitalization_id"].isin(hosp_ids)].copy()
    if procs.empty:
        return result

    fmt = procs["procedure_code_format"].str.upper().str.strip()
    cvc_mask = (
        (fmt == "CPT"      ) & procs["procedure_code"].isin(_CVC_CPT)      |
        (fmt == "ICD10PCS" ) & procs["procedure_code"].isin(_CVC_ICD10PCS)
    )
    cvc = procs[cvc_mask].copy()
    if cvc.empty:
        return result

    cvc["procedure_billed_dttm"] = pd.to_datetime(
        cvc["procedure_billed_dttm"], utc=True, errors="coerce"
    )
    first_cvc = (
        cvc.groupby("hospitalization_id")["procedure_billed_dttm"]
        .min()
        .reset_index()
        .rename(columns={"hospitalization_id": "stay_id",
                         "procedure_billed_dttm": "first_cvc_dttm"})
    )
    first_cvc["cvc_during_hosp"] = 1

    result = (
        result.drop(columns=["cvc_during_hosp", "first_cvc_dttm"])
              .merge(first_cvc, on="stay_id", how="left")
    )
    result["cvc_during_hosp"] = result["cvc_during_hosp"].fillna(0).astype(int)
    return result[["stay_id", "cvc_during_hosp", "first_cvc_dttm"]]


# ---------------------------------------------------------------------------
# Phase A-5c: ICD-based comorbidities (present-on-admission)
# ---------------------------------------------------------------------------
# Each entry is a tuple of ICD-10-CM prefix strings; any diagnosis code whose
# stripped/uppercased value starts with one of those prefixes counts.
# poa_present == 1 restricts to conditions present before admission, not
# acquired in the ICU.
_COMORBIDITY_DEFS: dict[str, tuple[str, ...]] = {
    # Cirrhosis (specific hepatic codes only — not the broader fibrosis range)
    "comorbid_cirrhosis": (
        "K70.30", "K70.31",  # alcoholic cirrhosis ±ascites
        "K71.7",              # toxic liver disease with fibrosis/cirrhosis
        "K74.3",              # primary biliary cirrhosis (pre-2020 ICD-10)
        "K83.01",             # primary biliary cholangitis (ICD-10 2020+)
        "K74.4",              # secondary biliary cirrhosis
        "K74.5",              # biliary cirrhosis, unspecified
        "K74.60",             # unspecified cirrhosis of liver
        "K74.69",             # other cirrhosis of liver
    ),
    # Chronic liver disease — broader; includes but does not require cirrhosis
    # Excludes K72 (hepatic failure, often acute) and K75 (mostly acute hepatitis)
    "comorbid_liver_disease": (
        "K70",    # alcoholic liver disease (any)
        "K71",    # toxic liver disease (any)
        "K73",    # chronic hepatitis, NEC
        "K74",    # fibrosis and cirrhosis (any)
        "K76.0",  # fatty (change of) liver / NAFLD
        "K76.1",  # chronic passive congestion of liver
        "K76.8",  # other specified liver disease
        "K76.9",  # liver disease, unspecified
        "B18",    # chronic viral hepatitis (B18.0=HBV, B18.1=HBV without delta,
                  #   B18.2=HCV — most important for cirrhosis risk)
    ),
    # Coronary artery disease / chronic ischemic heart disease
    # Excludes I21/I22 (acute MI — captured separately if needed)
    "comorbid_cad": ("I25",),
    # Aortic stenosis (rheumatic, non-rheumatic, congenital)
    "comorbid_aortic_stenosis": (
        "I35.0",  # nonrheumatic aortic valve stenosis
        "I35.2",  # nonrheumatic aortic stenosis with insufficiency
        "I06.0",  # rheumatic aortic stenosis
        "Q23.0",  # congenital aortic valve stenosis
    ),
    # Carotid artery occlusion / stenosis
    "comorbid_carotid_stenosis": ("I65.2",),
}


def get_comorbidities(clif_dir: Path, hosp_ids: set) -> pd.DataFrame:
    """One-hot comorbidity flags from clif_hospital_diagnosis.parquet.

    Filters to ICD-10-CM codes with poa_present == 1 (present on admission)
    to capture pre-existing conditions.  Falls back to all ICD-10-CM codes
    with a warning if poa_present is entirely null.

    Returns one row per stay_id with binary (0/1) columns for each key in
    _COMORBIDITY_DEFS.
    """
    cols = list(_COMORBIDITY_DEFS.keys())
    result = pd.DataFrame({"stay_id": list(hosp_ids)})
    for col in cols:
        result[col] = 0

    path = clif_dir / "clif_hospital_diagnosis.parquet"
    if not path.exists():
        print("  clif_hospital_diagnosis.parquet not found — comorbidity flags set to 0")
        return result

    dx = pd.read_parquet(
        path,
        columns=["hospitalization_id", "diagnosis_code",
                 "diagnosis_code_format", "poa_present"],
    )
    dx = dx[dx["hospitalization_id"].isin(hosp_ids)].copy()
    if dx.empty:
        return result

    # Restrict to ICD-10-CM only
    dx = dx[dx["diagnosis_code_format"].str.upper().str.strip() == "ICD10CM"].copy()

    # Use poa_present == 1 when available; fall back with warning
    if dx["poa_present"].notna().any():
        dx_use = dx[dx["poa_present"] == 1].copy()
        if dx_use.empty:
            print("  WARNING: poa_present present but no poa_present=1 rows; "
                  "using all ICD-10-CM diagnoses for comorbidities.")
            dx_use = dx
    else:
        print("  NOTE: poa_present all-null; using all ICD-10-CM diagnoses "
              "for comorbidities (pre-existing vs. acquired cannot be distinguished).")
        dx_use = dx

    codes = dx_use["diagnosis_code"].str.strip().str.upper()
    for col, prefixes in _COMORBIDITY_DEFS.items():
        mask = codes.str.startswith(tuple(p.upper() for p in prefixes))
        flagged_ids = dx_use.loc[mask, "hospitalization_id"].unique()
        result.loc[result["stay_id"].isin(flagged_ids), col] = 1

    # Mutually exclusive liver disease staging: cirrhosis vs. non-cirrhotic chronic liver disease.
    # comorbid_cirrhosis ⊆ comorbid_liver_disease, so putting both in a model causes collinearity.
    # comorbid_liver_nocirrh is used in the GLMM/DLMM instead.
    result["comorbid_liver_nocirrh"] = (
        (result["comorbid_liver_disease"] == 1) & (result["comorbid_cirrhosis"] == 0)
    ).astype(int)

    all_cols = cols + ["comorbid_liver_nocirrh"]
    n_any = int((result[all_cols] == 1).any(axis=1).sum())
    print(f"  Comorbidities flagged in {n_any:,} / {len(result):,} hospitalizations")
    for col in all_cols:
        print(f"    {col}: {int(result[col].sum()):,}")
    return result


# ---------------------------------------------------------------------------
# Phase A-6: clifpy SOFA helpers
# ---------------------------------------------------------------------------
def _load_sofa_tables(co: ClifOrchestrator, hosp_ids: list) -> None:
    co.load_table("labs", filters={
        "hospitalization_id": hosp_ids,
        "lab_category": ["creatinine", "platelet_count", "po2_arterial",
                         "bilirubin_total", "lactate"],
    })
    co.load_table("vitals", filters={
        "hospitalization_id": hosp_ids,
        "vital_category": ["map", "spo2", "weight_kg"],
    })
    co.load_table("patient_assessments", filters={
        "hospitalization_id": hosp_ids,
        "assessment_category": ["gcs_total"],
    })
    co.load_table("medication_admin_continuous", filters={"hospitalization_id": hosp_ids})
    co.load_table("respiratory_support", filters={"hospitalization_id": hosp_ids})

    med_df = co.medication_admin_continuous.df.copy()
    med_df = med_df[med_df["med_dose"].notna() & med_df["med_dose_unit"].notna()]
    co.medication_admin_continuous.df = med_df
    co.medication_admin_continuous.df_converted = med_df.copy()
    co.medication_admin_continuous.df_converted["_convert_status"] = "success"


def _add_missing_med_cols(co: ClifOrchestrator) -> None:
    for col in ["norepinephrine_mcg_kg_min", "epinephrine_mcg_kg_min",
                "dopamine_mcg_kg_min", "dobutamine_mcg_kg_min"]:
        if col not in co.wide_df.columns:
            co.wide_df[col] = 0.0


def compute_sofa_at_ne_start(ne_df: pd.DataFrame, co: ClifOrchestrator) -> pd.DataFrame:
    """SOFA score in the 24 h window starting at first_norepi_time.

    Returns: hospitalization_id, sepsis_onset_sofa
    """
    sofa_window = ne_df[["hospitalization_id", "first_norepi_time"]].copy()
    sofa_window["start_time"] = tz_coerce(
        pd.to_datetime(sofa_window["first_norepi_time"]), TIMEZONE
    )
    sofa_window["end_time"] = sofa_window["start_time"] + pd.Timedelta(hours=24)

    hosp_ids = sofa_window["hospitalization_id"].tolist()
    _load_sofa_tables(co, hosp_ids)
    co.create_wide_dataset(
        category_filters=REQUIRED_SOFA_CATEGORIES_BY_TABLE,
        cohort_df=sofa_window,
        return_dataframe=True,
    )
    _add_missing_med_cols(co)
    sofa = co.compute_sofa_scores(
        wide_df=co.wide_df,
        id_name="hospitalization_id",
        fill_na_scores_with_zero=True,
        remove_outliers=True,
        create_new_wide_df=False,
    )
    return sofa[["hospitalization_id", "sofa_total"]].rename(
        columns={"sofa_total": "sepsis_onset_sofa"}
    )


# ---------------------------------------------------------------------------
# Phase A-7: Cohort DataFrame assembly helper
# ---------------------------------------------------------------------------
def _assemble_cohort_df(
    label_df: pd.DataFrame,
    ne_df: pd.DataFrame,
    icu_df: pd.DataFrame,
    mortality_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge label_df (sepsis3 or rhee IDs) with NE times, ICU, and mortality;
    compute trajectory bounds and death_hour.

    label_df must have hospitalization_id as key; other columns are preserved.
    Returns a DataFrame with stay_id replacing hospitalization_id.
    """
    cohort = label_df.merge(ne_df, on="hospitalization_id", how="inner")
    cohort = cohort.merge(icu_df, on="hospitalization_id", how="left")
    cohort["icu_intime"] = tz_coerce(cohort["icu_intime"], TIMEZONE)
    cohort = cohort.merge(
        mortality_df.rename(columns={"age_at_admission": "age"}),
        on="hospitalization_id", how="left",
    )

    for col in ["icu_intime", "icu_outtime", "first_norepi_time", "deathtime",
                "admission_dttm", "discharge_dttm", "infection_dttm"]:
        if col in cohort.columns:
            cohort[col] = tz_coerce(cohort[col], TIMEZONE)

    # ICU/hospital length of stay (days) — full stay, independent of the
    # vasopressin trajectory window/cap below.
    cohort["icu_los_days"] = (
        (cohort["icu_outtime"] - cohort["icu_intime"]).dt.total_seconds() / 86400
    )
    cohort["hospital_los_days"] = (
        (cohort["discharge_dttm"] - cohort["admission_dttm"]).dt.total_seconds() / 86400
    )
    # Hours from hospital admission to NE start (t=0). Time from admission to vasopressin
    # initiation = hosp_to_ne_hours + (hours from NE start to vasopressin, from features).
    cohort["hosp_to_ne_hours"] = (
        (cohort["first_norepi_time"] - cohort["admission_dttm"]).dt.total_seconds() / 3600
    )

    cohort["trajectory_start"] = cohort["first_norepi_time"]
    traj_cap = cohort["trajectory_start"] + pd.Timedelta(hours=TRAJECTORY_HOURS)

    def _to_tz(s):
        s = pd.to_datetime(s, utc=False)
        if s.dt.tz is None:
            s = s.dt.tz_localize(TIMEZONE, ambiguous="NaT", nonexistent="NaT")
        else:
            s = s.dt.tz_convert(TIMEZONE)
        return s

    # Column order = tie-break priority (death > discharge > hour_cap) for the
    # rare case two candidates land on the exact same timestamp.
    _end_candidates = pd.DataFrame({
        "death":     _to_tz(cohort["deathtime"]),
        "discharge": _to_tz(cohort["icu_outtime"]),
        "hour_cap":  _to_tz(traj_cap),
    })
    cohort["trajectory_end"] = _end_candidates.min(axis=1)
    cohort["traj_end_reason"] = _end_candidates.idxmin(axis=1)

    cohort["traj_hours"] = (
        (cohort["trajectory_end"] - cohort["trajectory_start"])
        .dt.total_seconds() / 3600
    ).clip(lower=0).astype(int)

    _dt = to_naive_utc(pd.to_datetime(cohort["deathtime"], utc=True))
    _ts = to_naive_utc(pd.to_datetime(cohort["trajectory_start"], utc=True))
    cohort["death_hour"] = (
        ((_dt - _ts).dt.total_seconds() / 3600)
        .where(cohort["hospital_death"] == 1)
        .apply(lambda x: float(int(x)) if pd.notna(x) else float("nan"))
    )

    cohort["anchor_year_group"] = cohort["first_norepi_time"].dt.year.astype(str)
    cohort = cohort.rename(columns={"hospitalization_id": "stay_id"})
    return cohort


# ---------------------------------------------------------------------------
# Phase A: Full cohort assembly
# ---------------------------------------------------------------------------
def build_cohort(clif_dir: Path, co: ClifOrchestrator) -> tuple:
    """Identify Sepsis-3, Rhee (hand-coded), and Rhee-clifpy cohorts with t=0 at NE start.

    Returns:
        (cohort_s3, cohort_rhee, cohort_rhee_clifpy,
         filter_s3, filter_rhee, filter_rhee_clifpy)
    """
    filter_s3          = []
    filter_rhee        = []
    filter_rhee_clifpy = []

    plog.checkpoint("Step 0: total hospitalizations in CLIF site")
    hosp_all = pd.read_parquet(clif_dir / "clif_hospitalization.parquet")[["hospitalization_id"]]
    n_total = len(hosp_all)
    for fl in [filter_s3, filter_rhee, filter_rhee_clifpy]:
        fl.append({"step": "Total hospitalizations in CLIF site", "n_hospitalizations": n_total})
    print(f"  {n_total:,} total hospitalizations")

    plog.checkpoint(f"Step 1: all NE starts (>={MIN_NE_RECORDS} records, t=0 anchor)")
    ne_df = get_all_ne_starts(clif_dir)
    for fl in [filter_s3, filter_rhee, filter_rhee_clifpy]:
        fl.append({"step": f"NE started (>={MIN_NE_RECORDS} records)", "n_hospitalizations": len(ne_df)})
    print(f"  {len(ne_df):,} patients with NE")

    plog.checkpoint("Step 2: mortality / discharge info")
    mortality = get_mortality(clif_dir)

    plog.checkpoint(f"Step 3a: Sepsis-3 (CMS), NE start within +/-{NE_WINDOW_HOURS} h of presumed infection")
    print("         [abx + blood culture within 24 h of each other + lactate > 2 mmol/L]")
    sepsis3_df, s3_steps = identify_sepsis3_cohort(clif_dir, ne_df, window_hours=NE_WINDOW_HOURS)
    filter_s3.extend(s3_steps)
    n_s3_final = s3_steps[-1]["n_hospitalizations"]   # last step = Sepsis-3 retained count
    print(f"  Sub-steps (Sepsis-3):")
    for _s in s3_steps:
        print(f"    {_s['step']}: {_s['n_hospitalizations']:,}")
    print(f"  {n_s3_final:,} meet Sepsis-3 (CMS) criteria")

    plog.checkpoint(f"Step 3b: Rhee/CDC ASE (hand-coded), blood culture within +/-{NE_WINDOW_HOURS} h of NE start")
    print("         [blood culture + ≥4 consecutive antibiotic days + lactate >= 2 mmol/L]")
    rhee_df, rhee_steps = identify_rhee_cohort(
        clif_dir, ne_df, mortality, window_hours=NE_WINDOW_HOURS
    )
    filter_rhee.extend(rhee_steps)
    filter_rhee.append({
        "step": ("Rhee/CDC ASE: blood culture within ±"
                 f"{NE_WINDOW_HOURS} h of NE start + ≥4 consecutive abx days"),
        "n_hospitalizations": len(rhee_df),
    })
    print("  Sub-steps (Rhee):")
    for _s in rhee_steps:
        print(f"    {_s['step']}: {_s['n_hospitalizations']:,}")
    print(f"  {len(rhee_df):,} meet Rhee/CDC ASE blood-culture + abx criteria")

    plog.checkpoint(f"Step 3c: Rhee/CDC ASE (clifpy compute_ase), +/-{NE_WINDOW_HOURS} h NE window")
    print("         [blood culture + QAD + organ dysfunction incl. lactate >= 2; RIT applied]")
    print("         [ASE episodes restricted to those with NE start within the window]")
    rhee_clifpy_df, clifpy_steps = identify_rhee_clifpy_cohort(
        clif_dir, ne_df, window_hours=NE_WINDOW_HOURS
    )
    filter_rhee_clifpy.extend(clifpy_steps)
    print(f"  Sub-steps (Rhee-clifpy):")
    for _s in clifpy_steps:
        print(f"    {_s['step']}: {_s['n_hospitalizations']:,}")
    print(f"  {len(rhee_clifpy_df):,} meet Rhee/CDC ASE criteria "
          f"(clifpy, ±{NE_WINDOW_HOURS} h window)")

    union_ids = (set(sepsis3_df["hospitalization_id"]) |
                 set(rhee_df["hospitalization_id"]) |
                 set(rhee_clifpy_df["hospitalization_id"]))
    ne_union = ne_df[ne_df["hospitalization_id"].isin(union_ids)].copy()
    print(f"\n  Union: {len(ne_union):,} unique patients in any cohort")

    plog.checkpoint("Step 4: ICU times")
    icu = get_icu_times(clif_dir)

    plog.checkpoint("Step 5: assembling cohort DataFrames with trajectory bounds")
    sepsis3_df = sepsis3_df.copy()
    sepsis3_df["infection_dttm"] = sepsis3_df["presumed_infection_dttm"]
    rhee_df = rhee_df.copy()
    rhee_df["infection_dttm"] = rhee_df["blood_culture_dttm"]
    rhee_clifpy_df = rhee_clifpy_df.copy()
    rhee_clifpy_df["infection_dttm"] = rhee_clifpy_df["blood_culture_dttm"]
    cohort_s3          = _assemble_cohort_df(sepsis3_df,    ne_union, icu, mortality)
    cohort_rhee        = _assemble_cohort_df(rhee_df,       ne_union, icu, mortality)
    cohort_rhee_clifpy = _assemble_cohort_df(rhee_clifpy_df, ne_union, icu, mortality)

    plog.checkpoint("Step 6: SOFA at NE start (union cohort via clifpy)")
    sofa_df = compute_sofa_at_ne_start(ne_union, co)
    sofa_map = sofa_df.set_index("hospitalization_id")["sepsis_onset_sofa"]
    cohort_s3["sepsis_onset_sofa"]          = cohort_s3["stay_id"].map(sofa_map)
    cohort_rhee["sepsis_onset_sofa"]        = cohort_rhee["stay_id"].map(sofa_map)
    cohort_rhee_clifpy["sepsis_onset_sofa"] = cohort_rhee_clifpy["stay_id"].map(sofa_map)

    plog.checkpoint("Step 7: initial lactate within +/-24 h of NE start")
    # Sepsis-3: initial_lactate already embedded in identify_sepsis3_cohort output
    lac_s3_map = sepsis3_df.set_index("hospitalization_id")["initial_lactate"]
    cohort_s3["initial_lactate"] = cohort_s3["stay_id"].map(lac_s3_map)
    _lac_t_s3 = sepsis3_df.set_index("hospitalization_id")["initial_lactate_dttm"]
    cohort_s3["initial_lactate_dttm"] = cohort_s3["stay_id"].map(_lac_t_s3)

    # Shared lactate computation for Rhee and Rhee-clifpy
    labs = lower_categories(pd.read_parquet(clif_dir / "clif_labs.parquet"))
    lac_df = labs[labs["lab_category"] == "lactate"][
        ["hospitalization_id", "lab_result_dttm", "lab_value_numeric"]
    ].copy()
    lac_df["lab_result_dttm"] = to_naive_utc(lac_df["lab_result_dttm"])

    def _compute_first_lactate(cohort_df: pd.DataFrame) -> pd.DataFrame:
        ids = set(cohort_df["stay_id"])
        ne_w = ne_union[ne_union["hospitalization_id"].isin(ids)].copy()
        ne_w["t0"]        = to_naive_utc(pd.to_datetime(ne_w["first_norepi_time"], utc=True))
        ne_w["win_start"] = ne_w["t0"] - pd.Timedelta(hours=24)
        ne_w["win_end"]   = ne_w["t0"] + pd.Timedelta(hours=24)
        lac_win = lac_df.merge(ne_w[["hospitalization_id", "win_start", "win_end"]], on="hospitalization_id")
        lac_win = lac_win[
            (lac_win["lab_result_dttm"] >= lac_win["win_start"]) &
            (lac_win["lab_result_dttm"] <= lac_win["win_end"]) &
            lac_win["lab_value_numeric"].notna()
        ]
        return (lac_win.sort_values("lab_result_dttm")
                .groupby("hospitalization_id")[["lab_value_numeric", "lab_result_dttm"]]
                .first()
                .reset_index()
                .rename(columns={"lab_value_numeric": "initial_lactate",
                                 "lab_result_dttm": "initial_lactate_dttm",
                                 "hospitalization_id": "stay_id"}))

    # Rhee (hand-coded): apply lactate >= LACTATE_THRESHOLD filter
    rhee_lac = _compute_first_lactate(cohort_rhee)
    cohort_rhee = cohort_rhee.merge(rhee_lac, on="stay_id", how="left")
    n_before = len(cohort_rhee)
    cohort_rhee = cohort_rhee[cohort_rhee["initial_lactate"] >= LACTATE_THRESHOLD].copy()
    n_excl_lac = n_before - len(cohort_rhee)
    filter_rhee.append({
        "step": f"Lactate < {LACTATE_THRESHOLD} or missing (within ±24 h of NE start) (excluded)",
        "n_hospitalizations": n_excl_lac,
    })
    print(f"  Rhee: {len(cohort_rhee):,} after lactate >= {LACTATE_THRESHOLD} filter "
          f"({n_excl_lac:,} excluded)")

    # Rhee-clifpy: lactate for reporting only, no filter (compute_ase handles internally)
    clifpy_lac = _compute_first_lactate(cohort_rhee_clifpy)
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(clifpy_lac, on="stay_id", how="left")
    print(f"  Rhee-clifpy: {len(cohort_rhee_clifpy):,} (lactate criterion applied by compute_ase)")

    # Hours from the first qualifying lactate to NE start, as a non-circular marker of how long
    # shock physiology preceded the pressor. The cohort's own shock onset is DEFINED as NE start
    # (see identify_sepsis3_cohort), so "time from shock onset to NE" is identically zero and
    # cannot be reported; elevated lactate is the other Sepsis-3 septic-shock criterion and its
    # timestamp is independent of the pressor. Positive = lactate drawn before NE started.
    #
    # Bounded by construction: the qualifying lactate must fall within +/-24 h of NE start (of the
    # infection anchor for Sepsis-3, itself within +/-24 h of NE), so this is a FLOOR on how long
    # shock preceded NE, not the true duration. A patient whose lactate rose three days earlier is
    # recorded at the window edge.
    for _c in (cohort_s3, cohort_rhee, cohort_rhee_clifpy):
        if "initial_lactate_dttm" in _c.columns:
            _lac = to_naive_utc(pd.to_datetime(_c["initial_lactate_dttm"], utc=True, errors="coerce"))
            _ne0 = to_naive_utc(pd.to_datetime(_c["first_norepi_time"], utc=True, errors="coerce"))
            _c["lactate_to_ne_hours"] = (_ne0 - _lac).dt.total_seconds() / 3600
        else:
            _c["initial_lactate_dttm"] = pd.NaT
            _c["lactate_to_ne_hours"] = np.nan

    plog.checkpoint("Step 8: demographics, weight, vasopressin pre-trajectory, location, CCI, "
          "CVC, comorbidities...")
    all_stay_ids = (set(cohort_s3["stay_id"]) |
                    set(cohort_rhee["stay_id"]) |
                    set(cohort_rhee_clifpy["stay_id"]))
    union_for_shared = (pd.concat([
        cohort_s3[["stay_id", "trajectory_start", "trajectory_end"]],
        cohort_rhee[["stay_id", "trajectory_start", "trajectory_end"]],
        cohort_rhee_clifpy[["stay_id", "trajectory_start", "trajectory_end"]],
    ]).drop_duplicates(subset=["stay_id"]))

    demo        = get_demographics(clif_dir, all_stay_ids)
    weight_df   = get_weight_at_onset(clif_dir, union_for_shared)
    vaso_pre    = get_vaso_pretraj(clif_dir, union_for_shared)
    cci_df      = get_cci(clif_dir, all_stay_ids)
    cvc_df      = get_cvc(clif_dir, all_stay_ids)
    comorbid_df = get_comorbidities(clif_dir, all_stay_ids)

    cohort_s3          = cohort_s3.merge(demo,        on="stay_id", how="left")
    cohort_s3          = cohort_s3.merge(weight_df,   on="stay_id", how="left")
    cohort_s3          = cohort_s3.merge(vaso_pre,    on="stay_id", how="left")
    cohort_s3          = cohort_s3.merge(cci_df,      on="stay_id", how="left")
    cohort_s3          = cohort_s3.merge(cvc_df,      on="stay_id", how="left")
    cohort_s3          = cohort_s3.merge(comorbid_df, on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(demo,        on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(weight_df,   on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(vaso_pre,    on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(cci_df,      on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(cvc_df,      on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(comorbid_df, on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(demo,        on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(weight_df,   on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(vaso_pre,    on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(cci_df,      on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(cvc_df,      on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(comorbid_df, on="stay_id", how="left")

    # All binary flags: fill NaN (patients not in procedures/diagnosis tables) → 0
    _comorbid_cols = list(_COMORBIDITY_DEFS.keys()) + ["comorbid_liver_nocirrh"]
    for _c in [cohort_s3, cohort_rhee, cohort_rhee_clifpy]:
        _c["vaso_before_traj"]  = _c["vaso_before_traj"].fillna(0).astype(int)
        _c["vaso_before_ne"]    = _c["vaso_before_ne"].fillna(0).astype(int)
        _c["cvc_during_hosp"]   = _c["cvc_during_hosp"].fillna(0).astype(int)
        for _col in _comorbid_cols:
            _c[_col] = _c[_col].fillna(0).astype(int)

        # cvc_before_ne_start: CVC placed strictly before first NE dose
        # Useful for stratifying DLMM outcomes (does earlier CVC → faster/lower-dose initiation?)
        _fcvc = pd.to_datetime(_c["first_cvc_dttm"], utc=True, errors="coerce")
        _fne  = pd.to_datetime(_c["first_norepi_time"], utc=True, errors="coerce")
        _c["cvc_before_ne_start"] = (
            _fcvc.notna() & _fne.notna() & (_fcvc < _fne)
        ).astype(int)

    plog.checkpoint("Step 9: vasopressin before trajectory start (logging only, exclusion disabled)")
    for fl, cohort in [(filter_s3, cohort_s3),
                       (filter_rhee, cohort_rhee),
                       (filter_rhee_clifpy, cohort_rhee_clifpy)]:
        n_vaso = int((cohort["vaso_before_traj"] == 1).sum())
        fl.append({"step": "NOTE: Vasopressin in 24 h before trajectory start (retained — prior-vaso group)",
                   "n_hospitalizations": n_vaso})
        n_vaso_any = int((cohort["vaso_before_ne"] == 1).sum())
        fl.append({"step": "NOTE: Vasopressin before NE start at any lead time (retained)",
                   "n_hospitalizations": n_vaso_any})

    # cohort_s3 = cohort_s3[cohort_s3["vaso_before_traj"] == 0].copy()
    # cohort_rhee = cohort_rhee[cohort_rhee["vaso_before_traj"] == 0].copy()
    # cohort_rhee_clifpy = cohort_rhee_clifpy[cohort_rhee_clifpy["vaso_before_traj"] == 0].copy()

    plog.checkpoint("Step 10: location at t=0 (ADT row active at NE start)")
    union_for_loc = (pd.concat([
        cohort_s3[["stay_id", "first_norepi_time"]],
        cohort_rhee[["stay_id", "first_norepi_time"]],
        cohort_rhee_clifpy[["stay_id", "first_norepi_time"]],
    ]).drop_duplicates(subset=["stay_id"]))
    loc_t0 = get_location_at_t0(clif_dir, union_for_loc)

    for _c in [cohort_s3, cohort_rhee, cohort_rhee_clifpy]:
        _c.drop(columns=_LOC_T0_OPTIONAL_COLS, inplace=True, errors="ignore")
    cohort_s3          = cohort_s3.merge(loc_t0,          on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(loc_t0,        on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(loc_t0, on="stay_id", how="left")

    plog.checkpoint("Step 11: excluding patients in OR / procedural areas at NE start")
    _OR_CATS = frozenset({"or", "procedure_room", "procedural", "pacu", "operating_room"})
    for _lbl, _fl, _c in [("Sepsis-3",    filter_s3,          cohort_s3),
                           ("Rhee",        filter_rhee,        cohort_rhee),
                           ("Rhee-clifpy", filter_rhee_clifpy, cohort_rhee_clifpy)]:
        _loc = _c["location_category"].fillna("").str.lower().str.strip()
        _n   = int(_loc.isin(_OR_CATS).sum())
        _fl.append({"step": "Location at t=0 = OR/procedural/PACU (excluded)",
                    "n_hospitalizations": _n})
        print(f"  {_lbl}: excluding {_n} patients in OR/procedural/PACU at t=0")
    cohort_s3          = cohort_s3[
        ~cohort_s3["location_category"].fillna("").str.lower().str.strip().isin(_OR_CATS)
    ].copy()
    cohort_rhee        = cohort_rhee[
        ~cohort_rhee["location_category"].fillna("").str.lower().str.strip().isin(_OR_CATS)
    ].copy()
    cohort_rhee_clifpy = cohort_rhee_clifpy[
        ~cohort_rhee_clifpy["location_category"].fillna("").str.lower().str.strip().isin(_OR_CATS)
    ].copy()

    filter_s3.append({"step": "Final Sepsis-3 cohort",    "n_hospitalizations": len(cohort_s3)})
    filter_rhee.append({"step": "Final Rhee cohort",       "n_hospitalizations": len(cohort_rhee)})
    filter_rhee_clifpy.append({"step": "Final Rhee-clifpy cohort",
                                "n_hospitalizations": len(cohort_rhee_clifpy)})
    print(f"  Sepsis-3 final: {len(cohort_s3):,} | "
          f"Rhee final: {len(cohort_rhee):,} | "
          f"Rhee-clifpy final: {len(cohort_rhee_clifpy):,}")

    plog.checkpoint("Step 11b: location at trajectory end (death / ICU discharge / 120-h cap)")
    union_for_loc_end = (pd.concat([
        cohort_s3[["stay_id", "trajectory_end"]],
        cohort_rhee[["stay_id", "trajectory_end"]],
        cohort_rhee_clifpy[["stay_id", "trajectory_end"]],
    ]).drop_duplicates(subset=["stay_id"]))
    loc_end = get_location_at_end(clif_dir, union_for_loc_end)
    cohort_s3          = cohort_s3.merge(loc_end,          on="stay_id", how="left")
    cohort_rhee        = cohort_rhee.merge(loc_end,        on="stay_id", how="left")
    cohort_rhee_clifpy = cohort_rhee_clifpy.merge(loc_end, on="stay_id", how="left")
    for lbl, c in [("Sepsis-3", cohort_s3),
                   ("Rhee", cohort_rhee),
                   ("Rhee-clifpy", cohort_rhee_clifpy)]:
        n_end = int(c["location_category_end"].notna().sum())
        print(f"  {lbl}: end location resolved for {n_end:,} / {len(c):,} patients")

    return cohort_s3, cohort_rhee, cohort_rhee_clifpy, filter_s3, filter_rhee, filter_rhee_clifpy


# ---------------------------------------------------------------------------
# Phase B: Hourly feature extraction
# (Functions below are unchanged from original — NE-first t=0 anchor means
#  trajectory_start = first_norepi_time for all cohort patients.)
# ---------------------------------------------------------------------------
def build_hourly_grid(cohort: pd.DataFrame) -> pd.DataFrame:
    """Build per-patient hourly rows. All timestamps are tz-naive UTC."""
    rows = []
    for _, row in cohort.iterrows():
        ts_raw = row["trajectory_start"]
        traj_start = pd.to_datetime(ts_raw, utc=True).tz_localize(None)
        for h in range(int(row["traj_hours"]) + 1):
            rows.append({
                "stay_id":    row["stay_id"],
                "time_hour":  h,
                "start_time": traj_start + pd.Timedelta(hours=h),
                "end_time":   traj_start + pd.Timedelta(hours=h + 1),
            })
    return pd.DataFrame(rows)


def add_ne_dose(grid: pd.DataFrame, meds: pd.DataFrame) -> pd.DataFrame:
    ne = meds[
        (meds["med_category"] == "norepinephrine") &
        (meds["_convert_status"] == "success") &
        meds["med_dose_converted"].notna()
    ][["stay_id", "admin_dttm", "med_dose_converted"]].copy()
    ne = ne.rename(columns={"med_dose_converted": "med_dose"})
    ne = ne.sort_values(["stay_id", "admin_dttm"])
    ne["end_dttm"] = (ne.groupby("stay_id")["admin_dttm"]
                        .shift(-1)
                        .fillna(pd.Timestamp("2100-01-01")))
    ne.loc[ne["med_dose"] == 0.0, "end_dttm"] = ne.loc[ne["med_dose"] == 0.0, "admin_dttm"]

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    ne_g = ne.merge(g, on="stay_id")
    ne_hr = ne_g[(ne_g["admin_dttm"] < ne_g["end_time"]) &
                 (ne_g["end_dttm"]   > ne_g["start_time"])]
    ne_agg = (ne_hr.groupby(["stay_id", "time_hour"])["med_dose"]
                   .mean().reset_index()
                   .rename(columns={"med_dose": "norepinephrine"}))
    grid = grid.merge(ne_agg, on=["stay_id", "time_hour"], how="left")
    grid["norepinephrine"] = grid["norepinephrine"].fillna(0.0)
    return grid


def add_vaso_dose(grid: pd.DataFrame, meds: pd.DataFrame) -> pd.DataFrame:
    vaso = meds[
        (meds["med_category"] == "vasopressin") &
        (meds["_convert_status"] == "success") &
        meds["med_dose_converted"].notna()
    ][["stay_id", "admin_dttm", "med_dose_converted"]].copy()
    vaso = vaso.rename(columns={"med_dose_converted": "med_dose"})
    vaso = vaso.sort_values(["stay_id", "admin_dttm"])
    vaso["end_dttm"] = (vaso.groupby("stay_id")["admin_dttm"]
                            .shift(-1)
                            .fillna(pd.Timestamp("2100-01-01")))
    vaso.loc[vaso["med_dose"] == 0.0, "end_dttm"] = vaso.loc[vaso["med_dose"] == 0.0, "admin_dttm"]

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    vaso_g = vaso.merge(g, on="stay_id")
    vaso_hr = vaso_g[(vaso_g["admin_dttm"] < vaso_g["end_time"]) &
                     (vaso_g["end_dttm"]   > vaso_g["start_time"])]
    vaso_agg = (vaso_hr.groupby(["stay_id", "time_hour"])["med_dose"]
                       .mean().reset_index()
                       .rename(columns={"med_dose": "vaso_dose"}))
    grid = grid.merge(vaso_agg, on=["stay_id", "time_hour"], how="left")
    grid["vaso_dose"] = grid["vaso_dose"].fillna(0.0)
    return grid


# Plausibility window for a charted mean arterial pressure, in mmHg. Values outside it are
# charting artifacts, not low or high blood pressures: 0 is an arterial line being zeroed or
# a disconnected cuff, and three-digit values above this are transducer spikes. The window is
# deliberately wide -- it is meant to catch impossible values, not to winsorize real shock --
# and is applied before the hourly mean and the hourly minimum are taken (see add_mbp).
_MAP_PLAUSIBLE = (10.0, 250.0)


def add_mbp(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    """Hourly MAP: the hour's MEAN (`mbp`), its WORST (lowest) value (`mbp_min`),
    and how many measurements the hour contained (`mbp_n`).

    A mean smooths over the hour; the decision to add a second vasopressor is made against
    the pressure the clinician actually saw, which is the lowest one. `mbp_n` is carried so
    a reader can tell the two apart: in an hour with a single measurement `mbp_min == mbp`
    by construction, and the "worst" reading means nothing there.

    Both statistics are computed over the SAME plausibility-filtered records
    (_MAP_PLAUSIBLE). A mean absorbs an artifact; a minimum is defined by it -- an arterial
    line being zeroed charts a MAP of 0, and without the filter that artifact becomes the
    hour's "worst MAP" at every site that charts it. Filtering only the minimum would make
    the two statistics describe different record sets, so the filter applies to both; the
    number of records dropped is printed so each site can check it against its own charting.
    """
    vitals = lower_categories(pd.read_parquet(clif_dir / "clif_vitals.parquet"))
    mbp = vitals[vitals["vital_category"] == "map"][
        ["hospitalization_id", "recorded_dttm", "vital_value"]
    ].copy()
    mbp = mbp.rename(columns={"hospitalization_id": "stay_id"})
    mbp["recorded_dttm"] = to_naive_utc(mbp["recorded_dttm"])

    _lo, _hi = _MAP_PLAUSIBLE
    _n_before = int(mbp["vital_value"].notna().sum())
    mbp = mbp[mbp["vital_value"].between(_lo, _hi)]
    _n_dropped = _n_before - len(mbp)
    if _n_dropped:
        print(f"  MAP: dropped {_n_dropped:,} of {_n_before:,} records outside "
              f"{_lo:g}-{_hi:g} mmHg before hourly aggregation "
              f"({100 * _n_dropped / _n_before:.2f}%)")

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    mbp_g = mbp.merge(g, on="stay_id")
    mbp_hr = mbp_g[(mbp_g["recorded_dttm"] >= mbp_g["start_time"]) &
                   (mbp_g["recorded_dttm"] < mbp_g["end_time"])]
    mbp_agg = (mbp_hr.groupby(["stay_id", "time_hour"])["vital_value"]
                     .agg(mbp="mean", mbp_min="min", mbp_n="count")
                     .reset_index())
    grid = grid.merge(mbp_agg, on=["stay_id", "time_hour"], how="left")
    return grid


def add_ventil(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    resp = pd.read_parquet(clif_dir / "clif_respiratory_support.parquet")
    imv = resp[resp["device_category"].isin(["IMV"])][
        ["hospitalization_id", "recorded_dttm"]
    ].copy()
    imv = imv.rename(columns={"hospitalization_id": "stay_id"})
    imv["recorded_dttm"] = to_naive_utc(imv["recorded_dttm"])

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    imv_g = imv.merge(g, on="stay_id")
    imv_hr = (imv_g[(imv_g["recorded_dttm"] >= imv_g["start_time"]) &
                    (imv_g["recorded_dttm"] < imv_g["end_time"])]
              .groupby(["stay_id", "time_hour"]).size().reset_index(name="_n"))
    imv_hr["ventil"] = 1
    grid = grid.merge(imv_hr[["stay_id", "time_hour", "ventil"]],
                      on=["stay_id", "time_hour"], how="left")
    grid["ventil"] = grid["ventil"].fillna(0).astype(int)
    return grid


def add_rrt(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    rrt_all = pd.read_parquet(clif_dir / "clif_crrt_therapy.parquet")[
        ["hospitalization_id", "recorded_dttm"]
    ].copy()
    rrt_all = rrt_all.rename(columns={"hospitalization_id": "stay_id"})
    rrt_all["recorded_dttm"] = to_naive_utc(rrt_all["recorded_dttm"])

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    rrt_g = rrt_all.merge(g, on="stay_id")
    rrt_hr = (rrt_g[(rrt_g["recorded_dttm"] >= rrt_g["start_time"]) &
                    (rrt_g["recorded_dttm"] < rrt_g["end_time"])]
              .groupby(["stay_id", "time_hour"]).size().reset_index(name="_n"))
    rrt_hr["rrt"] = 1
    grid = grid.merge(rrt_hr[["stay_id", "time_hour", "rrt"]],
                      on=["stay_id", "time_hour"], how="left")
    grid["rrt"] = grid["rrt"].fillna(0).astype(int)
    return grid


def add_steroids(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    meds_i = lower_categories(pd.read_parquet(clif_dir / "clif_medication_admin_intermittent.parquet"))
    steroids = meds_i[meds_i["med_category"].isin(STEROID_CATEGORIES)][
        ["hospitalization_id", "admin_dttm"]
    ].copy()
    steroids = steroids.rename(columns={"hospitalization_id": "stay_id"})
    steroids["admin_dttm"] = to_naive_utc(steroids["admin_dttm"])

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    st_g = steroids.merge(g, on="stay_id")
    st_hr = (
        st_g[
            (st_g["admin_dttm"] >= st_g["start_time"]) &
            (st_g["admin_dttm"] <  st_g["end_time"])
        ]
        .groupby(["stay_id", "time_hour"]).size().reset_index(name="_n")
    )
    st_hr["_given"] = 1

    grid = grid.sort_values(["stay_id", "time_hour"])
    grid = grid.merge(st_hr[["stay_id", "time_hour", "_given"]],
                      on=["stay_id", "time_hour"], how="left")
    grid["_given"] = grid["_given"].fillna(0).astype(int)
    grid["steroid"] = (
        (grid["_given"] | grid.groupby("stay_id")["_given"].shift(1, fill_value=0))
        .astype(int)
    )
    grid = grid.drop(columns="_given")
    return grid


def add_vitals(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    vitals = lower_categories(pd.read_parquet(clif_dir / "clif_vitals.parquet"))
    target = vitals[vitals["vital_category"].isin(
        ["heart_rate", "spo2", "temp_c", "respiratory_rate"]
    )][
        ["hospitalization_id", "recorded_dttm", "vital_category", "vital_value"]
    ].copy()
    target = target.rename(columns={"hospitalization_id": "stay_id"})
    target["recorded_dttm"] = to_naive_utc(target["recorded_dttm"])
    target = target.dropna(subset=["recorded_dttm"])

    traj_start = (grid[grid["time_hour"] == 0][["stay_id", "start_time"]]
                  .rename(columns={"start_time": "traj_start"}))
    target = target.merge(traj_start, on="stay_id", how="inner")
    target["time_hour"] = ((target["recorded_dttm"] - target["traj_start"])
                           .dt.total_seconds() / 3600).astype(int)
    max_hour = grid.groupby("stay_id")["time_hour"].max().rename("max_hour")
    target = target.merge(max_hour, on="stay_id", how="inner")
    target = target[(target["time_hour"] >= 0) & (target["time_hour"] <= target["max_hour"])]

    v_last = (target.sort_values("recorded_dttm")
              .groupby(["stay_id", "time_hour", "vital_category"])["vital_value"]
              .last().reset_index())
    v_wide = (v_last.pivot_table(index=["stay_id", "time_hour"],
                                  columns="vital_category",
                                  values="vital_value")
              .reset_index())
    v_wide.columns.name = None
    v_wide = v_wide.rename(columns={"temp_c": "temperature"})
    grid = grid.merge(v_wide, on=["stay_id", "time_hour"], how="left")
    return grid


_NEE_FACTORS_MCG = {
    "norepinephrine": 1.0,
    "epinephrine":    1.0,
    "phenylephrine":  0.1,
    "dopamine":       0.01,
    "angiotensin ii": 10.0,
}
_VASO_FACTOR_U_MIN = 2.5
_ASSUMED_WEIGHT_KG = 70.0

_PREFERRED_UNITS_CONT = {
    "norepinephrine": "mcg/kg/min",
    "epinephrine":    "mcg/kg/min",
    "phenylephrine":  "mcg/kg/min",
    "dopamine":       "mcg/kg/min",
    "vasopressin":    "u/min",
    "vasopressine":   "u/min",
    "angiotensin ii": "mcg/kg/min",
}


# ── Vasoactive dose unit repair ───────────────────────────────────────────────
# Some sites chart a minority of continuous-vasoactive records with a WEIGHT-INDEXED unit
# while the value is actually the non-indexed rate. At NU, 2,470 of 2,091,394 norepinephrine
# records (0.12%) carry "mcg/kg/min" while 99.88% carry "mcg/min", and the mislabelled subset
# is demonstrably the same quantity as the rest:
#   * for the 366 patients charted under BOTH labels, the two sets of doses have the same
#     distribution (Mann-Whitney p = 0.12) and a paired per-patient median ratio of 1.03 --
#     a genuinely weight-indexed value would sit near 1/70 = 0.014;
#   * taken at face value the mislabelled p90 of 18 mcg/kg/min is ~1,260 mcg/min for a 70 kg
#     patient, roughly 25x the maximum reported in the literature.
# Left alone those records pass through conversion untouched (they are already in the
# preferred unit) and produce norepinephrine doses of 20-30 mcg/kg/min in the features.
#
# Two rules, applied before conversion. Neither changes a dose or drops a row: only a unit
# label that cannot be right is corrected, and clifpy then divides by the patient's weight
# like any other non-indexed record.
#
#   1. GROUP rule. If a drug's weight-indexed label is a small minority at this site, the
#      matching non-indexed label is the dominant one, and the minority group's MEDIAN dose
#      is too high to be a weight-indexed dose, then the whole minority group is relabelled.
#      This is the NU norepinephrine case, and it is the rule the paired evidence supports:
#      the population is mislabelled, not just its extreme tail.
#   2. RECORD backstop. Any individual record above an absolute ceiling for its weight-
#      indexed unit is relabelled even when the group rule does not fire -- this catches
#      stray errors inside a unit that IS dominant and correct at the site (NU dopamine is
#      99.97% mcg/kg/min, with 5 records at 508-999).
#
# A site whose units are consistent and plausible is left completely untouched: NU's 10
# epinephrine mcg/kg/min records (median 0.05) are correctly weight-indexed and survive both
# rules. Thresholds are clinical maxima set well above any dose actually given (published
# refractory-shock norepinephrine tops out around 3-5 mcg/kg/min).
_UNIT_REPAIR = {
    # med_category:   (weight-indexed unit, non-indexed unit,
    #                  max plausible MEDIAN for the group rule, absolute per-record ceiling)
    "norepinephrine": ("mcg/kg/min",   "mcg/min",   0.5,  5.0),
    "epinephrine":    ("mcg/kg/min",   "mcg/min",   0.5,  5.0),
    "phenylephrine":  ("mcg/kg/min",   "mcg/min",   2.0,  10.0),
    "dopamine":       ("mcg/kg/min",   "mcg/min",   20.0, 50.0),
    "vasopressin":    ("units/kg/min", "units/min", 0.01, 0.05),
}
# A weight-indexed label is treated as a suspect minority below this share of the drug's
# records at the site. Above it, the label is in routine use and only the record-level
# ceiling applies.
_UNIT_MINORITY_FRAC = 0.05


# Maximum physiologically possible dose in the PREFERRED (converted) unit. Relabelling a
# unit cannot rescue a value that is wrong whatever the unit -- UCMC has 10 dopamine records
# at 6e5-8e5 and 131 norepinephrine records up to 1,220 that are data-entry errors, not unit
# errors. After conversion, anything above these ceilings has its dose set to NaN, which
# removes it from NEE and from the dose features (both require a non-null converted dose)
# while leaving the record in place -- cohort entry keys off the NE admin timestamps only
# (get_ne_records), never the dose, so nulling a dose cannot change who is in the cohort.
_CONVERTED_DOSE_CEILING = {
    "norepinephrine": 5.0,     # mcg/kg/min; published refractory-shock maxima are 3-5
    "epinephrine":    5.0,     # mcg/kg/min
    "phenylephrine":  20.0,    # mcg/kg/min
    "dopamine":       50.0,    # mcg/kg/min; max clinical rate is 20
    "angiotensin ii": 0.1,     # mcg/kg/min; max labelled rate is 0.08
    "vasopressin":    0.2,     # units/min; usual fixed rate is 0.03-0.04
}


def drop_implausible_converted_doses(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Set `med_dose_converted` to NaN where it exceeds _CONVERTED_DOSE_CEILING.

    Applied after unit conversion, so it catches values that are impossible on any reading
    (data-entry errors) rather than unit mislabelling, which repair_vasoactive_dose_units
    handles. Rows are kept; only the implausible dose is dropped.
    """
    if df.empty or "med_dose_converted" not in df.columns:
        return df
    out = df.copy()
    cat = out["med_category"].astype("string").str.strip().str.lower()
    # .copy() matters: pd.to_numeric hands back a view when the column is already float,
    # so without it the assignment below would blank the values we are about to report on.
    dose = pd.to_numeric(out["med_dose_converted"], errors="coerce").copy()
    key = "stay_id" if "stay_id" in out.columns else "hospitalization_id"
    # Only rows that actually converted are of interest. A FAILED conversion keeps the raw
    # value in med_dose_converted -- at NU, patients with no recorded weight (4.9% of
    # hospitalizations) cannot have mcg/min divided, so those rows carry raw mcg/min
    # magnitudes. add_nee / add_ne_dose already drop them on _convert_status, so counting
    # them here would report thousands of "implausible" doses that were never in use.
    ok_status = (out["_convert_status"].astype("string").str.lower() == "success"
                 if "_convert_status" in out.columns else pd.Series(True, index=out.index))
    total = 0
    for med, ceiling in _CONVERTED_DOSE_CEILING.items():
        bad = ok_status & (cat == med) & dose.notna() & (dose > ceiling)
        n = int(bad.sum())
        if not n:
            continue
        if verbose:
            d = dose[bad]
            print(f"    {med}: dropped {n:,} converted dose(s) above {ceiling:g} "
                  f"({out.loc[bad, key].nunique():,} hospitalizations; "
                  f"median {d.median():.3g}, max {d.max():.3g})")
        out.loc[bad, "med_dose_converted"] = np.nan
        total += n
    if verbose and not total:
        print("    all converted doses within physiological range")
    return out


def repair_vasoactive_dose_units(med_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Relabel weight-indexed vasoactive doses whose value cannot be weight-indexed.

    See the note above _UNIT_REPAIR for the two rules and the evidence behind them.
    Returns the DataFrame with `med_dose_unit` corrected for the offending rows. Doses are
    never modified and no row is dropped.
    """
    if med_df.empty or "med_dose_unit" not in med_df.columns:
        return med_df
    df = med_df.copy()
    unit = df["med_dose_unit"].astype("string").str.strip().str.lower()
    cat = df["med_category"].astype("string").str.strip().str.lower()
    dose = pd.to_numeric(df["med_dose"], errors="coerce")
    pos = dose.notna() & (dose > 0)        # zeros carry no scale information

    total = 0
    for med, (wu, flat_unit, med_ceiling, rec_ceiling) in _UNIT_REPAIR.items():
        in_cat = cat == med
        n_cat = int(in_cat.sum())
        if not n_cat:
            continue
        is_wu = in_cat & (unit == wu)
        n_wu = int(is_wu.sum())
        if not n_wu:
            continue
        share = n_wu / n_cat
        dominant_is_flat = int((in_cat & (unit == flat_unit)).sum()) > n_wu
        grp_median = dose[is_wu & pos].median()

        reason, bad = None, None
        if (share < _UNIT_MINORITY_FRAC and dominant_is_flat
                and pd.notna(grp_median) and grp_median > med_ceiling):
            reason = (f"minority label ({100 * share:.2f}% of records) with median "
                      f"{grp_median:.3g} > {med_ceiling:g}, site charts {flat_unit} otherwise")
            bad = is_wu
        else:
            over = is_wu & pos & (dose > rec_ceiling)
            if int(over.sum()):
                reason = f"{int(over.sum())} record(s) above the {rec_ceiling:g} ceiling for {wu}"
                bad = over
        if bad is None:
            continue

        n = int(bad.sum())
        df.loc[bad, "med_dose_unit"] = flat_unit
        total += n
        if verbose:
            d = dose[bad & pos]
            n_pat = df.loc[bad, "hospitalization_id"].nunique()
            print(f"    {med}: relabelled {n:,} of {n_cat:,} records {wu} -> {flat_unit} "
                  f"({n_pat:,} hospitalizations; median {d.median():.3g}, max {d.max():.3g})")
            print(f"        reason: {reason}")
    if verbose:
        print(f"    total relabelled: {total:,}" if total else
              "    dose units look consistent - nothing relabelled")
    return df


def _load_and_convert_meds(co: ClifOrchestrator, stay_ids: list) -> pd.DataFrame:
    co.load_table("medication_admin_continuous", filters={"hospitalization_id": stay_ids})
    lower_categories(co.medication_admin_continuous.df)  # clifpy matches preferred units by med_category
    # No vital_category filter: clifpy's filter is case-sensitive, so weight is selected below.
    co.load_table("vitals", filters={"hospitalization_id": stay_ids})

    if co.vitals is not None and co.vitals.df is not None:
        lower_categories(co.vitals.df)
        w_df = (
            co.vitals.df[co.vitals.df["vital_category"] == "weight_kg"]
            [["hospitalization_id", "recorded_dttm", "vital_value"]]
            .dropna(subset=["vital_value"])
            .rename(columns={"vital_value": "weight_kg"})
            .sort_values("recorded_dttm")
        )
        if not w_df.empty:
            med_df = co.medication_admin_continuous.df.copy().sort_values("admin_dttm")
            med_keys = med_df[["hospitalization_id", "admin_dttm"]].dropna(subset=["admin_dttm"]).drop_duplicates()

            # Normalize datetime precision — clifpy returns us, raw parquet returns ns;
            # pandas 2.0+ merge_asof requires identical dtypes.
            med_keys = med_keys.copy()
            med_keys["admin_dttm"] = med_keys["admin_dttm"].astype("datetime64[us, UTC]")
            w_df["recorded_dttm"] = w_df["recorded_dttm"].astype("datetime64[us, UTC]")

            wt_bwd = pd.merge_asof(
                med_keys, w_df,
                left_on="admin_dttm", right_on="recorded_dttm",
                by="hospitalization_id", direction="backward",
            )[["hospitalization_id", "admin_dttm", "weight_kg"]]

            wt_fwd = pd.merge_asof(
                med_keys, w_df,
                left_on="admin_dttm", right_on="recorded_dttm",
                by="hospitalization_id", direction="forward",
            )[["hospitalization_id", "admin_dttm", "weight_kg"]].rename(
                columns={"weight_kg": "_wt_fwd"}
            )

            wt = wt_bwd.merge(wt_fwd, on=["hospitalization_id", "admin_dttm"])
            wt["weight_kg"] = wt["weight_kg"].fillna(wt["_wt_fwd"])
            wt = wt[["hospitalization_id", "admin_dttm", "weight_kg"]]

            co.medication_admin_continuous.df = med_df.merge(
                wt, on=["hospitalization_id", "admin_dttm"], how="left"
            )

    # Correct impossible weight-indexed unit labels BEFORE conversion, so clifpy applies
    # the patient's weight to the records that need it (see repair_vasoactive_dose_units).
    print("  Checking continuous vasoactive dose units...")
    co.medication_admin_continuous.df = repair_vasoactive_dose_units(
        co.medication_admin_continuous.df)

    co.convert_dose_units_for_continuous_meds(
        preferred_units=_PREFERRED_UNITS_CONT,
        save_to_table=True,
        override=True,
    )
    df = co.medication_admin_continuous.df_converted.copy()
    df = df.rename(columns={"hospitalization_id": "stay_id"})
    df["admin_dttm"] = to_naive_utc(df["admin_dttm"])
    print("  Checking converted vasoactive doses for physiological plausibility...")
    df = drop_implausible_converted_doses(df)
    return df


def add_nee(grid: pd.DataFrame, meds: pd.DataFrame) -> pd.DataFrame:
    converted = meds[meds["_convert_status"] == "success"].copy()

    cath = converted[
        converted["med_category"].isin(_NEE_FACTORS_MCG) &
        converted["med_dose_converted"].notna()
    ][["stay_id", "admin_dttm", "med_category", "med_dose_converted"]].copy()
    cath["nee_contrib"] = cath["med_dose_converted"] * cath["med_category"].map(_NEE_FACTORS_MCG)

    vaso_cats = {"vasopressin", "vasopressine", "terlipressin"}
    vaso = converted[
        converted["med_category"].str.lower().isin(vaso_cats) &
        converted["med_dose_converted"].notna()
    ][["stay_id", "admin_dttm", "med_dose_converted"]].copy()
    vaso["nee_contrib"] = vaso["med_dose_converted"] * _VASO_FACTOR_U_MIN
    vaso["med_category"] = "vasopressin"

    contrib = pd.concat([
        cath[["stay_id", "admin_dttm", "med_category", "nee_contrib"]],
        vaso[["stay_id", "admin_dttm", "med_category", "nee_contrib"]],
    ], ignore_index=True)
    contrib = contrib.sort_values(["stay_id", "med_category", "admin_dttm"])
    contrib["end_dttm"] = (contrib.groupby(["stay_id", "med_category"])["admin_dttm"]
                                   .shift(-1)
                                   .fillna(pd.Timestamp("2100-01-01")))
    contrib.loc[contrib["nee_contrib"] == 0.0, "end_dttm"] = (
        contrib.loc[contrib["nee_contrib"] == 0.0, "admin_dttm"]
    )

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    c_g = contrib.merge(g, on="stay_id")
    c_hr = c_g[(c_g["admin_dttm"] < c_g["end_time"]) &
               (c_g["end_dttm"]   > c_g["start_time"])]
    # Mean WITHIN a drug for the hour, then sum ACROSS drugs. Summing straight over
    # (stay_id, time_hour) also adds up every separate admin record of the SAME drug inside
    # the hour, so a site that re-charts a running infusion several times an hour gets an
    # NEE inflated by exactly that record count (NU: an NE dose of 20 charted 4x became an
    # NEE of 80). add_ne_dose / add_vaso_dose / add_nee_components already average per hour;
    # this is the one place that did not.
    nee_agg = (c_hr.groupby(["stay_id", "time_hour", "med_category"])["nee_contrib"]
                   .mean()
                   .groupby(level=["stay_id", "time_hour"]).sum()
                   .reset_index()
                   .rename(columns={"nee_contrib": "nee"}))
    grid = grid.merge(nee_agg, on=["stay_id", "time_hour"], how="left")
    grid["nee"] = grid["nee"].fillna(0.0)
    return grid


_NEE_COMPONENT_CATS = ["epinephrine", "phenylephrine", "dopamine", "angiotensin ii"]


def add_nee_components(grid: pd.DataFrame, meds: pd.DataFrame) -> pd.DataFrame:
    converted = meds[meds["_convert_status"] == "success"].copy()
    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]

    for med_cat in _NEE_COMPONENT_CATS:
        sub = converted[
            (converted["med_category"] == med_cat) &
            converted["med_dose_converted"].notna()
        ][["stay_id", "admin_dttm", "med_dose_converted"]].copy()

        if sub.empty:
            grid[med_cat] = 0.0
            continue

        sub = sub.sort_values(["stay_id", "admin_dttm"])
        sub["end_dttm"] = (sub.groupby("stay_id")["admin_dttm"]
                           .shift(-1)
                           .fillna(pd.Timestamp("2100-01-01")))
        sub.loc[sub["med_dose_converted"] == 0.0, "end_dttm"] = (
            sub.loc[sub["med_dose_converted"] == 0.0, "admin_dttm"]
        )

        sub_g = sub.merge(g, on="stay_id")
        sub_hr = sub_g[(sub_g["admin_dttm"] < sub_g["end_time"]) &
                       (sub_g["end_dttm"]   > sub_g["start_time"])]
        agg = (sub_hr.groupby(["stay_id", "time_hour"])["med_dose_converted"]
               .mean().reset_index()
               .rename(columns={"med_dose_converted": med_cat}))
        grid = grid.merge(agg, on=["stay_id", "time_hour"], how="left")
        grid[med_cat] = grid[med_cat].fillna(0.0)

    return grid


def add_labs(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    labs = lower_categories(pd.read_parquet(clif_dir / "clif_labs.parquet"))
    target = labs[labs["lab_category"].isin(
        ["bun", "creatinine", "lactate", "wbc", "platelet_count",
         "hemoglobin", "bilirubin_total", "po2_arterial"]
    )][["hospitalization_id", "lab_result_dttm", "lab_category", "lab_value_numeric"]].copy()
    target = target.rename(columns={"hospitalization_id": "stay_id"})
    target["lab_result_dttm"] = to_naive_utc(target["lab_result_dttm"])

    g = grid[["stay_id", "time_hour", "end_time"]]
    lab_g = target.merge(g, on="stay_id")
    lab_win = lab_g[lab_g["lab_result_dttm"] < lab_g["end_time"]]
    lab_last = (lab_win.sort_values("lab_result_dttm")
                .groupby(["stay_id", "time_hour", "lab_category"])["lab_value_numeric"]
                .last().reset_index())
    lab_wide = (lab_last.pivot_table(index=["stay_id", "time_hour"],
                                     columns="lab_category",
                                     values="lab_value_numeric")
                .reset_index())
    lab_wide.columns.name = None
    lab_wide = lab_wide.rename(columns={
        "platelet_count": "platelet",
        "bilirubin_total": "bilirubin",
    })
    grid = grid.merge(lab_wide, on=["stay_id", "time_hour"], how="left")
    return grid


def add_gcs(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    pa_path = clif_dir / "clif_patient_assessments.parquet"
    if not pa_path.exists():
        grid["gcs"] = np.nan
        return grid
    pa = lower_categories(pd.read_parquet(pa_path))
    gcs = pa[pa["assessment_category"] == "gcs_total"][
        ["hospitalization_id", "recorded_dttm", "numerical_value"]
    ].copy()
    gcs = gcs.rename(columns={"hospitalization_id": "stay_id"})
    gcs["recorded_dttm"] = to_naive_utc(gcs["recorded_dttm"])

    g = grid[["stay_id", "time_hour", "end_time"]]
    gcs_g = gcs.merge(g, on="stay_id")
    gcs_win = gcs_g[gcs_g["recorded_dttm"] < gcs_g["end_time"]]
    gcs_last = (gcs_win.sort_values("recorded_dttm")
                .groupby(["stay_id", "time_hour"])["numerical_value"]
                .last().reset_index()
                .rename(columns={"numerical_value": "gcs"}))
    grid = grid.merge(gcs_last, on=["stay_id", "time_hour"], how="left")
    return grid


# Canonical respiratory device categories (SOFA-respiratory axis), Room Air
# is the reference/no-support level for the regression covariate. Keyed by the lowercased
# name so a site's device_category maps back to clifpy's spelling, which 05 relies on.
_DEVICE_CATEGORIES = {d.lower(): d for d in DEVICE_RANK_DICT}


def add_resp_support(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    """Hourly device_category + fio2_set (last observed within the hour,
    then forward-filled per stay_id — these are persistent device/ventilator
    settings, not one-off measurements, so LOCF avoids dropping hours where
    nothing was re-documented)."""
    resp_path = clif_dir / "clif_respiratory_support.parquet"
    if not resp_path.exists():
        grid["device_category"] = np.nan
        grid["fio2_set"] = np.nan
        return grid

    resp = lower_categories(pd.read_parquet(resp_path))[
        ["hospitalization_id", "recorded_dttm", "device_category", "fio2_set"]
    ].copy()
    resp = resp.rename(columns={"hospitalization_id": "stay_id"})
    resp["recorded_dttm"] = to_naive_utc(resp["recorded_dttm"])
    resp["device_category"] = resp["device_category"].map(_DEVICE_CATEGORIES)

    g = grid[["stay_id", "time_hour", "end_time"]]
    resp_g = resp.merge(g, on="stay_id")
    resp_win = resp_g[resp_g["recorded_dttm"] < resp_g["end_time"]]
    resp_last = (resp_win.sort_values("recorded_dttm")
                 .groupby(["stay_id", "time_hour"])[["device_category", "fio2_set"]]
                 .last().reset_index())
    grid = grid.merge(resp_last, on=["stay_id", "time_hour"], how="left")

    grid = grid.sort_values(["stay_id", "time_hour"])
    grid["device_category"] = grid.groupby("stay_id")["device_category"].ffill()
    grid["fio2_set"] = grid.groupby("stay_id")["fio2_set"].ffill()
    return grid


def add_fluids(grid: pd.DataFrame, clif_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    meds = pd.read_parquet(clif_dir / "clif_medication_admin_continuous.parquet")

    all_fl = meds[meds["med_group"] == "fluids_electrolytes"][
        ["hospitalization_id", "admin_dttm", "med_category",
         "med_dose", "med_dose_unit", "mar_action_category"]
    ].copy()
    all_fl = all_fl.rename(columns={"hospitalization_id": "stay_id"})
    all_fl["admin_dttm"] = to_naive_utc(all_fl["admin_dttm"])
    all_fl = all_fl.sort_values(["stay_id", "med_category", "admin_dttm"])

    all_fl["end_dttm"] = (
        all_fl.groupby(["stay_id", "med_category"])["admin_dttm"]
        .shift(-1)
        .fillna(pd.Timestamp("2100-01-01"))
    )

    action_lo = all_fl["mar_action_category"].str.lower().fillna("").str.strip()
    is_stop = (action_lo == "stop") | (all_fl["med_dose"].fillna(-1) == 0.0)
    all_fl.loc[is_stop, "end_dttm"] = all_fl.loc[is_stop, "admin_dttm"]

    unit_norm = all_fl["med_dose_unit"].str.lower().str.strip()
    fluids = all_fl[
        all_fl["med_dose"].notna() &
        unit_norm.isin(["ml/hr", "ml/kg/hr"]) &
        ~is_stop
    ].copy()

    weight_map = cohort.set_index("stay_id")["weight"].fillna(_ASSUMED_WEIGHT_KG)
    fluids["weight_kg"] = fluids["stay_id"].map(weight_map).fillna(_ASSUMED_WEIGHT_KG)
    per_kg = fluids["med_dose_unit"].str.lower().str.strip() == "ml/kg/hr"
    fluids.loc[per_kg, "med_dose"] = fluids.loc[per_kg, "med_dose"] * fluids.loc[per_kg, "weight_kg"]
    fluids = fluids.drop(columns=["med_dose_unit", "weight_kg", "mar_action_category"])

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]
    f_g = fluids.merge(g, on="stay_id")
    f_hr = f_g[
        (f_g["admin_dttm"] < f_g["end_time"]) &
        (f_g["end_dttm"]   > f_g["start_time"])
    ].copy()

    overlap_start = f_hr[["admin_dttm", "start_time"]].max(axis=1)
    overlap_end   = f_hr[["end_dttm",   "end_time"]].min(axis=1)
    f_hr["volume_ml"] = (overlap_end - overlap_start).dt.total_seconds() / 3600 * f_hr["med_dose"]

    fluids_agg = (
        f_hr.groupby(["stay_id", "time_hour"])["volume_ml"]
        .sum().reset_index()
        .rename(columns={"volume_ml": "fluids"})
    )
    grid = grid.merge(fluids_agg, on=["stay_id", "time_hour"], how="left")
    grid["fluids"] = grid["fluids"].fillna(0.0)
    return grid


def add_explicitly_stopped(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    meds = lower_categories(pd.read_parquet(clif_dir / "clif_medication_admin_continuous.parquet"))[
        ["hospitalization_id", "admin_dttm", "med_category", "med_dose", "mar_action_name"]
    ].copy()
    meds = meds.rename(columns={"hospitalization_id": "stay_id"})
    meds["admin_dttm"] = to_naive_utc(meds["admin_dttm"])

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]

    for med_cat, col_name in [
        ("norepinephrine", "norepi_explicitly_stopped"),
        ("vasopressin",    "vaso_explicitly_stopped"),
    ]:
        stopped = meds[
            (meds["med_category"] == med_cat) &
            (
                meds["mar_action_name"].str.lower().str.contains(
                    "stop|discontinu|held|off|cancel|ended", na=False
                ) |
                (meds["med_dose"].fillna(-1) == 0)
            )
        ].copy()
        stopped_g = stopped.merge(g, on="stay_id")
        stopped_hr = stopped_g[
            (stopped_g["admin_dttm"] >= stopped_g["start_time"]) &
            (stopped_g["admin_dttm"] <  stopped_g["end_time"])
        ].groupby(["stay_id", "time_hour"]).size().reset_index(name="_n")
        stopped_hr[col_name] = 1
        grid = grid.merge(stopped_hr[["stay_id", "time_hour", col_name]],
                          on=["stay_id", "time_hour"], how="left")
        grid[col_name] = grid[col_name].fillna(0).astype(int)
    return grid


def add_mar_actions(grid: pd.DataFrame, clif_dir: Path) -> pd.DataFrame:
    meds = lower_categories(pd.read_parquet(clif_dir / "clif_medication_admin_continuous.parquet"))

    action_col = next(
        (c for c in ["mar_action_group", "mar_action_name"] if c in meds.columns),
        None,
    )
    if action_col is None:
        grid["ne_mar_action"]   = np.nan
        grid["vaso_mar_action"] = np.nan
        return grid

    meds = meds[["hospitalization_id", "admin_dttm", "med_category", action_col]].copy()
    meds = meds.rename(columns={"hospitalization_id": "stay_id"})
    meds["admin_dttm"] = to_naive_utc(meds["admin_dttm"])

    g = grid[["stay_id", "time_hour", "start_time", "end_time"]]

    for med_cat, col_name in [
        ("norepinephrine", "ne_mar_action"),
        ("vasopressin",    "vaso_mar_action"),
    ]:
        med_sub = meds[meds["med_category"] == med_cat]
        med_g   = med_sub.merge(g, on="stay_id")
        med_hr  = med_g[
            (med_g["admin_dttm"] >= med_g["start_time"]) &
            (med_g["admin_dttm"] <  med_g["end_time"])
        ]
        last_action = (
            med_hr.sort_values("admin_dttm")
            .groupby(["stay_id", "time_hour"])[action_col]
            .last()
            .reset_index()
            .rename(columns={action_col: col_name})
        )
        grid = grid.merge(last_action, on=["stay_id", "time_hour"], how="left")

    return grid


def add_hourly_sofa(grid: pd.DataFrame, co: ClifOrchestrator) -> pd.DataFrame:
    cohort_ids = grid["stay_id"].unique().tolist()

    traj = (grid.groupby("stay_id")
            .agg(start_time=("start_time", "min"), end_time=("end_time", "max"))
            .reset_index()
            .rename(columns={"stay_id": "hospitalization_id"}))
    traj["start_time"] = pd.to_datetime(traj["start_time"], utc=True)
    traj["end_time"]   = pd.to_datetime(traj["end_time"],   utc=True)

    _load_sofa_tables(co, cohort_ids)
    co.create_wide_dataset(
        category_filters=REQUIRED_SOFA_CATEGORIES_BY_TABLE,
        cohort_df=traj,
        return_dataframe=True,
    )
    _add_missing_med_cols(co)

    sofa_scores = co.compute_sofa_scores(
        wide_df=co.wide_df,
        id_name="hospitalization_id",
        fill_na_scores_with_zero=True,
        remove_outliers=True,
        create_new_wide_df=False,
    )
    sofa_scores = (sofa_scores[["hospitalization_id", "sofa_total"]]
                   .rename(columns={"hospitalization_id": "stay_id", "sofa_total": "sofa"}))
    grid = grid.merge(sofa_scores, on="stay_id", how="left")
    grid["sofa"] = grid["sofa"].fillna(0.0)
    return grid


def diagnose_ne_zero_at_t0(
    features: pd.DataFrame,
    cohort: pd.DataFrame,
    meds: pd.DataFrame,
    clif_dir: Path,
) -> pd.DataFrame:
    """Verify the invariant that NE dose > 0 at t=0, and attribute any violations.

    t=0 is defined as the first norepinephrine administration, so
    `features.norepinephrine` at time_hour == 0 should never be zero.  Any
    violation is a data-plumbing artifact, not a clinical finding.  This
    function classifies each affected patient by cause so the invariant can be
    audited rather than silently tolerated:

      zero_dose_at_t0        The anchoring MAR record itself carries dose 0 —
                             an EHR "start" marker written before the actual
                             rate is entered.  Zero-dose records are given a
                             zero-length interval by add_ne_dose, so nothing
                             overlaps hour 0.
      dose_null_at_t0        The anchoring record has a null med_dose, so it is
                             dropped before dose intervals are built.
      unit_conversion_failed The anchoring record has a real dose but clifpy
                             could not convert its unit to mcg/kg/min (usually a
                             missing weight or an unrecognised med_dose_unit).
      anchor_record_missing  No raw NE row at first_norepi_time — indicates the
                             anchor and the feature build disagree about the
                             source table, and should never occur.
      unexplained            A convertible, non-zero NE record exists at t=0 but
                             the hourly mean is still 0 — a genuine bug in the
                             interval overlap logic.  Investigate.

    Returns a one-row-per-cause aggregate DataFrame (safe to share).
    """
    ne_t0 = features[features["time_hour"] == 0].set_index("stay_id")["norepinephrine"]
    zero_ids = list(ne_t0[ne_t0 == 0].index)

    n_total = int(features["stay_id"].nunique())
    if not zero_ids:
        print(f"  NE>0 at t=0 verified for all {n_total:,} patients.")
        return pd.DataFrame([{"cause": "none — invariant holds",
                              "n_patients": 0,
                              "n_total_patients": n_total}])

    anchors = (cohort[["stay_id", "first_norepi_time"]]
               .drop_duplicates(subset=["stay_id"])
               .copy())
    anchors["t0"] = to_naive_utc(pd.to_datetime(anchors["first_norepi_time"], utc=True))
    anchors = anchors[anchors["stay_id"].isin(zero_ids)]

    # Raw NE records (pre-conversion) at the anchoring timestamp
    raw = lower_categories(pd.read_parquet(
        clif_dir / "clif_medication_admin_continuous.parquet",
        columns=["hospitalization_id", "admin_dttm", "med_category",
                 "med_dose", "med_dose_unit"],
    ))
    raw = raw[(raw["med_category"] == "norepinephrine") &
              raw["hospitalization_id"].isin(zero_ids)].copy()
    raw = raw.rename(columns={"hospitalization_id": "stay_id"})
    raw["admin_dttm"] = to_naive_utc(raw["admin_dttm"])
    raw_t0 = raw.merge(anchors[["stay_id", "t0"]], on="stay_id")
    raw_t0 = raw_t0[raw_t0["admin_dttm"] == raw_t0["t0"]]

    # Converted NE records at the anchoring timestamp
    conv = meds[(meds["med_category"] == "norepinephrine") &
                meds["stay_id"].isin(zero_ids)].copy()
    conv_t0 = conv.merge(anchors[["stay_id", "t0"]], on="stay_id")
    conv_t0 = conv_t0[conv_t0["admin_dttm"] == conv_t0["t0"]]

    ids_with_raw       = set(raw_t0["stay_id"])
    ids_all_dose_null  = set(raw_t0.groupby("stay_id")["med_dose"]
                                   .apply(lambda s: s.isna().all())
                                   .loc[lambda s: s].index)
    ids_all_dose_zero  = set(raw_t0.groupby("stay_id")["med_dose"]
                                   .apply(lambda s: (s.fillna(-1) == 0).all())
                                   .loc[lambda s: s].index)
    ids_convert_ok     = set(
        conv_t0.loc[(conv_t0["_convert_status"] == "success") &
                    conv_t0["med_dose_converted"].notna() &
                    (conv_t0["med_dose_converted"] > 0), "stay_id"]
    )

    rows = []
    assigned: set = set()

    def _claim(cause: str, ids: set) -> None:
        ids = set(ids) - assigned
        assigned.update(ids)
        rows.append({"cause": cause, "n_patients": len(ids)})

    _claim("anchor_record_missing", set(zero_ids) - ids_with_raw)
    _claim("dose_null_at_t0",       ids_all_dose_null)
    _claim("zero_dose_at_t0",       ids_all_dose_zero)
    _claim("unit_conversion_failed", ids_with_raw - ids_convert_ok)
    _claim("unexplained",            set(zero_ids))

    out = pd.DataFrame(rows)
    out["n_total_patients"] = n_total
    out["pct_of_patients"] = (out["n_patients"] / n_total * 100).round(2) if n_total else np.nan

    print(f"  NE=0 at t=0 in {len(zero_ids):,} / {n_total:,} patients "
          f"({len(zero_ids)/n_total*100:.2f}%) — cause breakdown:")
    for _, r in out.iterrows():
        if r["n_patients"]:
            print(f"    {r['cause']}: {int(r['n_patients']):,}")
    _unexpl = int(out.loc[out["cause"] == "unexplained", "n_patients"].sum())
    if _unexpl:
        print(f"  WARNING: {_unexpl:,} patients have a valid non-zero NE record at t=0 "
              "but an hourly mean of 0 — this is a bug in add_ne_dose, not a data artifact.")
    return out


def build_features(cohort: pd.DataFrame, co: ClifOrchestrator, clif_dir: Path) -> tuple:
    plog.checkpoint("Building the hourly grid")
    grid = build_hourly_grid(cohort)
    print(f"  {len(grid):,} patient-hours across {cohort['stay_id'].nunique()} patients")

    plog.checkpoint("Converting medication units via clifpy")
    meds = _load_and_convert_meds(co, cohort["stay_id"].tolist())

    plog.checkpoint("Adding NE dose")
    grid = add_ne_dose(grid, meds)

    plog.checkpoint("Adding vasopressin dose")
    grid = add_vaso_dose(grid, meds)

    plog.checkpoint("Adding MBP")
    grid = add_mbp(grid, clif_dir)

    plog.checkpoint("Adding ventilation (IMV)")
    grid = add_ventil(grid, clif_dir)

    plog.checkpoint("Adding RRT (CRRT + IHD)")
    grid = add_rrt(grid, clif_dir)

    plog.checkpoint("Adding steroids")
    grid = add_steroids(grid, clif_dir)

    plog.checkpoint("Adding vitals (heart rate, SpO2, temperature, respiratory rate)")
    grid = add_vitals(grid, clif_dir)

    plog.checkpoint("Adding NEE (norepinephrine equivalent dose)")
    grid = add_nee(grid, meds)

    plog.checkpoint("Adding NEE component doses (epinephrine, phenylephrine, dopamine)")
    grid = add_nee_components(grid, meds)

    plog.checkpoint("Adding labs (BUN, creatinine, lactate, WBC, platelet, hemoglobin, bilirubin)")
    grid = add_labs(grid, clif_dir)

    plog.checkpoint("Adding GCS (last observed per hour)")
    grid = add_gcs(grid, clif_dir)

    plog.checkpoint("Adding respiratory support (device_category, FiO2)")
    grid = add_resp_support(grid, clif_dir)
    po2_ok  = grid["po2_arterial"].between(0, 700)
    fio2_ok = grid["fio2_set"].between(0.21, 1.0)
    grid["p_f_ratio"] = np.where(
        po2_ok & fio2_ok, grid["po2_arterial"] / grid["fio2_set"], np.nan
    )

    plog.checkpoint("Adding explicit cessation flags (NE/vasopressin stopped events)")
    grid = add_explicitly_stopped(grid, clif_dir)

    plog.checkpoint("Adding MAR action group (NE/vasopressin, last per hour)")
    grid = add_mar_actions(grid, clif_dir)

    plog.checkpoint("Adding SOFA via clifpy (per patient, broadcast to all hours)")
    grid = add_hourly_sofa(grid, co)

    plog.checkpoint("Adding fluids (mL/hr x overlap hours from fluids_electrolytes meds)")
    grid = add_fluids(grid, clif_dir, cohort)

    grid["urine_output"] = 0.0
    grid["action_vaso"] = (grid["vaso_dose"] > 0).astype(int)

    grid = grid.merge(cohort[["stay_id", "death_hour"]], on="stay_id", how="left")
    grid["death"] = (grid["time_hour"] == grid["death_hour"]).astype(int)
    grid = grid.drop(columns=["death_hour"])

    grid = grid.drop(columns=["start_time", "end_time"])
    grid = grid.sort_values(["stay_id", "time_hour"]).reset_index(drop=True)

    # meds is returned so diagnose_ne_zero_at_t0 can inspect conversion status
    # without paying for a second clifpy unit conversion.
    return grid, meds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
_COHORT_COLS = [
    "stay_id", "hospital_death", "anchor_year_group",
    "traj_hours", "death_hour", "first_norepi_time", "trajectory_start",
    "age", "gender", "race", "weight",
    "sepsis_onset_sofa", "initial_lactate", "initial_lactate_dttm",
    "lactate_to_ne_hours", "cci_score",
    # Vasopressin timing relative to NE start (t=0)
    "vaso_before_traj",   # 1 if vasopressin in the 24 h immediately before t=0
    "vaso_before_ne",     # 1 if first vasopressin precedes t=0 at any lead time
    "vaso_to_ne_hours",   # t=0 − first_vaso_time, hours (positive = vaso first)
    "first_vaso_time",    # first vasopressin admin anywhere in the hospitalization
    "first_vaso_time_pretraj",  # first vasopressin admin inside the 24 h pre-t=0 window
    "infection_dttm",
    "location_category", "location_type", "location_name",
    "hospital_id", "hospital_type",
    "location_category_end", "location_type_end",
    "icu_los_days", "hospital_los_days", "traj_end_reason",
    "hosp_to_ne_hours",   # hours from hospital admission to NE start
    # CVC placement
    "cvc_during_hosp",      # 1 if CVC (CPT 36556 / ICD-10-PCS 02HV33Z) placed any time during hosp
    "first_cvc_dttm",       # UTC datetime of first qualifying CVC procedure (NaT if none)
    "cvc_before_ne_start",  # 1 if first_cvc_dttm < first_norepi_time (CVC pre-dated NE)
    # Comorbidities (present-on-admission ICD-10-CM, binary 0/1)
    # comorbid_liver_disease and comorbid_cirrhosis overlap; use comorbid_liver_nocirrh
    # (non-cirrhotic chronic liver disease) with comorbid_cirrhosis in models.
    "comorbid_cirrhosis",
    "comorbid_liver_disease",    # kept for Table 1 descriptives; NOT used as model fixed effect
    "comorbid_liver_nocirrh",    # comorbid_liver_disease AND NOT comorbid_cirrhosis
    "comorbid_cad",
    "comorbid_aortic_stenosis",
    "comorbid_carotid_stenosis",
]


def main():
    PATIENT_LEVEL_DIR.mkdir(parents=True, exist_ok=True)

    plog.banner(
        f"01_clif_extract.py - {SITE_NAME}",
        site=SITE_NAME, clif_dir=CLIF_DIR, output=PATIENT_LEVEL_DIR,
        timezone=TIMEZONE, trajectory_hours=TRAJECTORY_HOURS,
        ne_window_hours=NE_WINDOW_HOURS,
    )
    # CLIF tables this script reads directly (clifpy reads more of its own). Checking them
    # here turns "KeyError 40 minutes into the extract" into a one-line answer at second zero.
    # REQUIRED = read without an exists() guard, so the extract cannot proceed without it.
    # OPTIONAL = already guarded in the reader, which degrades to blank columns per site.
    _REQUIRED_TABLES = (
        "hospitalization", "adt", "patient", "vitals", "labs",
        "medication_admin_continuous", "medication_admin_intermittent",
        "microbiology_culture", "crrt_therapy",
    )
    _OPTIONAL_TABLES = (
        "patient_assessments",   # GCS
        "respiratory_support",   # device_category / FiO2
        "hospital_diagnosis",    # CCI + comorbidities
        "patient_procedures",    # CVC placement
    )
    _missing = plog.require_inputs(**{
        f"clif_{name}.parquet": CLIF_DIR / f"clif_{name}.parquet" for name in _REQUIRED_TABLES
    })
    if _missing:
        raise SystemExit(
            f"ERROR: {len(_missing)} required CLIF table(s) not found under {CLIF_DIR}: "
            f"{', '.join(_missing)}.\nCheck CLIF_DIR in config/config.py and that the "
            f"directory holds CLIF 2.1 parquet files named clif_<table>.parquet."
        )
    _absent_optional = [n for n in _OPTIONAL_TABLES
                        if not (CLIF_DIR / f"clif_{n}.parquet").exists()]
    if _absent_optional:
        print(f"  NOTE: optional table(s) absent, the columns they feed will be blank: "
              f"{', '.join(_absent_optional)}", flush=True)

    co = ClifOrchestrator(
        data_directory=str(CLIF_DIR),
        filetype="parquet",
        timezone=TIMEZONE,
        output_directory=str(PATIENT_LEVEL_DIR),
    )

    print("=" * 60)
    print("PHASE A: COHORT IDENTIFICATION")
    print("=" * 60)
    plog.configure("01-A", total=15)
    (cohort_s3, cohort_rhee, cohort_rhee_clifpy,
     filter_s3, filter_rhee, filter_rhee_clifpy) = build_cohort(CLIF_DIR, co)

    print(f"\nSepsis-3 cohort:    {len(cohort_s3):,} patients  "
          f"(mortality {cohort_s3['hospital_death'].mean():.1%})")
    print(f"Rhee cohort:        {len(cohort_rhee):,} patients  "
          f"(mortality {cohort_rhee['hospital_death'].mean():.1%})")
    print(f"Rhee-clifpy cohort: {len(cohort_rhee_clifpy):,} patients  "
          f"(mortality {cohort_rhee_clifpy['hospital_death'].mean():.1%})")

    print("\n" + "=" * 60)
    print("PHASE B: FEATURE EXTRACTION (union of all three cohorts)")
    print("=" * 60)
    plog.configure("01-B", total=18)

    # Union cohort for features: one row per stay_id (prefer Sepsis-3 row where duplicated)
    union_cohort = (pd.concat([cohort_s3, cohort_rhee, cohort_rhee_clifpy])
                    .drop_duplicates(subset=["stay_id"])
                    .reset_index(drop=True))

    features, meds_converted = build_features(union_cohort, co, CLIF_DIR)

    # Verify the invariant NE > 0 at t=0 (t=0 IS the first NE administration) and
    # attribute any violation to its cause.  Affected patients are NOT excluded —
    # they are genuine NE patients whose first hourly mean is a plumbing artifact.
    plog.configure("01-C", total=3)
    plog.checkpoint("Verifying NE > 0 at t=0")
    ne_zero_diag = diagnose_ne_zero_at_t0(features, union_cohort, meds_converted, CLIF_DIR)
    ne_zero_diag.to_csv(PATIENT_LEVEL_DIR / "ne_zero_at_t0_diagnostic.csv", index=False)

    ne_at_t0 = features[features["time_hour"] == 0].set_index("stay_id")["norepinephrine"]
    no_ne_ids = set(ne_at_t0[ne_at_t0 == 0].index)
    if no_ne_ids:
        n_s3  = int(cohort_s3["stay_id"].isin(no_ne_ids).sum())
        n_rh  = int(cohort_rhee["stay_id"].isin(no_ne_ids).sum())
        n_rc  = int(cohort_rhee_clifpy["stay_id"].isin(no_ne_ids).sum())
        print(
            f"  Affected per cohort — Sepsis-3: {n_s3}, Rhee: {n_rh}, "
            f"Rhee-clifpy: {n_rc} (all retained)."
        )

    # Update "Final" rows to reflect post-validation counts, then write CSVs
    # (must happen after NE=0 validation so the counts match the saved parquet files)
    for fl, label, cohort in [
        (filter_s3,          "Final Sepsis-3 cohort",    cohort_s3),
        (filter_rhee,        "Final Rhee cohort",        cohort_rhee),
        (filter_rhee_clifpy, "Final Rhee-clifpy cohort", cohort_rhee_clifpy),
    ]:
        for row in fl:
            if row["step"].startswith(label):
                row["n_hospitalizations"] = len(cohort)
                break

    pd.DataFrame(filter_s3).to_csv(
        PATIENT_LEVEL_DIR / "cohort_filter_counts_sepsis3.csv", index=False
    )
    pd.DataFrame(filter_rhee).to_csv(
        PATIENT_LEVEL_DIR / "cohort_filter_counts_rhee.csv", index=False
    )
    pd.DataFrame(filter_rhee_clifpy).to_csv(
        PATIENT_LEVEL_DIR / "cohort_filter_counts_rhee_clifpy.csv", index=False
    )
    plog.checkpoint("Saved the filter-count CSVs")

    print(f"\nFeatures: {len(features):,} rows | "
          f"{features['stay_id'].nunique():,} patients")

    # Save — select only the standard schema columns that exist
    def _save_cohort(df, path):
        cols = [c for c in _COHORT_COLS if c in df.columns]
        df[cols].to_parquet(path, index=False)

    plog.checkpoint("Writing cohort and feature parquet files")
    _save_cohort(cohort_s3,          PATIENT_LEVEL_DIR / "cohort_sepsis3.parquet")
    _save_cohort(cohort_rhee,        PATIENT_LEVEL_DIR / "cohort_rhee.parquet")
    _save_cohort(cohort_rhee_clifpy, PATIENT_LEVEL_DIR / "cohort_rhee_clifpy.parquet")
    features.to_parquet(PATIENT_LEVEL_DIR / "features.parquet", index=False)

    print(f"\nOutputs written to {PATIENT_LEVEL_DIR}/")
    print("  cohort_sepsis3.parquet")
    print("  cohort_rhee.parquet")
    print("  cohort_rhee_clifpy.parquet")
    print("  features.parquet  (union — filter to cohort IDs in downstream scripts)")
    print("  ne_zero_at_t0_diagnostic.csv")
    plog.finish(f"extract complete for {SITE_NAME}")


if __name__ == "__main__":
    main()
