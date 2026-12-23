# config.example.py
#
# Copy this file to config/config.py and fill in your site's paths.
# The analysis scripts automatically load config/config.py at startup.
#
# Only CLIF_DIR, OUTPUT_ROOT and LOCAL_TIMEZONE need to change per site.
# All other values reflect the OVISS inclusion criteria and
# should remain at their defaults unless your protocol differs.

from pathlib import Path

# --- Required: set these for your site ---

# Short identifier for your site — used in the per-site output folder names
# (e.g. output/patient_level_data_UCMC/, output/upload_to_box_UCMC/)
SITE_NAME = "UCMC"

# Root directory containing all CLIF 2.1.0 parquet files
CLIF_DIR = Path("/path/to/your/clif/2.1.0")
# e.g. Windows: Path(r"C:\data\clif\2.1.0")

# Root directory for all generated outputs. The scripts create two subfolders
# under <OUTPUT_ROOT>/output/ automatically:
#   patient_level_data_<SITE_NAME>/  — PHI intermediate (cohort/features); NEVER shared
#   upload_to_box_<SITE_NAME>/       — aggregate CSVs + plots; share these for federation
OUTPUT_ROOT = Path("/path/to/your/project")
# e.g. Windows: Path(r"C:\projects\epi-of-vaso")

# Your site's IANA time zone (e.g. "America/New_York", "America/Los_Angeles").
# Used only to report clock-hour outputs (hour of day at vasopressin start) in
# local time; all other times stay UTC. Required by 04_epi_analysis.py.
LOCAL_TIMEZONE = None   # REQUIRED, e.g. "America/Chicago"

# --- Optional: adjust only if your protocol differs ---

TIMEZONE = "UTC"          # Must stay "UTC" (01 stops otherwise); use LOCAL_TIMEZONE for local clock hours
TRAJECTORY_HOURS = 120    # Max hours of trajectory per patient
NE_WINDOW_HOURS = 24      # NE start (t=0) must fall within ±this many hours of
                          #   the infection anchor (abx/blood-culture event)
MIN_NE_RECORDS = 2        # Min NE administration records required
SOFA_THRESHOLD = 2.0      # Retained for compatibility; NOT an inclusion criterion
LACTATE_THRESHOLD = 2.0   # Min lactate (mmol/L); Sepsis-3 requires >, Rhee >=
MAP_THRESHOLD = 65.0      # MAP threshold (mmHg) for vasopressor indication

# --- Main-analysis year window -------------------------------------------------
# Calendar years (year of the NE start, t=0) that enter the MAIN analysis. The extract
# scripts (01 / 01b) still read and keep EVERY year available; the restriction is applied
# downstream by code/year_window.py, which 02 / 04 / 05 / 08 / 13 all call. That is what
# lets 10_supplement_year_trends.py plot the full record (vasopressin use, NEE in the hour
# before initiation, and time to initiation, by year) as a secular-trend supplement while
# the main results cover only this window.
#
# Set either bound to None for an open end; set both to None to use all years.
ANALYSIS_YEAR_MIN = 2019
ANALYSIS_YEAR_MAX = 2025

# Medication categories — must match your site's CLIF med_category values exactly
STEROID_CATEGORIES = [
    "hydrocortisone", "dexamethasone", "methylprednisolone",
    "fludrocortisone", "prednisolone", "prednisone",
]
VASOPRESSOR_CATEGORIES = [
    "norepinephrine", "epinephrine", "phenylephrine",
    "vasopressin", "dopamine", "angiotensin",
]
