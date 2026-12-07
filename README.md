# Epidemiology of Vasopressin in Septic Shock

Federated multi-site analysis of vasopressin initiation patterns in ICU patients meeting septic shock criteria under three cohort definitions: Sepsis-3 (CMS), Rhee/CDC Adult Sepsis Event (hand-coded), and Rhee/CDC ASE (clifpy implementation).

## CLIF VERSION

2.1.0

## Objective

Characterize clinician vasopressin initiation behavior across sites — baseline characteristics, timing relative to shock onset, vasopressor combinations, and how much of the between-site variation in initiation rates is attributable to case-mix differences versus practice variation (federated ICC decomposition). The project supports federated execution: each site runs extraction and summary scripts locally and shares only aggregate outputs.

Feature-threshold decision-rule identification, optimal-threshold testing, and subphenotype/subgroup analysis (formerly part of this repo, before its own renumbering) have moved to the sibling **CLIF-OPT-VASO** repo, which shares this repo's extraction scripts (01/01b) as a starting point.

## Software prerequisites

Install both before running anything. **R is not optional** — step 05's primary model is fitted
in R, and without it your site silently falls back to a reduced model and cannot contribute to
the variance-decomposition analysis.

### Python ≥ 3.10

Managed by [uv](https://docs.astral.sh/uv/); `uv sync` reads `requires-python` from
`pyproject.toml` and provisions a suitable interpreter, so no manual Python install is needed.
Validated on 3.10 and 3.13. Not using uv? Create a 3.10+ environment and install from
`pyproject.toml` yourself — but `uv.lock` pins exact, reproducible versions, so prefer `uv sync`.

### R ≥ 4.0 with `lme4`

Step 05 fits the site model as a cloglog **mixed** model (random intercepts for ICU unit and
hospital) via `lme4::glmer`, called from `code/glmm_cloglog.py` through `code/fit_glmer.R`.
There is no Python equivalent — statsmodels has no binomial GLMM that supports a cloglog link
with identified variance components (see [`code/README.md`](code/README.md) §"The site GLMM").

Install R:

| Platform | |
|---|---|
| **Windows** | https://cran.r-project.org/bin/windows/base/ — no PATH changes needed; `lme4` installs as a prebuilt binary |
| **macOS** | https://cran.r-project.org/bin/macosx/ (or `brew install r`) |
| **Linux** | `sudo apt install r-base` (Debian/Ubuntu), `sudo dnf install R` (Fedora/RHEL), or https://posit.co/download/r/ |

Then install the package, from R / RStudio or the command line:

```r
install.packages("lme4", repos = "https://cloud.r-project.org")
```

On Linux, `lme4` compiles from source and needs a toolchain first
(`sudo apt install build-essential libxml2-dev`). Windows and macOS use prebuilt binaries.

Verify that **the pipeline itself** can find it — this uses the same search the scripts do, so
it is the check that matters:

```bash
uv run python -c "import sys; sys.path.insert(0,'code'); import glmm_cloglog as g; print(g.find_rscript() or 'NOT FOUND')"
```

It should print the path to an `Rscript`. (A bare `Rscript -e 'library(lme4)'` only works if R
is on your PATH, which it often is not on Windows — that failing does **not** mean the pipeline
cannot find R.)

**R does not need to be on your PATH.** The pipeline also checks `RSCRIPT_PATH`, `R_HOME`, the
Windows registry, and the standard install roots on each platform
(`C:\Program Files\R\R-*`, `/Library/Frameworks/R.framework`, `/opt/homebrew/bin`,
`/usr/lib/R/bin`, `/opt/R/*`). If your R lives somewhere unusual, point at it explicitly:

```bash
export RSCRIPT_PATH=/your/path/to/Rscript     # Windows: set RSCRIPT_PATH=C:\path\to\Rscript.exe
```

**If step 05 prints `GLMM SKIPPED`, stop and tell the coordinating site before sharing your
upload folder** — that run is missing the primary model. A successful fit prints
`[glmm] lme4: location_name=<n>, ...` followed by `tau2[...] ICC=... MHR=...` per grouping factor.

## Required CLIF tables and fields

The following tables are required:

1. **patient**: `patient_id`, `race_category`, `ethnicity_category`, `sex_category`
2. **hospitalization**: `patient_id`, `hospitalization_id`, `admission_dttm`, `discharge_dttm`, `age_at_admission`
3. **vitals**: `hospitalization_id`, `recorded_dttm`, `vital_category`, `vital_value`
   - `vital_category` = `'map'`
4. **labs**: `hospitalization_id`, `lab_result_dttm`, `lab_category`, `lab_value`
   - `lab_category` = `'lactate'`, `'creatinine'`, `'bun'`
5. **medication_admin_continuous**: `hospitalization_id`, `admin_dttm`, `med_name`, `med_category`, `med_dose`, `med_dose_unit`
   - `med_category` = `'norepinephrine'`, `'vasopressin'`, `'epinephrine'`, `'phenylephrine'`, `'dopamine'`, `'angiotensin'`, `'hydrocortisone'`, `'dexamethasone'`, `'methylprednisolone'`
6. **respiratory_support**: `hospitalization_id`, `recorded_dttm`, `device_category`
7. **patient_assessments** (SOFA): `hospitalization_id`, `recorded_dttm`, `numerical_value`

The [clifpy](https://common-longitudinal-icu-data-format.github.io/clifpy/) package is used for SOFA score computation and outlier handling.

## Cohort identification

All three cohorts share the same t=0 anchor: the **first norepinephrine administration** (≥`MIN_NE_RECORDS` = 2 NE records in `medication_admin_continuous`).

Each definition first identifies an **infection anchor** from antibiotics and blood cultures, then requires **t=0 to fall within ±`NE_WINDOW_HOURS` (24 h) of that anchor**. The window is two-sided and inclusive: NE may start before or after the infection event. When a patient has several qualifying infection anchors, candidates are restricted to those inside the window and the earliest remaining one is kept — so a patient qualifies on *any* in-window anchor, not only the earliest overall.

| Cohort | Key criteria |
|--------|-------------|
| **sepsis3** | CMS qualifying IV abx + blood culture within 24 h of each other (anchor = earlier of the pair); NE start within ±24 h of the anchor; lactate > 2 mmol/L within ±24 h of the anchor |
| **rhee** | Blood culture within ±24 h of NE start (anchor = earliest in-window culture); first qualifying IV abx within 2 calendar days of the culture; ≥4 consecutive qualifying antibiotic calendar days (≤1-day gap) or course ends ≤1 day before discharge/death; lactate ≥ 2 mmol/L within ±24 h of NE start |
| **rhee_clifpy** | clifpy `compute_ase` (include_lactate=True, apply_rit=True); ASE episode's blood culture within ±24 h of NE start; lactate ≥ 2 is one of six optional organ-dysfunction criteria rather than a hard filter |

**Shared exclusion:** patients whose ADT `location_category` at t=0 is an OR / procedure room / PACU are dropped from all three cohorts.

**Not exclusions** (both are retained and flagged, so they can be analysed rather than silently dropped):

- **Vasopressin before NE.** `vaso_before_traj` = 1 if vasopressin was given in the 24 h immediately before t=0; `vaso_before_ne` = 1 for any lead time; `vaso_to_ne_hours` gives the lead time in hours (positive = vasopressin first). Reported as `NOTE:` rows in the filter-count CSVs and as the `drug=NE, direction=after` rows of `vaso_timing_summary.csv`.
- **NE = 0 at t=0.** Since t=0 *is* the first NE administration, NE should never be 0 there; any violation is a plumbing artifact, not a clinical finding. `01_clif_extract.py` verifies the invariant and attributes each violation to a cause in `ne_zero_at_t0_diagnostic.csv` (`zero_dose_at_t0` — EHR zero-rate start marker; `dose_null_at_t0`; `unit_conversion_failed`; `anchor_record_missing`; `unexplained` — a genuine bug in the interval logic, which should be zero). Affected patients stay in every cohort.

**Trajectory:** from t=0 to the earliest of death, ICU discharge, or a 120-hour cap (`traj_end_reason` records which), sampled hourly.

## Detailed instructions for running the project

### 1. Configure `config/config.py`

```bash
cp config/config.example.py config/config.py
# Edit config/config.py: set CLIF_DIR and OUTPUT_ROOT for your site
```

The scripts create per-site subfolders under `<OUTPUT_ROOT>/output/` automatically. See [`config/README.md`](config/README.md) for details.

### 2. Set up the environment

```bash
uv sync
# Confirm the pipeline can find R + lme4 (required by step 05):
uv run python -c "import sys; sys.path.insert(0,'code'); import glmm_cloglog as g; print(g.find_rscript() or 'NOT FOUND')"
```

The second command must print a path, not `NOT FOUND`. See
[Software prerequisites](#software-prerequisites) above if either fails.

### Running the steps

Run the steps below one at a time, in order (01 -> 02 -> 04 -> 05), for the `SITE_NAME` in
your `config/config.py`, repeating each cohort-specific step for all three cohorts.

Every step prints timed checkpoints, so a long run says where it is and a failure says which
stage it died in:

```
[CHK 04 | 14/26 | +00:02:46] Analysis 2D_pressor_summary: pressor count, dose, ...
[CHK 04 | 14/26 done 4m27s] Analysis 2D_pressor_summary: pressor count, dose, ...
```

`CHK <step>` is greppable, `14/26` is the position in that script's checkpoint list, and
`+00:02:46` is wall time since the script started. The `done` line appears when the next stage
begins, and only for stages that took over a second, so a slow stage is named next to its own
duration. Capture the console output (`> run.log 2>&1`) and send it along if a step fails.

### 3. Extract cohort data (step 01)

```bash
uv run python code/01_clif_extract.py
```

Writes `cohort_sepsis3.parquet`, `cohort_rhee.parquet`, `cohort_rhee_clifpy.parquet`,
`features.parquet`, three `cohort_filter_counts_<cohort>.csv` files, and
`ne_zero_at_t0_diagnostic.csv` to `output/patient_level_data_<SITE>/`.
**These never leave the site.** The required CLIF tables are checked before any work starts,
so a wrong `CLIF_DIR` fails in the first second rather than mid-extract.

This step is the slow one (tens of minutes). It deliberately keeps **every** calendar year; the
main-analysis year window is applied by the later steps, so changing the window never requires
re-extracting.

### 4. Run the federated summary (step 02)

```bash
uv run python code/02_site_summary.py
```

Writes the aggregate tables — filter counts, split counts, Table 1, features at initiation
(overall / by ICU type / by hospital), `cohort_tables.json` (Tables 1-3) and the all-years
`secular_trend_by_year.csv` supplement — to `output/upload_to_box_<SITE>/<cohort>/`.
Repeat with `--cohort rhee` and `--cohort rhee_clifpy`.

### 5. Run the epidemiological analysis (step 04)

```bash
uv run python code/04_epi_analysis.py
```

Writes aggregate CSVs to `output/upload_to_box_<SITE>/<cohort>/epi_analysis/` and figures to
`output/upload_to_box_<SITE>/<cohort>/plots/`.

### 6. Run the site variation analysis (step 05)

```bash
uv run python code/05_site_variation_analysis.py --cohort both --model both
```

Fits the site discrete-time hazard model (cloglog GLM, plus a cloglog GLMM with ICU-unit and
hospital random intercepts where `lme4` is available) to decompose between-site variation in
vasopressin initiation into patient case-mix, ward, hospital and site-level components.

Writes `output/upload_to_box_<SITE>/<cohort>/models/<arm>/site_variation_packet_<cohort>_<SITE>.json`,
where `<arm>` is `base` or `lactate`. The coordinating site reads the packet from that path only.

### 7. Share your upload folder

**Share only `output/upload_to_box_<SITE>/`** with the coordinating site. This folder contains no
patient-level data.

### 8. (Coordinating site) Caterpillar plots of between-group variation

```bash
uv run python code/14_caterpillar_variation.py --cohort sepsis3 --model lactate
```

Draws risk-adjusted P(vasopressin within 4 h) for the reference patient as a ranked
dot-and-whisker plot at three nesting levels — **ICU unit**, **hospital** and **health
system** — from the shrunken random intercepts each site's packet already carries. Refits
nothing and reads no patient-level data.

Needs packets written by a version of 05 that exports `per_site_random_effects`; a site
that has not re-run contributes to the health-system panel only, and the script says so.

See [`code/README.md`](code/README.md) for full script documentation.

## Output structure

```
output/
  patient_level_data_<SITE>/         # PHI intermediate — NEVER share
    cohort_sepsis3.parquet
    cohort_rhee.parquet
    cohort_rhee_clifpy.parquet
    cohort_filter_counts_sepsis3.csv
    cohort_filter_counts_rhee.csv
    cohort_filter_counts_rhee_clifpy.csv
    ne_zero_at_t0_diagnostic.csv       # NE>0 at t=0 invariant audit
    features.parquet
  upload_to_box_<SITE>/              # Aggregate results — SHARE THIS FOLDER
    <cohort>/                         # sepsis3/ or rhee/ or rhee_clifpy/
                                      #   (+ <cohort>_allyears/ under --window all)
      cohort_filter_counts_<cohort>.csv   ← 02_site_summary.py
      split_counts.csv                    ← 02_site_summary.py
      baseline_table1.csv                 ← 02_site_summary.py
      feature_at_initiation.csv           ← 02_site_summary.py
      feature_at_initiation_by_icu.csv            ← 02_site_summary.py
      feature_at_initiation_by_hospital.csv       ← 02_site_summary.py
      feature_at_initiation_by_hospital_type.csv  ← 02_site_summary.py
      feature_at_initiation_by_location_name.csv  ← 02_site_summary.py
      initiation_profile_by_icu.csv       ← 02_site_summary.py
      cohort_tables.json                  ← 02_site_summary.py (Tables 1-3)
      secular_trend_by_year.csv           ← 02_site_summary.py (ALL years, supplement)
      README.md                           ← 02_site_summary.py (privacy manifest)
      epi_analysis/                       ← 04_epi_analysis.py (aggregate CSVs)
        km_cif_by_nee_bin.csv
        km_survival_by_nee_bin.csv
        km_survival_ever_never_vaso.csv
        nee_proportion_on_vaso.csv
        nee_vaso_state_hours.csv
        feature_dist_nee_vaso.csv
        tod_init_features_binned.csv
        tod_init_features_lowess.csv
        time_to_vaso_hist.csv
        wait_time_histograms.csv
        init_features_by_quartile.csv
        init_features_by_nee_bin.csv
        vasopressor_combinations.csv
        vaso_timing_summary.csv
        timing_infection_hist.csv
        never_vaso_mortality.csv
        dose_contribution_by_hour.csv / _by_nee_bin.csv
        pressor_*.csv                     # counts, combinations, enrichment, strategy, PSM
        log_nee_at_init_lm.csv / _std.csv
      plots/                              ← 04_epi_analysis.py (<site>_analysis*.png)
      models/<arm>/                       ← 05_site_variation_analysis.py (base | lactate)
        site_variation_packet_<cohort>_<SITE>.json
        coefficient_table_<cohort>_<SITE>.csv
        ward_intercepts_<cohort>_<SITE>.csv
        glmm_variance_components_<cohort>_<SITE>.csv
        glmm_random_effects_<cohort>_<SITE>.csv     # per-ICU-unit / per-hospital shrunken
                                                    # intercepts + crude counts, for the
                                                    # caterpillar plots (step 14)
        plots/
        diagnostics/                      # local model inspection; not read downstream
```

Threshold/rule-optimality outputs (`<cohort>/threshold/`, `global_rules_<cohort>.json`, etc.) are produced by the sibling **CLIF-OPT-VASO** repo's pipeline instead.

## Directory structure

```
.
├── code/                              # All analysis scripts
│   ├── 01_clif_extract.py             # CLIF 2.1 cohort + hourly features (per CLIF site)
│   ├── 01b_mimic_extract.py           # Same for MIMIC-CLIF (MIMIC only)
│   ├── 02_site_summary.py             # Federated aggregate summary (per site, per cohort)
│   ├── 04_epi_analysis.py             # Epidemiological characterization (per site)
│   ├── 05_site_variation_analysis.py  # Site hazard GLM / GLMM (per site, per model arm)
│   ├── 07_multisite_epi_plots.py      # Multi-site epi figures (coordinating site)
│   ├── 08_cross_site_variation_analysis.py  # Pooled GLM + DL meta-analysis (coordinating site)
│   ├── 09_cohort_descriptives.py      # Patient flow, combinations, ICU profile (coordinating)
│   ├── 10_supplement_year_trends.py   # Secular-trend supplement (coordinating site)
│   ├── 11_manuscript_plots.py         # 500-DPI manuscript exports (coordinating site)
│   ├── 12_paper_figures_report.py     # The paper HTML report (coordinating site)
│   ├── 13_table2_visualization.py     # Table 2 as figures (coordinating site)
│   ├── 14_caterpillar_variation.py    # Caterpillar plots: ICU unit / hospital / health system (coordinating site)
│   ├── analysis_variants.py           # Window / model-arm names and paths (shared)
│   ├── year_window.py                 # Main-analysis year window (shared)
│   ├── pipeline_log.py                # Timed checkpoint output (shared)
│   ├── model_diagnostics.py           # Model diagnostics helper, used by 05
│   ├── glmm_cloglog.py + fit_glmer.R  # cloglog GLMM handoff to lme4, used by 05
│   ├── run_pipeline.py                # Legacy orchestrator — run the steps individually instead
│   ├── run_coordinating_pipeline.py   # Legacy orchestrator — run the steps individually instead
│   └── README.md
├── archive/code/                      # Superseded scripts (03, 06, old 07-14, ...)
├── config/                      # Configuration
│   ├── config.example.py        # Copy to config/config.py and fill in site paths
│   ├── config.py                # Site-specific config (gitignored)
│   └── README.md
├── output/                      # Generated outputs (gitignored)
├── pyproject.toml               # Dependencies and project metadata
└── uv.lock                      # Pinned, reproducible dependency versions
```

Feature-threshold/rule-optimality analysis and its own copy of the extraction
scripts live in the sibling **CLIF-OPT-VASO** repo.
