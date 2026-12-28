# code/ — analysis pipeline

Paper-only pipeline for the vasopressin epidemiology manuscript (Sepsis-3 main; Rhee and
Rhee-clifpy for sensitivity / supplement). Everything not on this list is in `../archive/`.

Run order: per-site steps at every site (`run_pipeline.py`), then the coordinating-site steps
(`run_coordinating_pipeline.py`) once the `output/upload_to_box_<SITE>/` folders have been collected.

## Reading the console log (`pipeline_log.py`)

Every per-site step (01 / 01b / 02 / 04 / 05) opens with a banner naming the site, cohort,
window, resolved input/output paths and library versions, verifies its inputs exist, and then
prints one timed checkpoint per stage:

```
[CHK 04 | 14/26 | +00:02:46] Analysis 2D_pressor_summary: pressor count, dose, ...
[CHK 04 | 14/26 done 4m27s] Analysis 2D_pressor_summary: pressor count, dose, ...
```

`CHK <step>` is the grep handle, `14/26` the position in that script's checkpoint list, and
`+00:02:46` wall time since the script started. The `done` line is emitted when the *next* stage
starts, and only for stages over `pipeline_log.DONE_THRESHOLD_S` (1 s), so every slow stage is
named beside its own duration without a line per trivial one. 05 restarts the counter per
(arm, cohort), and 01 runs three sequences (`01-A` cohort identification, `01-B` feature
extraction, `01-C` validation and save).

On an unhandled error the scripts print the last checkpoint reached after the traceback, which is
what locates a failure inside 04's flat top-level sequence. A missing required input fails in the
first second with the path it looked for, rather than mid-run. `PIPELINE_LOG_QUIET=1` silences
everything but failures.

**Ask a site to capture this log** (`... > run.log 2>&1`) — it is the only artifact that says
where a remote run stopped and what it was slow at.

## The two analysis variants (`analysis_variants.py`)

Everything below 01 is run once per **(window, model arm)** pair. Both axes are defined in one
place, `analysis_variants.py`, so the per-site and coordinating scripts cannot disagree about
where a variant lives.

| Axis | Values | What changes | Where it goes |
|---|---|---|---|
| **window** (`--window`) | `main` (default), `all` | Which calendar years are in the cohort | tags the **cohort directory**: `sepsis3/` vs `sepsis3_allyears/` |
| **model arm** (`--model`) | `base`, `lactate` (default) | Whether serum lactate is a covariate in the hazard model | nests **inside** it: `<cohort>/models/<arm>/` |

The window changes the cohort itself, so it has to separate every downstream output (tables, epi
figures and models alike) — hence a sibling cohort tree. The model arm changes only 05's fits and
what 08/12 build from them, so 01/02/04 are identical across arms and it nests one level deeper.
`main` is untagged, so the existing layout and every already-collected Box folder stay valid.

Build the full comparison with:

```
uv run python code/run_pipeline.py --windows main all --models base lactate
uv run python code/run_coordinating_pipeline.py --windows main all --models base lactate
```

Both default to `--windows main` and `--models base lactate`. 01 is run once either way: the
extract keeps every year and knows nothing about the model, so both windows read the same parquet.

**Re-run 05 everywhere before the next 08.** The packet moved from
`<cohort>/site_variation_packet_*.json` to `<cohort>/models/<arm>/site_variation_packet_*.json`,
and 08 only looks in the new location. Packets at the old path are ignored, not silently used.

Each packet now records the `model_arm`, `include_lactate`, `window` and year bounds it was fit
under, and 08 refuses to pool a packet whose arm or window does not match the run — so a
no-lactate site can never be averaged into a with-lactate estimate, and a 2019-2025 site can
never be averaged into an all-years one, whatever folder the file was copied into.

## The main-analysis year window

The main analysis covers **2019-2025 only** (`ANALYSIS_YEAR_MIN` / `ANALYSIS_YEAR_MAX` in
`config/config.py`). The extract steps (01 / 01b) deliberately keep **every** year they can see; the
restriction is applied downstream by `year_window.py`, which 02, 04, 05, 08 and 13 all call on the
cohort frame immediately after reading it. Set either bound to `None` for an open end, or both to
`None` to analyse all years.

Prefer `--window all` over editing the config bounds: it removes the restriction for that run
only, writes to the parallel `<cohort>_allyears` tree, and leaves the main-window outputs in
place so the two can be compared. Editing `ANALYSIS_YEAR_MIN/MAX` changes what `main` means and
overwrites the main tree.

Two consequences worth knowing:

* 02 appends a `Restricted to analysis years 2019-2025 (excluded N)` row to
  `cohort_filter_counts_<cohort>.csv`, so 09's patient flow diagram ends on the windowed N and still
  reconciles. Patients excluded by the window are **not** in Table 1/2/3, the 70/15/15 split, the
  epi figures, or any hazard model.
* Because the extract keeps all years, the excluded years are still **observable**: 02 writes
  `secular_trend_by_year.csv` from the unwindowed frames, and step 10 turns it into the secular-trend
  supplement. Changing the window therefore does not require re-running 01 — only 02 onward.

Year comes from the cohort's `anchor_year_group` (the year of the NE start, t=0). At CLIF sites that
is a single calendar year; in MIMIC it is a de-identified 3-year band, which is kept whenever **any**
of its years falls in the window (the same overlap rule 01b uses for `MIMIC-anchoryears`).

## Per-site (federated; patient-level data never leaves the site)

`uv run python code/run_pipeline.py` runs these in order for `MIMIC-all`, `MIMIC-anchoryears`, `UCMC`, `NU`
(`--sites ...`, `--steps ...`, `--windows ...`, `--models ...`, `--dry-run`). It rewrites
`config/config.py` per CLIF site and restores it afterwards. 01 runs once per site; 02/04/05 run
once per window, and 05 once per window per model arm.

| Step | Script | What it does |
|---|---|---|
| 01 | `01_clif_extract.py` | Cohorts (Sepsis-3, Rhee, Rhee-clifpy) + hourly features from CLIF tables |
| 01b | `01b_mimic_extract.py` | Same for MIMIC. Extracts all years once and writes two sites: `MIMIC-all` and `MIMIC-anchoryears` (2017–2019, 2020–2022) |
| 02 | `02_site_summary.py` | Aggregate-only Table 1, by-vaso-status table, features at initiation (overall / by ICU / by hospital), split counts, filter counts, and `cohort_tables.json` (Tables 1–3 incl. Mann-Whitney U for van Elteren pooling), plus `secular_trend_by_year.csv` — the one output computed over **all** years (see the year-window section) |
| 04 | `04_epi_analysis.py` | KM / CIF by NEE bin, dose contribution per drug, pressor counts, pressor strategy (counts, enrichment, survival, PSM), vasopressor combinations and timing. Aggregate CSVs in `<cohort>/epi_analysis/`, figures in `<cohort>/plots/` |
| 05 | `05_site_variation_analysis.py` | The site GLM / GLMM (below) in each model arm, ICU-type effective intercepts, reference-patient P(vaso) plots, model diagnostics, location-transition heatmaps. Writes `models/<arm>/site_variation_packet_<cohort>_<SITE>.json` |
| 06 | `06_check_upload.py` | Run last, by hand (not in `run_pipeline.py`). Fails on a missing file 07–14 read, a missing model packet, no year window, an all-zero / all-blank feature, or a count from 1 to 10; prints cohort N next to model N; writes `upload_check.log` and `upload_manifest.json` to the upload folder. `--upload-dir` re-checks received files without writing |

Steps 01–05 are site-specific: no pooling happens before the coordinating scripts.

### Vasoactive dose units and NEE (01 / 01b)

NEE is only as good as the dose units underneath it, and three separate defects used to inflate it (see the
CHANGELOG entry for the evidence and the before/after numbers):

* `add_nee()` now takes the **mean within a drug** for the hour and then **sums across drugs**. It used to sum
  straight over `(stay_id, time_hour)`, which also added together every separate admin record of the same drug
  inside the hour — so a site that re-charts a running infusion several times an hour got an NEE multiplied by
  that record count.
* `repair_vasoactive_dose_units()` corrects **weight-indexed unit labels that cannot be right**, before
  conversion. A minority `mcg/kg/min` label at a site that otherwise charts `mcg/min`, carrying `mcg/min`
  magnitudes, is relabelled wholesale; stray impossible records are relabelled even inside a unit that is
  dominant and correct. Doses are never changed and rows are never dropped, and a site whose units are
  consistent (UCMC: 789k norepinephrine `mcg/kg/min` records, median 0.10) is left untouched.
* `drop_implausible_converted_doses()` nulls converted doses above `_CONVERTED_DOSE_CEILING` — values that are
  impossible in any unit. The row is kept, and cohort entry keys off the NE admin timestamps only, so this
  cannot change cohort membership.

If a site's console output reports relabelled units or dropped doses, that is expected on data with these
issues; the counts are printed per drug so they can be checked against the site's charting practice.

### The site GLM (05)

```
base arm      (--model base)
cloglog(P(vaso_start)) ~ intercept + age_c + p_f_ratio_c + device_category (reference: Room Air)
        + creatinine_c + rrt + platelet_c + bilirubin_c + gcs_c + ICU type
        + rcs(NEE, 4)

lactate arm   (--model lactate, the default)
                       ... the same, + lactate_c
```

**The two arms differ by one term.** `_set_model_arm()` in 05 rebinds the covariate lists
(`_CONT_COLS`, the LOCF columns) and the variance-attribution groups together, so an arm can
never be half-applied: a run with no lactate term also has no "Lactate" variance bar, rather
than a spurious 0% one. The arms are fit in separate passes (arm is the outer loop in `main()`)
and the statsmodels fit cache is keyed by arm and cleared on every switch, so one arm's design
matrix cannot be reused by the other.

Why lactate is an arm rather than simply always in: it is a **cohort-defining** variable for
both Sepsis-3 and Rhee, which require lactate >= 2 mmol/L at entry, so its lower tail is
truncated by construction and conditioning on it is not a free choice. Keeping both fits lets
the paper show what the covariate does instead of asserting it. Note also that `REF_LACTATE`
(4.5 mmol/L) is currently **UCMC-only**, unlike the other `REF_*` values — re-derive it as the
initiator-weighted cross-site median before reporting a number from the lactate arm.

**No hours-since-initiation term.** `rcs(time, 4)` is out of the model (`INCLUDE_TIME_SPLINE = False`
in 05, which 08 reads for the pooled GLM and the figure grids): the baseline hourly hazard is constant
over time on NE, making the fit the grouped-time analogue of an exponential rather than a Cox model.
Rows are still patient-hours and the risk set still shrinks over time. With the flag off, 05 skips
`approach2_time_varying` / `approach2_time_by_ward`, 08 skips `p_vaso_vs_time` and draws
`p_vaso_vs_nee` as one panel, and `p_vaso_reference_<cohort>.csv` has a single t column.

Person-hours; continuous covariates z-scored with the site's own mean/SD. The link is **complementary
log-log**, not logit: the outcome is a discrete-time hazard, so cloglog makes this the grouped-time analogue
of a Cox proportional-hazards model, `exp(beta)` is a **hazard ratio**, and the coefficients do not depend on
the width of the hourly interval. Latent-scale quantities (ICC, variance attribution) use the cloglog residual
variance pi^2/6 instead of pi^2/3, and between-group spread is reported as a median hazard ratio (MHR). The
link lives in one place: `new_family()` / `inv_link()` / `RESID_VAR` in `05_site_variation_analysis.py`, which
08 imports.

cloglog is much less forgiving numerically than logit, because eta enters the likelihood through
`exp(exp(eta))` and statsmodels' IRLS has no line search: one overshooting step lands in the overflow region
and the fit returns `|beta| ~ 1e14` with a NaN log-likelihood (this happens at NU and MIMIC-all; UCMC / RUSH /
MIMIC-anchoryears are fine under plain IRLS). `fit_cloglog()` handles it by fitting **Newton on the
QR-orthonormalized design** first — fit on `Q` where `X = Q R`, then map back with `beta = R^-1 b`, a pure
reparameterization — with plain IRLS, warm-started IRLS and lbfgs as fallbacks. Each candidate has to be
converged, finite, outside the overflow region and *stationary* by a scale-free relative-gradient test
(`max |score_j| x se_j < 1e-4`), because lbfgs will otherwise report success without having moved off its
starting values. The chosen route is printed whenever it is not the first. 08 skips a packet whose model did
not converge, or that was fit with a different link, instead of pooling it.

Standard errors always come from the expected (Fisher) information at the optimum, `(X' W X)^-1` via
`fisher_cov()`, which is the usual GLM convention and what IRLS reports. The generic Newton path would
otherwise hand back an observed-information covariance -- cloglog is non-canonical, so the two differ by ~0.3%
here -- and a site's confidence intervals and DL pooling weight should not depend on which route converged.

Note for interpreting the coefficient tables: `_rcs_basis()` uses the Harrell basis without the
`/(k_max - k_min)^2` normalization, so the NEE spline coefficients are ~1e3 at every site, as large offsetting
values on near-collinear columns. That is true of the logit fits too; the individual `rcs_nee_*` coefficients
are not interpretable on their own, only the fitted curve is. ICU types with <30 patients are
absorbed into the reference (MICU when present). If a site has no Room Air hours (MIMIC), the reference device
falls back to the lowest-support device with enough patients (stored as `device_ref`); rare or separating device
categories are merged into "Other". NEE spline knots fall back to the positive-NEE distribution when percentile
knots collide (more than 35% of hours have NEE = 0). No hospital term, and no time term.

### The site GLMM (05) — the primary model

05 fits the same fixed effects as a **cloglog GLMM** with random intercepts for ICU unit
(`location_name`) and hospital (`hospital_id`), via `glmm_cloglog.py` -> `fit_glmer.R` ->
`lme4::glmer`. **This is the primary model: it is what the paper's figures and tables report.**
Where it converges, 05 promotes its coefficients, covariance and `col_names` into
`per_site_model` (keeping the GLM's knots, z-scoring and category sets, which define the design),
so everything downstream — the reference-patient curves, the ICU-type effective intercepts, the
coefficient table, the covariate variance shares and the packet 08 reads — comes from the GLMM
without any change to the plotting code. `per_site_model["model_type"]` is `"glmm"` or `"glm"`,
and the fixed-effects-only fit is kept alongside as `per_site_model_glm` for comparison.

The random-intercept variances are *not* expressible as `Var(X_g b_g)`, so
`compute_covariate_variance_explained` adds them to the decomposition directly, as the
`re_sigma2` field; 08 renders them as the "ICU unit" and "Hospital" bars of the variance
attribution figure, between ICU type and Site.

**Structural zero vs. unmeasured.** A grouping factor observed at exactly one level has no
between-group variance *by construction* — a single-hospital health system has no
between-hospital variation to find — so `fit_glmer.R` reports it back as a skipped factor with
`n_levels = 1` and `glmm_cloglog` records it as a variance component with `tau2 = 0` and
`structural_zero = True`. A factor whose column is absent is merely unmeasured and is left out
entirely. The distinction matters for the pooled bar: without it, a patient-weighted average of
the "Hospital" share silently runs over only the multi-hospital sites. 08 additionally records
`n_sites` per component and prints a note on the figure naming any component it could not average
over every pooled site.

**Where it cannot be fit**, the GLM remains the primary model for that site and `model_type`
records it; 08 prints the per-site model types and warns when a run mixes the two. Model diagnostics (residuals,
leverage, influence) still run on the cached statsmodels GLM fit, which lme4 does not expose
through the JSON handoff.

The fixed-effect design matrix is built in Python by `_build_design_matrix()` and handed to R as
columns `v0..vN`, so the GLMM cannot drift from the GLM (same z-scoring, spline basis, dummy
coding, reference levels and ICU-type absorption). R supplies only the random-effects machinery.

**Why R.** statsmodels has no usable binomial GLMM here. `BinomialBayesMixedGLM.fit_vb` hardcodes
logit (its ELBO is `-log(1 + exp(eta))`), so cloglog and the hazard-ratio reading are unavailable,
and it returns a diagonal-only covariance. `.fit_map` keeps any link and returns a full covariance,
but maximises the *joint* posterior over (fixed effects, variance components, random effects)
without integrating the random effects out — degenerate for variance components: the objective
gains `k_vc*v - 0.5*v^2/vcp_p^2` as `log(sd) -> -v`, so it stops at `v = (number of levels)` and
tau^2 collapses to 0 from any start (`log_sd` = -32.000 at UCMC with 32 units, -13.000 at
MIMIC-anchoryears with 13). lme4 maximises the marginal likelihood, so tau^2 is identified.

Degrades gracefully: with no R/lme4, or no grouping factor reaching 5 levels, `per_site_glmm` is
`None` and 05 falls back to the GLM as above. Every site records `location_name` (UCMC 32, NU 96,
RUSH 17, MIMIC 13 levels entering the fit), but **every site except NU has a single `hospital_id`,
so NU is the only site that can carry both variance components** — the rest report hospital as a
structural zero.

`nAGQ=0` (penalized IRLS) is the default for tractability — `nAGQ=1` (Laplace) took 306 s on
MIMIC-anchoryears and did not finish in 25 min on NU. nAGQ=0 can understate variance components, so
re-fit a single site with `nagq=1` before reporting a number. lme4 cannot do `nAGQ>1` with more than
one grouping factor.

Checked once, at UCMC / sepsis3 / lactate, where nAGQ=0 returned a boundary `tau2(location_name)`
of 4.1e-14 with `singular = TRUE`: the nAGQ=1 refit (63.8 s, one grouping factor) returned exactly
0.0 and the same all-zero BLUPs. **At that site the boundary zero is real, not an nAGQ=0 artifact** —
and it is site-specific, since NU, RUSH and MIMIC all return non-zero unit variance at nAGQ=0.

**Per-level conditional modes (BLUPs).** `fit_glmer.R` also returns `ranef(m, condVar = TRUE)`:
each ICU unit's / hospital's shrunken deviation from the fixed-effect intercept and its conditional
SD. glmer computes these while fitting, so this costs nothing extra; before they were discarded when
R exited, which is why the pipeline could report `tau^2` but never each group's own position. They
are what 14's caterpillar plots draw. If `condVar` fails the fit is kept and `random_effects` is
simply absent, so every other consumer is unaffected.

Each level also ships its UNADJUSTED counts — `n_patients`, `n_initiators`, and
`n_initiators_le4h` (`CRUDE_HORIZON_HOURS` in `glmm_cloglog.py`) — so the crude rate and the
Seymour-style unadjusted range can be formed downstream without patient-level data.

`MIN_RE_LEVEL_N_PATIENTS` (05, default **10**) is the disclosure floor on the shared per-level rows:
a level below it still contributes to the fit and to `tau^2`, but its own row is withheld and
`n_levels_suppressed` records how many went. It is deliberately lower than `MIN_ICU_N_PATIENTS` /
`MIN_HOSPITAL_N_PATIENTS` (30), which govern whether a group gets its own *fixed*-effect estimate
and so must support fitting one; a random intercept needs no such guarantee, because a small level
is shrunk almost all the way to the mean and is self-limiting.

Outputs: `glmm_variance_components_<cohort>_<SITE>.csv` and
`glmm_random_effects_<cohort>_<SITE>.csv` per site, and
`glmm_variance_components_<cohort>.csv` pooled across sites by 08.

## Coordinating site

`uv run python code/run_coordinating_pipeline.py` (`--cohort`, `--steps`, `--windows`, `--models`,
`--keep-going`, `--embed`, `--dry-run`; prints a per-site preflight first, now per window and per
arm, so a site missing one arm's packet is visible before 08 pools a single-arm set).

Window is the outer loop: each window's tree is finished before the next starts, because 12 reads
what 07/08/09 wrote for the same window. Step 10 is window-independent by design (it plots every
year and draws the main window as boundary lines) and runs once regardless.

| Step | Script | What it does |
|---|---|---|
| 07 | `07_multisite_epi_plots.py` | Pools site aggregates from 04. Two versions: `clif` (CLIF sites, pooled) and `mimic` (CLIF sites light grey, MIMIC-all grey, MIMIC-anchoryears black; one PNG per MIMIC site for the group-coloured figures) |
| 08 | `08_cross_site_variation_analysis.py` | Federated: site effect = cloglog hourly hazard of vasopressin for the reference patient (age 65, P/F 205, IMV, Cr 1.75, no RRT, plt 173, bili 0.9, GCS 7, NEE 0.163, + lactate 3.7 in the lactate arm — the initiator-weighted cross-site median at the initiation hour; `load_packets` rejects a packet anchored on anything else), DL pooling of CLIF sites (+ MIMIC-anchoryears version), variance attribution, P(vaso) vs NEE (one panel; the vs-time figure and the t grid are only produced when 05's time spline is on). Pooled patient-level GLM with site fixed effects (UCMC/NU/RUSH), Love plot, one coefficient table across all models |
| 09 | `09_cohort_descriptives.py` | Patient flow diagram (arithmetic-checked), vasopressor combinations and co-vasopressor timing tables, and the location-profile heatmap (**CLIF sites only — MIMIC is excluded, so there is no `_with_mimic` variant of this figure**; patients at vasopressin initiation by ICU type: MAP, BUN, creatinine, GCS, SOFA, age, HR, temperature, time from meeting septic shock criteria to NE / vasopressin; row z-scores) |
| 10 | `10_supplement_year_trends.py` | **Supplement:** vasopressin use, NEE in the hour before initiation, and time to initiation by year, across **all** years including those the main analysis excludes. Reads only `secular_trend_by_year.csv` per site → `output/cross_site_plots/<cohort>/supplement_year_trends_<cohort>[_with_mimic].png/.csv` |
| 12 | `12_paper_figures_report.py` | The paper HTML: `output/paper_figures_report.html` (CLIF) and `..._with_mimic.html` (supplement) |
| 13 | `13_table2_visualization.py` | Table 2 as figures. Needs patient-level data (UCMC/NU/RUSH); optional step (11 runs it too) |
| 14 | `14_caterpillar_variation.py` | Caterpillar plots of risk-adjusted vasopressin initiation within 4 h at three nesting levels — ICU unit and hospital from the shrunken random intercepts in each packet, health system from EB-shrunken DL site effects. Refits nothing. Not part of `run_coordinating_pipeline.py`; run it by hand |
| 11 | `11_manuscript_plots.py` | Re-runs 07/08/09/12/13 plotting with a hook that also saves the paper's figures at 500 DPI, transparent, each panel and legend separate → `output/manuscript_plots/<cohort>/` |
| tbl | `export_tables_as_png.py` | PNGs of the report's tables (Chrome/Edge headless) |

`model_diagnostics.py` is a helper module used by 05.

## Output layout

`<cohort>` below is the window-tagged directory: `sepsis3` under `--window main`,
`sepsis3_allyears` under `--window all`. `<arm>` is `base` or `lactate`.

```
output/
  patient_level_data_<SITE>/                   PHI, local only
    glmm_work/<arm>/                           lme4 handoff scratch, per arm
  upload_to_box_<SITE>/<cohort>/               aggregate-only: 02 + 04 output
      epi_analysis/, plots/                      CSV/JSON + figures (arm-independent)
      models/<arm>/                            05 output for one specification
          site_variation_packet_<cohort>_<SITE>.json
          coefficient_table_*, ward_intercepts_*, glmm_variance_components_*
          glmm_random_effects_*                  per-level BLUPs + crude counts (14 reads these)
          plots/, diagnostics/
  cross_site_results/<cohort>/                 tables from 09
      models/<arm>/                            tables from 08, 14
  cross_site_plots/<cohort>/                   figures from 07, 09, 12, 13
      models/<arm>/                            figures from 08, 14
  manuscript_plots/<cohort>/<arm>/             500-DPI exports from 11 (+ tables*/ from export_tables_as_png)
  table_export_html[_with_mimic][_allyears]_<arm>/
  paper_figures_report[_with_mimic][_allyears]_<arm>.html
```

08's outputs sit one level deeper than 07's and 09's because only 08 is arm-dependent. 12
resolves each figure and table by looking in `models/<arm>/` first and falling back to the
cohort level, so one report mixes this arm's site effects with the shared epi figures.

Site sets: the CLIF version never includes MIMIC. The with-MIMIC version shows BOTH `MIMIC-all` and
`MIMIC-anchoryears` as separate sites, but pooled numbers (DL, pooled columns, pooled curves) use only
CLIF sites + `MIMIC-anchoryears`: `MIMIC-all` contains every `MIMIC-anchoryears` patient, so it is displayed and
never pooled.

## Tests

`../tests/` unit-tests pieces of the 01 extraction (NE window, Rhee criteria, vasopressin timing).

## Temporary

`tmp_legacy_site_adapter.py` converts the outputs of the OLD per-site pipeline (Emory, OHSU, Sunnybrook, UCSF) into the
current layout (`cohort_tables.json`, `never_vaso_mortality.csv`, a partial `initiation_profile_by_icu.csv`) so those
sites appear in the report tables. **Delete it, and the files it wrote, once those sites rerun the current 01 / 02 / 04 / 05.**
Each converted site has an `_legacy_adapter_note.txt` listing what was converted and what is still missing.
