#!/usr/bin/env python3
"""
12_paper_figures_report.py  [COORDINATING SITE ONLY]

The single HTML builder for the paper's figures and tables — Sepsis-3 (CMS) cohort.
(Replaces the old 10_consolidated_report.py.) Run after 07, 08 and 09 so the cross-site plots and
tables they write exist.

Five sections:
  1. How is the cohort selected?           patient flow diagram                      (09)
  2. Who is in the cohort?                 baseline characteristics, by site         (02)
  3. Who gets vasopressin?                 KM ever/never, baseline by vaso status, CIF   (07, 02)
  4. Who gets another pressor before vaso? drug mix, strategy, enrichment, outcome impact,
                                           vasopressor combinations and timing        (04, 07, 09)
  5. What is the source of variation?      federated GLM site effects (DL), variance attribution,
                                           P(vasopressin) for the reference patient, coefficients
                                           across models, Love plot, location scatters    (05, 08, 02)

Two versions (--version, default both), each its own HTML file:
  clif         CLIF sites only                          output/paper_figures_report.html
  with_mimic   CLIF sites + BOTH MIMIC sites            output/paper_figures_report_with_mimic.html
               (MIMIC-all and MIMIC-anchoryears)        (supplement: how MIMIC differs from the CLIF sites)
MIMIC-anchoryears is a subset of MIMIC-all, so both are SHOWN (own columns / points) but MIMIC-all is never
included in a pooled number; pooled values in the with-MIMIC report are CLIF sites + MIMIC-anchoryears.
The retired pre-split "MIMIC" folder is never used.

Figures generated here go to the shared cross-site plots folder with the same suffix:
  output/cross_site_plots/sepsis3/fig_*.png

Usage:
    uv run python code/12_paper_figures_report.py [--embed] [--version clif|with_mimic|both]
"""

import argparse
import base64
import importlib.util
import json
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import chi2 as _scipy_chi2, norm as _scipy_norm

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent


def _load_cfg():
    p = BASE_DIR / "config" / "config.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("clif_cfg", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cfg = _load_cfg()
OUTPUT_ROOT  = Path(getattr(_cfg, "OUTPUT_ROOT", BASE_DIR))
LOGO_PALETTE = (
    {k.upper(): v for k, v in getattr(_cfg, "LOGO_PALETTE", {}).items()}
    if _cfg else {}
)

if str(BASE_DIR / "code") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "code"))
import year_window as _yw                      # noqa: E402  (needs the path insert above)
import analysis_variants as _av                # noqa: E402  (needs the path insert above)

ap = argparse.ArgumentParser()
ap.add_argument("--embed", action="store_true",
                help="Embed images as base64 (produces fully self-contained HTML)")
ap.add_argument("--version", default="both", choices=["clif", "with_mimic", "both"])
_av.add_window_arg(ap)
_av.add_model_arg(ap)
args = ap.parse_args()

WINDOW         = args.window
MODEL          = args.model

# The year window every section of this report except Section 6 is restricted to; Section 6
# is the supplement that shows the years the main window excludes (see code/year_window.py).
# Under --window all there is no restriction and Section 6 covers the same years as the rest.
YEAR_MIN, YEAR_MAX = _av.window_bounds(WINDOW, _cfg, base_dir=BASE_DIR)

DATA_ROOT      = OUTPUT_ROOT / "output"
COHORT         = "sepsis3"
COHORT_DIR     = _av.cohort_dir_name(COHORT, WINDOW)            # 'sepsis3' or 'sepsis3_allyears'
CROSS_PLOTS    = DATA_ROOT / "cross_site_plots" / COHORT_DIR    # 07 / 09 figures + this script's
RESULTS_DIR    = DATA_ROOT / "cross_site_results" / COHORT_DIR  # tables written by 09
# 08's figures and tables are per model arm, one level deeper. Everything else in the report
# (07's pooled epi figures, 09's descriptives, this script's own figures) is arm-invariant and
# stays at the cohort level, so the resolvers below look in the arm folder FIRST and fall back.
MODEL_PLOTS    = _av.model_dir(CROSS_PLOTS, MODEL)
MODEL_RESULTS  = _av.model_dir(RESULTS_DIR, MODEL)
EPI_PLOTS_DIR  = CROSS_PLOTS                                    # 07 / 09 figures
PAPER_PLOTS    = CROSS_PLOTS                                    # figures generated in this script
CROSS_PLOTS.mkdir(parents=True, exist_ok=True)

if args.version == "both":
    import subprocess
    for _v in ("clif", "with_mimic"):
        _cmd = ([sys.executable, __file__, "--version", _v,
                 "--window", args.window, "--model", args.model]
                + (["--embed"] if args.embed else []))
        print(f"[12_paper_figures_report] $ {' '.join(_cmd)}", flush=True)
        _r = subprocess.run(_cmd)
        if _r.returncode != 0:
            raise SystemExit(_r.returncode)
    raise SystemExit(0)

VERSION     = args.version
MIMIC_SITES = {"MIMIC", "MIMIC-all", "MIMIC-anchoryears"}
NOT_POOLED  = {"MIMIC-all"}       # displayed, never pooled (contains every MIMIC-anchoryears patient)
SUFFIX      = "" if VERSION == "clif" else "_with_mimic"
POOL_LABEL  = "Pooled (all sites)" if VERSION == "clif" else "Pooled (excl. MIMIC-all)"
# paper_figures_report[_with_mimic][_allyears]_<arm>.html -- the version suffix comes first
# so the existing clif / with_mimic pair keeps its familiar prefix.
OUT_FILE    = DATA_ROOT / f"paper_figures_report{SUFFIX}{_av.file_suffix(WINDOW, MODEL)}.html"


def _sfx(name: str) -> str:
    """fig_x.png -> fig_x<SUFFIX>.png"""
    stem, dot, ext = name.rpartition(".")
    return f"{stem}{SUFFIX}.{ext}"


def ms_png(stem: str):
    """07's group-coloured figures: pooled CLIF in the CLIF version; in the with-MIMIC version one PNG per
    MIMIC site (CLIF sites in grey behind), returned as a list so img_tag shows them side by side."""
    if VERSION == "clif":
        return EPI_PLOTS_DIR / f"{stem}.png"
    return [EPI_PLOTS_DIR / f"{stem}_{m}.png" for m in ("MIMIC-all", "MIMIC-anchoryears")]


# ── Site discovery ─────────────────────────────────────────────────────────────
sites_data: dict[str, dict] = {}
for _d in sorted(DATA_ROOT.glob("upload_to_box_*")):
    _site = _d.name.replace("upload_to_box_", "")
    if _site == "MIMIC" or (_site in MIMIC_SITES and VERSION == "clif"):
        continue                                            # retired folder always; MIMIC sites only in the supplement version
    _stats = _d / COHORT_DIR / "cohort_tables.json"     # written by 02_site_summary.py
    if _stats.exists():
        _j = json.loads(_stats.read_text(encoding="utf-8"))
        sites_data[_site] = {t: {COHORT: _j[t]} for t in ("table1", "table2", "table3")}
        sites_data[_site]["definition"] = _j.get("definition")      # "hour_before_initiation" for current sites

SITES = sorted(sites_data.keys())
if not SITES:
    sys.exit("No upload_to_box_* site data found. Run site pipeline first.")
print(f"Version: {VERSION}   Sites: {SITES}")


def _pal(site: str, i: int = 0) -> str:
    return LOGO_PALETTE.get(site.upper(), LOGO_PALETTE.get(site.split("-")[0].upper(),
                            f"#{'4e79a7 e15759 76b7b2 59a14f edc948 b07aa1 ff9da7'.split()[i % 7]}"))


SITE_COLORS = {s: _pal(s, i) for i, s in enumerate(SITES)}
POOL_SITES = [s for s in SITES if s not in NOT_POOLED]


def _pl(items: list, sites: list) -> list:
    """Keep only the entries (aligned with `sites`) that belong to the pooled sites."""
    return [x for x, s_ in zip(items, sites) if s_ in POOL_SITES]

# ── HTML helpers (adapted from 10_consolidated_report.py) ─────────────────────
def esc(s: object) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def site_color(site: str) -> str:
    return _pal(site)


def img_tag(path, alt: str) -> str:
    if isinstance(path, (list, tuple)):
        return '<div class="plot-row">' + "".join(img_tag(q, f"{alt} - {Path(q).stem.rsplit('_', 1)[-1]}") for q in path) + "</div>"
    if not path.exists():
        return f'<div class="missing">&#9888; {esc(path.name)} not found</div>'
    mime = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
    if args.embed:
        data = base64.b64encode(path.read_bytes()).decode()
        return f'<img src="data:{mime};base64,{data}" alt="{esc(alt)}" style="max-width:100%">'
    try:
        src = str(path.relative_to(DATA_ROOT)).replace("\\", "/")
    except ValueError:
        src = str(path).replace("\\", "/")
    return f'<img src="{src}" alt="{esc(alt)}" style="max-width:100%">'


_fig_n = [0]
_tbl_n = [0]


def figure_block(img_html: str, title: str, caption: str,
                 abbrevs: list | None = None) -> str:
    _fig_n[0] += 1
    abbr_line = ""
    if abbrevs:
        abbr_line = (f'\n<p class="table-footnote">Abbreviations: '
                     f'{esc("; ".join(f"{a}, {d}" for a, d in abbrevs))}.</p>')
    return (
        f'<div class="figure-block">{img_html}\n'
        f'<p class="figure-title">Figure {_fig_n[0]}. {esc(title)}</p>\n'
        f'<p class="figure-caption">{caption}</p>'
        f'{abbr_line}\n</div>'
    )


def table_block(inner_html: str, title: str,
                abbrevs: list | None = None, extra_note: str = "") -> str:
    _tbl_n[0] += 1
    n = _tbl_n[0]
    parts = [f'<p class="table-title">Table {n}. {esc(title)}</p>', inner_html]
    if extra_note:
        parts.append(f'<p class="table-footnote">{extra_note}</p>')
    if abbrevs:
        parts.append(
            f'<p class="table-footnote">Abbreviations: '
            f'{esc("; ".join(f"{a}, {d}" for a, d in abbrevs))}.</p>'
        )
    content_html = "\n".join(parts).replace("Pooled (all sites)", POOL_LABEL)

    # ── Save standalone HTML for PNG export ──────────────────────────────────
    # A gray (#e8e8e8) body background is used so the export script can trim
    # trailing empty rows by detecting the background colour with Pillow.
    _standalone_css = CSS.replace(
        "background: #f7f7f7", "background: #e8e8e8"
    ).replace(
        "max-width: 1400px; margin: 0 auto;", "max-width: none; margin: 0 auto;"
    )
    _standalone_html = (
        '<!DOCTYPE html>\n<html><head><meta charset="utf-8">\n'
        f'<style>\n{_standalone_css}\n</style>\n</head>\n'
        f'<body>\n{content_html}\n</body>\n</html>'
    )
    # one folder per version AND variant, matching OUT_FILE, so export_tables_as_png
    # renders the tables belonging to the report it was pointed at
    _html_export_dir = DATA_ROOT / f"table_export_html{SUFFIX}{_av.file_suffix(WINDOW, MODEL)}"
    _html_export_dir.mkdir(parents=True, exist_ok=True)
    (_html_export_dir / f"table_{n:02d}.html").write_text(
        _standalone_html, encoding="utf-8"
    )

    return f'<div id="table-block-{n}">\n{content_html}\n</div>'


# ── Data access ───────────────────────────────────────────────────────────────
def _read_epi_csv(site: str, fname: str) -> pd.DataFrame | None:
    p = DATA_ROOT / f"upload_to_box_{site}" / COHORT_DIR / "epi_analysis" / fname
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None


def _read_site_csv(site: str, fname: str) -> pd.DataFrame | None:
    p = DATA_ROOT / f"upload_to_box_{site}" / COHORT_DIR / fname
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None


def _safe_float(x: object) -> float | None:
    try:
        v = float(x)        # type: ignore[arg-type]
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def pooled_prop(
    site_stats: list[tuple[float | None, float | None]],
) -> tuple[float | None, int | None, int | None]:
    """Exact pooled proportion from per-site (numerator, denominator) pairs."""
    valid = [(num, den) for num, den in site_stats if num is not None and den]
    if not valid:
        return None, None, None
    tot_num = sum(num for num, _ in valid)
    tot_den = sum(den for _, den in valid)
    return (tot_num / tot_den * 100 if tot_den else None), int(round(tot_num)), int(round(tot_den))


def pooled_mean_sd(
    site_stats: list[tuple[float | None, float | None, float | None]],
) -> tuple[float | None, float | None]:
    """Exact pooled mean and SD from per-site (mean, sd, n) triples."""
    valid = [(m, s, n) for m, s, n in site_stats
             if m is not None and s is not None and n]
    if not valid:
        return None, None
    total_n = sum(n for _, _, n in valid)
    if not total_n:
        return None, None
    pm = sum(m * n for m, _, n in valid) / total_n
    if total_n <= 1:
        return pm, None
    ss = sum((n - 1) * s**2 + n * (m - pm)**2 for m, s, n in valid)
    pv = ss / (total_n - 1)
    return pm, pv**0.5 if pv >= 0 else None


def fmt_median_iqr(stat: dict | None, dp: int = 1, suffix: str = "") -> str:
    if not stat or stat.get("median") is None:
        return "—"
    return f"{stat['median']:.{dp}f} ({stat['q25']:.{dp}f}–{stat['q75']:.{dp}f}){suffix}"


def fmt_pooled_cont(mean: float | None, sd: float | None,
                    site_medians: list, dp: int = 1, suffix: str = "") -> str:
    """Pooled mean (SD) with site-median range as an informal spread indicator."""
    if mean is None:
        return "—"
    sd_str = f" ({sd:.{dp}f})" if sd is not None else ""
    out = f"{mean:.{dp}f}{sd_str}{suffix}"
    meds = [m for m in site_medians if m is not None]
    if len(meds) >= 2:
        out += (f'<br><span style="font-size:10px;color:#777">site medians '
                f"{min(meds):.{dp}f}–{max(meds):.{dp}f}{suffix}</span>")
    return out


def _extract_num(n_pct_str) -> float | None:
    """Parse the leading count out of a 'count (pct%)' string."""
    if n_pct_str is None or pd.isna(n_pct_str):
        return None
    m = re.match(r"^\s*([\d,]+)", str(n_pct_str))
    return float(m.group(1).replace(",", "")) if m else None


def _get_n_vaso_novaso(site: str) -> tuple[int, int]:
    sc_path = DATA_ROOT / f"upload_to_box_{site}" / COHORT_DIR / "split_counts.csv"
    if sc_path.exists():
        sc = pd.read_csv(sc_path)
        if {"split", "outcome_group", "n_patients"}.issubset(sc.columns):
            all_rows = sc[sc["split"] == "all"]
            nv_row = all_rows[all_rows["outcome_group"] == "ever_vaso_yes"]
            nn_row = all_rows[all_rows["outcome_group"] == "ever_vaso_no"]
            nv = int(nv_row["n_patients"].iloc[0]) if len(nv_row) else 0
            nn = int(nn_row["n_patients"].iloc[0]) if len(nn_row) else 0
            if nv > 0:
                return nv, nn
    return 0, 0


# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 14px; background: #f7f7f7; color: #222;
    padding: 24px; max-width: 1400px; margin: 0 auto;
}
h1 { font-size: 1.55em; border-bottom: 2px solid #2c5f8a;
     padding-bottom: 8px; margin-bottom: 6px; }
h2 { font-size: 1.35em; color: #2c5f8a; margin-top: 3em; margin-bottom: 12px;
     border-bottom: 2px solid #2c5f8a; padding-bottom: 6px; }
h3 { font-size: 1.05em; color: #444; margin-top: 1.8em; margin-bottom: 10px; }
h4 { font-size: 0.95em; color: #555; margin-top: 1.4em; margin-bottom: 6px;
     font-style: italic; }
.subtitle { color: #555; margin-bottom: 16px; font-size: 0.88em; }
.note { font-size: 12px; color: #666; margin: 6px 0; }
.section { margin-bottom: 3em; }
nav.toc { display: flex; gap: 10px; margin-bottom: 28px; flex-wrap: wrap; }
nav.toc a { background: #2c5f8a; color: white; padding: 8px 16px;
            border-radius: 4px; text-decoration: none; font-size: 0.88em;
            font-weight: 600; }
nav.toc a:hover { background: #1d4266; }
.data-tbl { border-collapse: collapse; width: 100%; font-size: 13px; margin: 12px 0; }
.data-tbl th { background: #444; color: white; padding: 8px 12px; text-align: left; }
.data-tbl td { border: 1px solid #ddd; padding: 7px 12px; }
.data-tbl td.metric { font-weight: 600; background: #fafafa; }
.data-tbl tr:hover { background: #f5f5f5; }
.data-tbl tr.section-hdr td { background: #e8eef5; font-weight: 700;
                                font-size: 0.85em; color: #2c5f8a; }
img { border: 1px solid #eee; border-radius: 4px; max-width: 100%; }
.missing { color: #999; font-size: 12px; padding: 10px; background: #f9f9f9;
           border: 1px dashed #ccc; border-radius: 3px; text-align: center; }
.plot-row { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 16px; }
.plot-row > * { flex: 1; min-width: 300px; }
.table-title { font-weight: 700; font-size: 0.95em; margin: 18px 0 4px; color: #222; }
.table-footnote { font-size: 11.5px; color: #555; margin: 3px 0; line-height: 1.5; }
.figure-block { margin: 18px 0; }
.figure-title { font-weight: 700; font-size: 0.95em; margin: 10px 0 4px; color: #222; }
.figure-caption { font-size: 12px; color: #444; margin: 3px 0; line-height: 1.5;
                  max-width: 900px; }
.warn-note { font-size: 12px; color: #a44; background: #fbeaea;
             border: 1px solid #e2b8b8; border-radius: 3px;
             padding: 6px 10px; margin: 6px 0; }
.table-scroll { overflow-x: auto; }
.question-box { background: #eaf3fb; border-left: 4px solid #2c5f8a;
                padding: 12px 16px; margin: 12px 0; border-radius: 0 4px 4px 0; }
.question-box h4 { color: #2c5f8a; margin-top: 0; font-style: normal; }
"""

# ── JAMA abbreviation lists ───────────────────────────────────────────────────
_ABBREVS_BASELINE = [
    ("SOFA", "Sequential Organ Failure Assessment"),
    ("NEE", "norepinephrine-equivalent dose, µg/kg/min"),
    ("NE", "norepinephrine"),
    ("IQR", "interquartile range"),
    ("MV", "mechanical ventilation"),
]
_ABBREVS_VASO = [
    ("KM", "Kaplan-Meier"),
    ("CIF", "cumulative incidence function"),
    ("NEE", "norepinephrine-equivalent dose, µg/kg/min"),
    ("CI", "95% confidence interval"),
]
_ABBREVS_PRESSOR = [
    ("NE", "norepinephrine"),
    ("EPI", "epinephrine"),
    ("PE", "phenylephrine"),
    ("DA", "dopamine"),
    ("AngII", "angiotensin II"),
    ("OR", "odds ratio"),
    ("PSM", "propensity score matching"),
    ("SMD", "standardized mean difference"),
]
_ABBREVS_VARIATION = [
    ("DL", "DerSimonian-Laird random-effects pooling"),
    ("ICU", "intensive care unit"),
    ("NEE", "norepinephrine-equivalent dose, µg/kg/min"),
    ("NE", "norepinephrine"),
    ("HR", "hazard ratio"),
    ("cloglog", "complementary log-log, log(−log(1 − h))"),
    ("CI", "95% confidence interval"),
    ("RRT", "renal replacement therapy"),
    ("GCS", "Glasgow Coma Scale"),
    ("P/F", "PaO2/FiO2 ratio"),
]

# ─────────────────────────────────────────────────────────────────────────────
# ── Section 1: Cohort assembly ────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def section1_html() -> str:
    parts = [
        '<div class="section" id="section-1">',
        '<div class="question-box"><h4>Research question</h4>'
        '<p>How is the cohort selected? Which patients from each site&#8217;s '
        'broader ICU population meet the Sepsis-3 (CMS) criteria and initiated '
        'norepinephrine?</p></div>',
    ]

    # ── Flow diagram ──────────────────────────────────────────────────────────
    flow_svg = EPI_PLOTS_DIR / f"patient_flow_{COHORT}{SUFFIX}.svg"   # written by 09_cohort_descriptives.py
    parts.append(
        figure_block(
            img_tag(flow_svg, "Patient flow diagram — Sepsis-3 (CMS)"),
            "Patient Flow for Cohort Assembly, by Site — Sepsis-3 (CMS)",
            (
                "Sequential application of Sepsis-3 CMS criteria across participating sites. "
                "Beginning with all adult ICU encounters, we required: (1) suspected bacterial "
                "infection (blood culture within ±24 h of norepinephrine start plus a qualifying "
                "IV antibiotic within ±24 h, both within 24 h of each other); "
                "(2) organ dysfunction (SOFA score ≥2); "
                "(3) circulatory failure (serum lactate >2 mmol/L within ±24 h); and "
                "(4) vasopressor initiation (norepinephrine, ≥2 records per hospitalization). "
                "Patients on vasopressin in the first hour of norepinephrine (including those "
                "started on it before norepinephrine) were excluded from the analysis cohort. "
                "Numbers represent unique patient-encounters at each step."
            ),
            abbrevs=[
                ("SOFA", "Sequential Organ Failure Assessment"),
                ("ICU", "intensive care unit"),
            ],
        )
    )
    parts.append("</div>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# ── Section 2 & 3: Baseline table constants + builder (matches script 10) ─────
# ─────────────────────────────────────────────────────────────────────────────

BASELINE_LABELS = {
    "age":                "Age (years)",
    "weight":             "Weight (kg)",
    "sepsis_onset_sofa":  "SOFA at sepsis onset",
    "initial_lactate":    "Initial lactate (mmol/L)",
    "lactate_to_ne_hours": "Time from first lactate ≥2 mmol/L to NE start (h)",
    "traj_hours":         "Trajectory hours",
    "icu_los_days":       "ICU length of stay (days)",
    "hospital_los_days":  "Hospital length of stay (days)",
    "hospital_death":     "Hospital mortality",
    "gender":             "Sex",
    "race":               "Race",
    "location_category":  "Location category",
    "location_type":      "ICU type",
    "hospital_type":      "Hospital type",
}
TRAJ_END_REASON_LABELS = {
    "hour_cap": "Hour cap", "death": "Death", "discharge": "Discharge",
}
CONTINUOUS_ORDER = ["age", "weight", "sepsis_onset_sofa", "initial_lactate",
                    "lactate_to_ne_hours",
                    "traj_hours", "icu_los_days", "hospital_los_days"]
BINARY_ORDER     = ["hospital_death"]
CATEGORICAL_ORDER = ["gender", "race", "location_category", "location_type", "hospital_type"]


# ── Pooled p-value helpers ────────────────────────────────────────────────────

def _fmt_pval(p: float | None) -> str:
    """Format a p-value for table display."""
    if p is None:
        return "—"
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"


def _cmh_pvalue(
    site_tables: list[tuple[float, float, float, float]],
) -> float | None:
    """Cochran-Mantel-Haenszel pooled p-value (Mantel-Haenszel chi-square).

    site_tables: list of (a, b, c, d) per site, where
        a = vaso_pos, b = vaso_neg, c = novaso_pos, d = novaso_neg.
    Appropriate for binary / categorical variables stratified by site.
    """
    num_sum = 0.0
    var_sum = 0.0
    for a, b, c, d in site_tables:
        n = a + b + c + d
        if n < 2:
            continue
        e = (a + b) * (a + c) / n
        v = (a + b) * (c + d) * (a + c) * (b + d) / (n ** 2 * (n - 1))
        num_sum += a - e
        var_sum += v
    if var_sum <= 0:
        return None
    cmh = (abs(num_sum) - 0.5) ** 2 / var_sum
    return float(1 - _scipy_chi2.cdf(cmh, df=1))


def _van_elteren_pvalue(
    site_data: list[tuple],
) -> float | None:
    """Van Elteren (stratified Wilcoxon-Mann-Whitney) pooled p-value.

    site_data: list of (U, n_vaso, n_novaso) per site, where U is the
    Mann-Whitney U statistic with vaso group as reference (U counts pairs
    where vaso > no-vaso).  Uses equal-weight pooling of the U-statistics,
    which is equivalent to the standard van Elteren test.
    """
    num_sum = 0.0
    var_sum = 0.0
    for U, n1, n2 in site_data:
        if any(x is None for x in [U, n1, n2]):
            continue
        if n1 < 5 or n2 < 5:
            continue
        e = n1 * n2 / 2.0                          # E[U] under H₀
        v = n1 * n2 * (n1 + n2 + 1) / 12.0        # Var[U] under H₀ (no-ties)
        num_sum += U - e
        var_sum += v
    if var_sum <= 0:
        return None
    z = num_sum / var_sum ** 0.5
    return float(2 * _scipy_norm.cdf(-abs(z)))


def _stouffer_pvalue_cont(
    site_data: list[tuple],
) -> float | None:
    """Weighted Stouffer pooled p-value for continuous comparisons.

    Fallback for variables where U is unavailable (e.g. traj_hours).
    site_data: list of (v_mean, v_sd, v_n, n_mean, n_sd, n_n) per site.
    Computes a Welch z-statistic per site, pooled with weights ∝ √N.
    """
    z_scores: list[float] = []
    weights:  list[float] = []
    for v_mean, v_sd, v_n, n_mean, n_sd, n_n in site_data:
        if any(x is None for x in [v_mean, v_sd, v_n, n_mean, n_sd, n_n]):
            continue
        if v_sd <= 0 or n_sd <= 0 or v_n < 5 or n_n < 5:
            continue
        se = (v_sd ** 2 / v_n + n_sd ** 2 / n_n) ** 0.5
        if se <= 0:
            continue
        z_scores.append((v_mean - n_mean) / se)
        weights.append((v_n + n_n) ** 0.5)
    if not z_scores:
        return None
    w = np.array(weights, dtype=float)
    z = np.array(z_scores, dtype=float)
    z_pooled = np.dot(w, z) / np.sqrt(np.dot(w, w))
    return float(2 * _scipy_norm.cdf(-abs(z_pooled)))


def build_combined_baseline_table_html() -> str:
    """Full baseline table matching Table 4 in the consolidated report:
    vaso | no-vaso | SMD, per site + pooled (all sites)."""
    bt_by_site: dict[str, pd.DataFrame] = {}
    n_by_site:  dict[str, tuple[int, int]] = {}
    for s in SITES:
        p = DATA_ROOT / f"upload_to_box_{s}" / COHORT_DIR / "baseline_table1.csv"
        if p.exists():
            bt_by_site[s] = pd.read_csv(p)
            n_by_site[s]  = _get_n_vaso_novaso(s)
    present = [s for s in SITES if s in bt_by_site]
    if not present:
        return '<div class="missing">No baseline_table1.csv found for any site.</div>'
    pool = [s for s in present if s in POOL_SITES]       # pooled column excludes MIMIC-all

    pooled_v = sum(n_by_site[s][0] for s in pool)
    pooled_n = sum(n_by_site[s][1] for s in pool)
    hdr1 = "".join(
        f'<th colspan="3" style="background:{site_color(s)};color:white;">'
        f'{esc(s)} (Vaso n={n_by_site[s][0]:,}, No-vaso n={n_by_site[s][1]:,})</th>'
        for s in present
    ) + (f'<th colspan="4" style="background:#555;color:white;">'
         f'Pooled (all sites) (Vaso n={pooled_v:,}, No-vaso n={pooled_n:,})</th>')
    hdr2 = (
        "".join(
            '<th class="ever-col">Vaso</th><th class="never-col">No-vaso</th><th>SMD</th>'
            for _ in present
        )
        + '<th class="ever-col">Vaso</th><th class="never-col">No-vaso</th>'
          '<th>SMD</th><th>p</th>'
    )

    def _fmt_cont(r) -> str:
        med = _safe_float(r.get("median")) if r is not None else None
        if med is None:
            return "—"
        q25, q75 = _safe_float(r.get("q25")), _safe_float(r.get("q75"))
        if q25 is None or q75 is None:
            return f"{med:.2f}"
        return f"{med:.2f} ({q25:.2f}–{q75:.2f})"

    def _fmt_pct(r) -> str:
        if r is None:
            return "—"
        pct = _safe_float(r.get("pct"))
        if pct is None:
            return "—"
        num, denom = r.get("num"), r.get("denom")
        if num is not None and denom:
            return f"{pct:.1f}% ({int(num):,}/{int(denom):,})"
        return f"{pct:.1f}%"

    def _pooled_cell(getters: dict) -> str:
        vaso_stats   = [getters[s]("vaso")    for s in pool]
        novaso_stats = [getters[s]("no_vaso") for s in pool]
        is_cont = any(v is not None and pd.notna(v.get("mean")) for v in vaso_stats)
        vtype = next((getters[s]("_vtype") for s in pool if getters[s]("_vtype")), None)
        if is_cont:
            v_mean, v_sd = pooled_mean_sd(
                [(v.get("mean"), v.get("sd"), v.get("n")) for v in vaso_stats if v])
            n_mean, n_sd = pooled_mean_sd(
                [(v.get("mean"), v.get("sd"), v.get("n")) for v in novaso_stats if v])
            v_meds = [v.get("median") for v in vaso_stats if v]
            n_meds = [v.get("median") for v in novaso_stats if v]
            v_str = fmt_pooled_cont(v_mean, v_sd, v_meds, dp=2)
            n_str = fmt_pooled_cont(n_mean, n_sd, n_meds, dp=2)
            if (v_mean is not None and n_mean is not None and v_sd and n_sd
                    and (v_sd**2 + n_sd**2) > 0):
                smd = (v_mean - n_mean) / ((v_sd**2 + n_sd**2) / 2)**0.5
                smd_str = f"{smd:.3f}"
            else:
                smd_str = "—"
            # Prefer van Elteren (exact U from sites) over Stouffer's from means/SDs.
            # Van Elteren = stratified Wilcoxon-Mann-Whitney; non-parametric.
            # Stouffer's (Welch z) is the fallback when U was not exported.
            mwu_site_data = [getters[s]("_mwu") for s in pool]
            if any(m is not None for m in mwu_site_data):
                p_str = _fmt_pval(_van_elteren_pvalue(
                    [m for m in mwu_site_data if m is not None]
                ))
            else:
                stouffer_data = [
                    (
                        _safe_float((getters[s]("vaso")    or {}).get("mean")),
                        _safe_float((getters[s]("vaso")    or {}).get("sd")),
                        _safe_float((getters[s]("vaso")    or {}).get("n")),
                        _safe_float((getters[s]("no_vaso") or {}).get("mean")),
                        _safe_float((getters[s]("no_vaso") or {}).get("sd")),
                        _safe_float((getters[s]("no_vaso") or {}).get("n")),
                    )
                    for s in pool
                ]
                p_str = _fmt_pval(_stouffer_pvalue_cont(stouffer_data))
        else:
            v_pct, v_num, v_den = pooled_prop(
                [(v.get("num"), v.get("denom")) for v in vaso_stats if v])
            n_pct, n_num, n_den = pooled_prop(
                [(v.get("num"), v.get("denom")) for v in novaso_stats if v])
            v_str = f"{v_pct:.1f}% ({v_num:,}/{v_den:,})" if v_pct is not None else "—"
            n_str = f"{n_pct:.1f}% ({n_num:,}/{n_den:,})" if n_pct is not None else "—"
            if vtype == "categorical":
                site_smds = [(_safe_float(getters[s]("_smd")), sum(n_by_site[s]))
                             for s in pool]
                site_smds = [(smd, w) for smd, w in site_smds if smd is not None]
                tot_w = sum(w for _, w in site_smds)
                smd_str = (f"{sum(smd * w for smd, w in site_smds) / tot_w:.3f}"
                           if tot_w else "—")
            elif v_pct is not None and n_pct is not None:
                p1, p2 = v_pct / 100, n_pct / 100
                pbar = (p1 + p2) / 2
                denom = (pbar * (1 - pbar))**0.5
                smd_str = f"{(p1 - p2) / denom:.3f}" if denom > 0 else "—"
            else:
                smd_str = "—"
            # Cochran-Mantel-Haenszel p-value (stratified by site)
            cmh_tables = []
            for s in pool:
                vr = getters[s]("vaso")
                nr = getters[s]("no_vaso")
                if vr is None or nr is None:
                    continue
                a    = _safe_float(vr.get("num"))
                v_tot = _safe_float(vr.get("denom"))
                c    = _safe_float(nr.get("num"))
                n_tot = _safe_float(nr.get("denom"))
                if any(x is None for x in [a, v_tot, c, n_tot]):
                    continue
                b, d = v_tot - a, n_tot - c
                if b >= 0 and d >= 0:
                    cmh_tables.append((a, b, c, d))
            p_str = _fmt_pval(_cmh_pvalue(cmh_tables))
        return (f'<td class="ever-col">{v_str}</td>'
                f'<td class="never-col">{n_str}</td><td>{smd_str}</td>'
                f'<td>{p_str}</td>')

    def _row(label: str, getters: dict) -> str:
        cells = ""
        for site in present:
            vr = getters[site]("vaso")
            nr = getters[site]("no_vaso")
            is_cont = vr is not None and pd.notna(vr.get("median"))
            smd = _safe_float(getters[site]("_smd"))
            smd_str = f"{smd:.3f}" if smd is not None else "—"
            if is_cont:
                v_str, n_str = _fmt_cont(vr), _fmt_cont(nr)
            else:
                v_str, n_str = _fmt_pct(vr), _fmt_pct(nr)
            cells += (f'<td class="ever-col">{v_str}</td>'
                      f'<td class="never-col">{n_str}</td><td>{smd_str}</td>')
        cells += _pooled_cell(getters)
        return f'<tr><td class="metric">{esc(label)}</td>{cells}</tr>'

    def _make_getter(bt: pd.DataFrame, variable: str, site: str, level=None):
        sub = bt[bt["variable"] == variable]
        if level is not None:
            sub = sub[sub["level"] == level]
        if sub.empty:
            return lambda group: None
        r = sub.iloc[0]
        vtype = r.get("type")
        def _get(group):
            if group == "_smd":
                return r.get("smd")
            if group == "_vtype":
                return vtype
            if group == "_mwu":
                # (U, n_vaso, n_novaso) for van Elteren pooling; only for
                # continuous variables with U exported by 03_cohort_comparison_summary.py
                t2 = sites_data.get(site, {}).get("table2", {}).get(COHORT, {})
                mwu = t2.get("mwu_stats", {}).get(variable)
                if mwu and level is None:
                    return (mwu.get("U"), mwu.get("n1"), mwu.get("n2"))
                return None
            prefix = "vaso" if group == "vaso" else "no_vaso"
            out = {
                "median": r.get(f"{prefix}_median"),
                "q25":    r.get(f"{prefix}_q25"),
                "q75":    r.get(f"{prefix}_q75"),
                "pct":    r.get(f"{prefix}_pct"),
                "mean":   r.get(f"{prefix}_mean"),
                "sd":     r.get(f"{prefix}_sd"),
                "n":      _safe_float(r.get(f"{prefix}_n")),
            }
            if vtype == "binary":
                out["denom"] = _safe_float(r.get(f"{prefix}_n"))
                out["num"]   = _extract_num(r.get(f"{prefix}_n_pct"))
            elif vtype == "categorical":
                num = _safe_float(r.get(f"{prefix}_n"))
                nv, nnv = n_by_site[site]
                den = nv if prefix == "vaso" else nnv
                out["num"], out["denom"] = num, den
                out["pct"] = (num / den * 100) if num is not None and den else None
            return out
        return _get

    rows_html = ""
    for var in CONTINUOUS_ORDER:
        label = BASELINE_LABELS.get(var, var.replace("_", " ").title())
        getters = {s: _make_getter(bt_by_site[s], var, s) for s in present}
        rows_html += _row(label, getters)
        if var == "traj_hours":
            # Stacked traj_end_reason row
            cells = ""
            for site in present:
                bt = bt_by_site[site]
                sub = bt[bt["variable"] == "traj_end_reason"]
                v_denom, n_denom = n_by_site[site]
                lines_v, lines_n = [], []
                for reason, rlabel in TRAJ_END_REASON_LABELS.items():
                    rr = sub[sub["level"] == reason]
                    if rr.empty:
                        continue
                    r = rr.iloc[0]
                    vp  = _safe_float(r.get("vaso_pct"))
                    np_ = _safe_float(r.get("no_vaso_pct"))
                    vn  = _safe_float(r.get("vaso_n"))
                    nn_ = _safe_float(r.get("no_vaso_n"))
                    lines_v.append(
                        f"{rlabel} ({vp:.1f}%, {int(vn):,}/{v_denom:,})"
                        if vp is not None and vn is not None else f"{rlabel} (—)")
                    lines_n.append(
                        f"{rlabel} ({np_:.1f}%, {int(nn_):,}/{n_denom:,})"
                        if np_ is not None and nn_ is not None else f"{rlabel} (—)")
                cells += (f'<td class="ever-col">{"<br>".join(esc(x) for x in lines_v) or "—"}</td>'
                          f'<td class="never-col">{"<br>".join(esc(x) for x in lines_n) or "—"}</td>'
                          f'<td>—</td>')
            # Pooled traj_end_reason
            pv_lines, pn_lines = [], []
            for reason, rlabel in TRAJ_END_REASON_LABELS.items():
                vp_pairs, np_pairs = [], []
                for site in pool:
                    rr = bt_by_site[site]
                    rr = rr[(rr["variable"] == "traj_end_reason") & (rr["level"] == reason)]
                    if rr.empty:
                        continue
                    r  = rr.iloc[0]
                    vd, nd = n_by_site[site]
                    vp_pairs.append((_safe_float(r.get("vaso_n")),   vd))
                    np_pairs.append((_safe_float(r.get("no_vaso_n")), nd))
                vpct, vnum, vden = pooled_prop(vp_pairs)
                npct, nnum, nden = pooled_prop(np_pairs)
                pv_lines.append(f"{rlabel} ({vpct:.1f}%, {vnum:,}/{vden:,})"
                                if vpct is not None else f"{rlabel} (—)")
                pn_lines.append(f"{rlabel} ({npct:.1f}%, {nnum:,}/{nden:,})"
                                if npct is not None else f"{rlabel} (—)")
            cells += (f'<td class="ever-col">{"<br>".join(esc(x) for x in pv_lines)}</td>'
                      f'<td class="never-col">{"<br>".join(esc(x) for x in pn_lines)}</td>'
                      f'<td>—</td><td>—</td>')
            rows_html += (f'<tr><td class="metric">End of trajectory reason</td>'
                          f'{cells}</tr>')

    for var in BINARY_ORDER:
        label = BASELINE_LABELS.get(var, var.replace("_", " ").title())
        getters = {s: _make_getter(bt_by_site[s], var, s) for s in present}
        rows_html += _row(label, getters)

    for var in CATEGORICAL_ORDER:
        base_label = BASELINE_LABELS.get(var, var.replace("_", " ").title())
        levels: list = []
        for s in present:
            levels += bt_by_site[s].loc[
                bt_by_site[s]["variable"] == var, "level"
            ].dropna().tolist()
        for level in dict.fromkeys(levels):  # de-dup, preserve order
            label = f"{base_label}: {level}"
            getters = {s: _make_getter(bt_by_site[s], var, s, level) for s in present}
            rows_html += _row(label, getters)

    return f"""<div class="table-scroll">
<table class="data-tbl">
<thead>
  <tr><th rowspan="2" class="metric">Characteristic</th>{hdr1}</tr>
  <tr>{hdr2}</tr>
</thead>
<tbody>{rows_html}</tbody>
</table></div>"""


# ── Table 1: overall Sepsis-3 characteristics (from cohort_tables.json)
# Same rows / pooling as the Sepsis-3 columns of consolidated Table 4.
_T1_CONT_VARS = [
    ("age",               "Age at NE start (yr)",                       0, ""),
    ("weight",            "Weight (kg)",                                1, ""),
    ("cci_score",         "Charlson Comorbidity Index",                 0, ""),
    ("norepinephrine",    "Norepinephrine dose (µg/kg/min)",       2, ""),
    ("nee",               "NE-equivalent dose (µg/kg/min)",        2, ""),
    ("heart_rate",        "Heart rate (bpm)",                           0, ""),
    ("mbp",               "MBP (mmHg)",                                0, ""),
    ("respiratory_rate",  "Respiratory rate (breaths/min)",             0, ""),
    ("temperature",       "Temperature (°C)",                      1, ""),
    ("gcs",               "GCS",                                        0, ""),
    ("sepsis_onset_sofa", "SOFA at NE start",                           0, ""),
    ("wbc",               "WBC (10³/µL)",                    1, ""),
    ("initial_lactate",   "Serum lactate (mmol/L)",                     1, ""),
    ("lactate_to_ne_hours", "Time from first lactate ≥2 mmol/L to NE start (h)", 1, ""),
    ("creatinine",        "Serum creatinine (mg/dL)",                   2, ""),
    ("bun",               "BUN (mg/dL)",                               0, ""),
    ("hemoglobin",        "Hemoglobin (g/dL)",                         1, ""),
    ("platelet",          "Platelet count (10³/µL)",          0, ""),
    ("bilirubin",         "Bilirubin (mg/dL)",                         1, ""),
    ("icu_los_days",      "ICU length of stay (days)",                  1, ""),
    ("hospital_los_days", "Hospital length of stay (days)",             1, ""),
    ("vaso_init_hour",    "Time to vasopressin start (hr, ever-vaso only)", 1, ""),
]
_T1_BIN_VARS = [
    ("_male",  "Sex, % Male"),
    ("ventil", "On mechanical ventilation"),
    ("rrt",    "On renal replacement therapy"),
]


def build_overall_sepsis3_table_html() -> str:
    """Overall Sepsis-3 patient characteristics by site + pooled.
    Mirrors the Sepsis-3 columns of Table 4 in the consolidated report;
    reads from cohort_tables.json → table1."""
    present = [
        s for s in SITES
        if s in sites_data
        and (sites_data[s].get("table1") or {}).get("sepsis3")
    ]
    if not present:
        return ('<div class="missing">No table1.sepsis3 in '
                'cohort_tables.json — run 02_site_summary.py at each site.</div>')

    def _t1(s):
        return sites_data[s]["table1"]["sepsis3"]

    hdr = "".join(
        f'<th style="background:{site_color(s)};color:white;">'
        f'{esc(s)} (n={_t1(s).get("n", 0):,})</th>'
        for s in present
    )
    hdr += '<th style="background:#555;color:white;">Pooled (all sites)</th>'

    rows_html = ""

    # N row
    ns = [_t1(s).get("n", 0) for s in present]
    cells = "".join(f"<td>{n:,}</td>" for n in ns)
    rows_html += (f'<tr><td class="metric">N patients</td>{cells}'
                  f'<td><strong>{sum(_pl(ns, present)):,}</strong></td></tr>')

    # Enrollment period
    cells = ""
    for s in present:
        ep = _t1(s).get("enrollment_period")
        if ep:
            lo, hi = ep["min_year"], ep["max_year"]
            cells += f"<td>{lo}–{hi}</td>" if lo != hi else f"<td>{lo}</td>"
        else:
            cells += "<td>—</td>"
    eps = [_t1(s).get("enrollment_period") for s in present
           if s in POOL_SITES and _t1(s).get("enrollment_period")]
    pool_ep = (
        f"{min(e['min_year'] for e in eps)}–{max(e['max_year'] for e in eps)}"
        if eps else "—"
    )
    rows_html += (f'<tr><td class="metric">Enrollment period</td>{cells}'
                  f'<td>{pool_ep}</td></tr>')

    # Continuous rows (same fmt as consolidated report)
    for col, label, dp, suffix in _T1_CONT_VARS:
        cells = ""
        site_stats, site_meds = [], []
        for s in present:
            b = _t1(s).get(col)
            cells += f"<td>{fmt_median_iqr(b, dp, suffix)}</td>"
            site_stats.append((
                b.get("mean") if b else None,
                b.get("sd")   if b else None,
                b.get("n")    if b else None,
            ))
            site_meds.append(b.get("median") if b else None)
        mean, sd = pooled_mean_sd(_pl(site_stats, present))
        cells += f"<td>{fmt_pooled_cont(mean, sd, _pl(site_meds, present), dp, suffix)}</td>"
        rows_html += f'<tr><td class="metric">{esc(label)}</td>{cells}</tr>'

    # Binary rows
    for col, label in _T1_BIN_VARS:
        cells = ""
        site_stats = []
        for s in present:
            b = _t1(s).get(col)
            if b and b.get("pct") is not None:
                pct = b["pct"]
                pos = b.get("pos", 0)
                n   = b.get("n", 0)
                cells += f"<td>{pct:.1f}% ({int(pos):,}/{int(n):,})</td>"
                site_stats.append((pos, n))
            else:
                cells += "<td>—</td>"
                site_stats.append((None, None))
        pct, num, den = pooled_prop(_pl(site_stats, present))
        cells += (f"<td>{pct:.1f}% ({num:,}/{den:,})</td>"
                  if pct is not None else "<td>—</td>")
        rows_html += f'<tr><td class="metric">{esc(label)}</td>{cells}</tr>'

    # Race rows
    all_cats: list = []
    seen_cats: set = set()
    for s in present:
        r = _t1(s).get("race") or {}
        for k, v in r.items():
            if v is not None and k not in seen_cats:
                all_cats.append(k)
                seen_cats.add(k)
    for cat in sorted(all_cats):
        cells = ""
        site_stats = []
        for s in present:
            r = (_t1(s).get("race") or {}).get(cat)
            total = _t1(s).get("n", 0)
            if r and r.get("n") is not None:
                n = r["n"]
                pct = n / total * 100 if total else 0
                cells += f"<td>{pct:.1f}% ({int(n):,}/{int(total):,})</td>"
                site_stats.append((n, total))
            else:
                cells += "<td>—</td>"
                site_stats.append((None, None))
        pct, num, den = pooled_prop(_pl(site_stats, present))
        cells += (f"<td>{pct:.1f}% ({num:,}/{den:,})</td>"
                  if pct is not None else "<td>—</td>")
        rows_html += f'<tr><td class="metric">Race: {esc(cat)}</td>{cells}</tr>'

    return f"""<div class="table-scroll">
<table class="data-tbl">
<thead><tr><th class="metric">Characteristic</th>{hdr}</tr></thead>
<tbody>{rows_html}</tbody>
</table></div>"""


def section2_html() -> str:
    parts = [
        '<div class="section" id="section-2">',
        '<div class="question-box"><h4>Research question</h4>'
        '<p>Who is in the cohort? What are the baseline demographics, severity of '
        'illness, and outcomes of patients meeting Sepsis-3 criteria who initiated '
        'norepinephrine?</p></div>',
    ]
    parts.append(
        table_block(
            build_overall_sepsis3_table_html(),
            "Baseline Patient Characteristics at Vasopressor Initiation (t=0), "
            "by Site — Sepsis-3 (CMS)",
            abbrevs=[
                ("SOFA", "Sequential Organ Failure Assessment"),
                ("NE", "norepinephrine"),
                ("NEE", "NE-equivalent dose, µg/kg/min"),
                ("CCI", "Charlson Comorbidity Index"),
                ("GCS", "Glasgow Coma Scale"),
                ("MBP", "mean blood pressure"),
                ("WBC", "white blood cell count"),
                ("BUN", "blood urea nitrogen"),
                ("IQR", "interquartile range"),
                ("ICU", "intensive care unit"),
            ],
            extra_note=(
                "All characteristics measured at the time of first norepinephrine "
                "administration (t=0). Values are median (IQR) for continuous variables "
                "and n (%) for binary variables. Pooled column shows combined-sample mean (SD) "
                "for continuous variables and pooled proportion (exact count pooling) for "
                "binary/categorical variables. Site medians shown below pooled mean."
            ),
        )
    )
    parts.append("</div>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# ── Table: characteristics at vasopressin initiation (table3) ─────────────────
# ─────────────────────────────────────────────────────────────────────────────

_T3_CONT_VARS = [
    ("vaso_init_hour",   "Time from NE start to vasopressin (hr)",  1, ""),
    ("norepinephrine",   "NE dose at vasopressin start (µg/kg/min)", 2, ""),
    ("nee",              "NEE at vasopressin start (µg/kg/min)",     2, ""),
    ("_n_pressors",      "Distinct pressors in prior hour",          1, ""),
    ("heart_rate",       "Heart rate (bpm)",                         0, ""),
    ("mbp",              "MBP (mmHg)",                               0, ""),
    ("mbp_min",          "Worst (lowest) MBP in the hour (mmHg)",    0, ""),
    ("respiratory_rate", "Respiratory rate (breaths/min)",           0, ""),
    ("temperature",      "Temperature (°C)",                    1, ""),
    ("gcs",              "GCS",                                      0, ""),
    ("sofa",             "SOFA",                                     0, ""),
    ("wbc",              "WBC (10³/µL)",               1, ""),
    ("lactate",          "Serum lactate (mmol/L)",                   1, ""),
    ("creatinine",       "Serum creatinine (mg/dL)",                 2, ""),
    ("bun",              "BUN (mg/dL)",                              0, ""),
    ("hemoglobin",       "Hemoglobin (g/dL)",                        1, ""),
    ("platelet",         "Platelet count (10³/µL)",     0, ""),
    ("bilirubin",        "Bilirubin (mg/dL)",                        1, ""),
]
_T3_BIN_VARS = [
    ("ventil", "On mechanical ventilation"),
    ("rrt",    "On renal replacement therapy"),
]


def build_vaso_initiation_table_html() -> str:
    """Characteristics at the hour of vasopressin initiation (ever-vaso only).
    Reads from sites_data[s]['table3']['sepsis3'] — the same data that feeds
    Table 3 in the consolidated report."""
    present = [
        s for s in SITES
        if s in sites_data
        and sites_data[s].get("definition") == "hour_before_initiation"     # old-definition sites are not mixed in
        and (sites_data[s].get("table3") or {}).get(COHORT)
        and (sites_data[s]["table3"][COHORT].get("n") or 0) > 0
    ]
    if not present:
        return ('<div class="missing">No table3.' + COHORT +
                ' in cohort_tables.json — run 02_site_summary.py at each site.</div>')

    def _t3(s):
        return sites_data[s]["table3"][COHORT]

    hdr = "".join(
        f'<th style="background:{site_color(s)};color:white;">'
        f'{esc(s)} (n={_t3(s).get("n", 0):,})</th>'
        for s in present
    )
    hdr += '<th style="background:#555;color:white;">Pooled (all sites)</th>'

    rows_html = ""

    # N row
    ns = [_t3(s).get("n", 0) for s in present]
    cells = "".join(f"<td>{n:,}</td>" for n in ns)
    rows_html += (f'<tr><td class="metric">N patients (ever-vaso)</td>{cells}'
                  f'<td><strong>{sum(_pl(ns, present)):,}</strong></td></tr>')

    # Continuous rows
    for col, label, dp, suffix in _T3_CONT_VARS:
        cells = ""
        site_stats, site_meds = [], []
        for s in present:
            b = _t3(s).get(col)
            cells += f"<td>{fmt_median_iqr(b, dp, suffix)}</td>"
            site_stats.append((
                b.get("mean") if b else None,
                b.get("sd")   if b else None,
                b.get("n")    if b else None,
            ))
            site_meds.append(b.get("median") if b else None)
        mean, sd = pooled_mean_sd(_pl(site_stats, present))
        cells += f"<td>{fmt_pooled_cont(mean, sd, _pl(site_meds, present), dp, suffix)}</td>"
        rows_html += f'<tr><td class="metric">{esc(label)}</td>{cells}</tr>'

    # Binary rows
    for col, label in _T3_BIN_VARS:
        cells = ""
        site_stats = []
        for s in present:
            b = _t3(s).get(col)
            n_total = _t3(s).get("n", 0)
            if b and b.get("pct") is not None:
                pos = b.get("pos", 0)
                cells += f"<td>{b['pct']:.1f}% ({int(pos):,}/{n_total:,})</td>"
                site_stats.append((pos, n_total))
            else:
                cells += "<td>—</td>"
                site_stats.append((None, None))
        pct, num, den = pooled_prop(_pl(site_stats, present))
        cells += (f"<td>{pct:.1f}% ({num:,}/{den:,})</td>"
                  if pct is not None else "<td>—</td>")
        rows_html += f'<tr><td class="metric">{esc(label)}</td>{cells}</tr>'

    return f"""<div class="table-scroll">
<table class="data-tbl">
<thead><tr><th class="metric">Characteristic</th>{hdr}</tr></thead>
<tbody>{rows_html}</tbody>
</table></div>"""


# ─────────────────────────────────────────────────────────────────────────────
# ── Section 3: Who gets vasopressin ──────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def section3_html() -> str:
    parts = [
        '<div class="section" id="section-3">',
        '<div class="question-box"><h4>Research question</h4>'
        '<p>Who gets vasopressin? How do patients who ever receive vasopressin '
        'differ from those who never do, and at what NE dose does vasopressin '
        'initiation occur?</p></div>',
    ]

    # KM ever/never vasopressin
    km_path = ms_png("ms_km_ever_never_vaso")
    parts.append(
        figure_block(
            img_tag(km_path, "KM ever vs never vasopressin"),
            "Kaplan-Meier Survival Curves by Vasopressin Receipt — Sepsis-3 (CMS)",
            (
                "Time-to-event curves from norepinephrine initiation (t=0). "
                "Patients who ever received vasopressin (solid line) versus those "
                "who never received vasopressin (dashed line). Shaded bands = 95% CI "
                "(Greenwood formula). Number-at-risk table below. "
                "Deaths and hospital discharge are competing events; "
                "this unadjusted plot reflects differences in both severity of illness "
                "and vasopressin prescribing practices."
            ),
            abbrevs=_ABBREVS_VASO,
        )
    )

    # Baseline by vasopressin status table — same full table as Section 2
    # (vaso | no-vaso | SMD per site + pooled); presented here to highlight
    # the ever/never contrast rather than the cohort-level description.
    parts.append(
        table_block(
            build_combined_baseline_table_html(),
            "Baseline Characteristics by Vasopressin-Initiation Status, "
            "by Site — Sepsis-3 (CMS)",
            abbrevs=[
                ("SOFA", "Sequential Organ Failure Assessment"),
                ("IQR", "interquartile range"),
                ("SMD", "standardized mean difference"),
                ("CMH", "Cochran-Mantel-Haenszel test"),
                ("ICU", "intensive care unit"),
            ],
            extra_note=(
                "Patient characteristics at t=0 stratified by whether vasopressin was "
                "ever initiated during the 120-hour observation window. "
                "Vaso = ever received vasopressin; No-vaso = never received vasopressin. "
                "Per-site SMD = standardized mean difference; pooled SMD is N-weighted "
                "across sites. Values >0.1 indicate meaningful imbalance. "
                "Pooled p-values are site-stratified and Bonferroni-uncorrected: "
                "binary/categorical variables use the CMH test (site as stratum); "
                "continuous variables use the van Elteren test (stratified "
                "Wilcoxon-Mann-Whitney, pooled from per-site U statistics) when U data "
                "are available, otherwise weighted Stouffer pooling of Welch z-statistics. "
                "Because of the large sample size, p-values should be interpreted "
                "alongside SMD rather than in isolation."
            ),
        )
    )

    # Characteristics at vasopressin initiation (table3)
    parts.append(
        table_block(
            build_vaso_initiation_table_html(),
            "Characteristics in the Hour Before Vasopressin Initiation, by Site — Sepsis-3 (CMS)",
            abbrevs=[
                ("NE", "norepinephrine"),
                ("NEE", "NE-equivalent dose, µg/kg/min"),
                ("SOFA", "Sequential Organ Failure Assessment"),
                ("GCS", "Glasgow Coma Scale"),
                ("MBP", "mean blood pressure"),
                ("WBC", "white blood cell count"),
                ("BUN", "blood urea nitrogen"),
                ("IQR", "interquartile range"),
            ],
            extra_note=(
                "Ever-vasopressin patients only (n reflects patients with vasopressin "
                "administered during the 120-hour observation window). All characteristics "
                "measured at the hour of first vasopressin dose. Distinct pressors in prior "
                "hour = number of distinct vasopressor agents active in the hour immediately "
                "before vasopressin initiation. Values are median (IQR) for continuous "
                "variables and n (%) for binary variables. Pooled column shows combined-sample "
                "mean (SD) with site medians below."
            ),
        )
    )

    # CIF by NEE bin
    cif_path = ms_png("ms_cif_by_nee_bin")
    parts.append(
        figure_block(
            img_tag(cif_path, "Cumulative incidence of vasopressin initiation by NEE bin"),
            "Cumulative Incidence of Vasopressin Initiation by Norepinephrine-Equivalent "
            "Dose Bin — Sepsis-3 (CMS)",
            (
                "Cause-specific cumulative incidence of first vasopressin dose "
                "(treating in-hospital death and hospital discharge as competing events) "
                "from norepinephrine initiation, stratified by maximum NEE dose in the "
                "pre-vasopressin period. Higher dose bins show earlier and more frequent "
                "vasopressin initiation, consistent with dose-escalation practice. "
                "Number-at-risk table below."
            ),
            abbrevs=_ABBREVS_VASO,
        )
    )

    parts.append("</div>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# ── Section 4: Pressor strategy ───────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

# Pressor drug constants (shared by table builder and plot functions)
_PRESSOR_DOSE_DRUGS  = ["epinephrine", "phenylephrine", "dopamine", "angiotensin ii"]
_PRESSOR_DOSE_LABELS = {
    "epinephrine":    "Epinephrine",
    "phenylephrine":  "Phenylephrine",
    "dopamine":       "Dopamine",
    "angiotensin ii": "Angiotensin II",
}

# Drug display labels (broader, includes NE)
_DRUG_LABELS = {
    "norepinephrine": "Norepinephrine (NE)",
    "epinephrine":    "Epinephrine",
    "phenylephrine":  "Phenylephrine",
    "dopamine":       "Dopamine",
    "angiotensin ii": "Angiotensin II",
}
_DRUG_COLORS = {
    "norepinephrine": "#4e79a7",
    "epinephrine":    "#e15759",
    "phenylephrine":  "#76b7b2",
    "dopamine":       "#59a14f",
    "angiotensin ii": "#edc948",
    "multiple":       "#b07aa1",
    "direct":         "#aaaaaa",
}

# tab20c palette slices used in Figure 7
# Blues  (indices 0-3): never-vaso survived, never-vaso died, NE-only → vaso
# Oranges (indices 4-7): NE + single other pressor (PE, EPI, DA, AngII)
# Green  (index 8):     NE + ≥2 others
_T20C = plt.cm.tab20c.colors  # 20 RGBA tuples
_STRAT_COLORS = {
    "ne_only_survived": _T20C[0],   # darkest blue
    "ne_only_died":     _T20C[2],   # lighter blue (clearly distinct)
    "direct":           _T20C[1],   # medium blue  (NE-only → vaso)
    "two_pe":           _T20C[4],   # dark orange
    "two_epi":          _T20C[5],   # medium-dark orange
    "two_da":           _T20C[6],   # medium-light orange
    "two_ang":          _T20C[7],   # light orange
    "three_plus":       _T20C[8],   # green
}


# ── Pressor strategy x vasopressin receipt x outcome ─────────────────────────
# Colour encodes the pressor combination; hatch encodes the block. Mid-tone colours
# (seaborn "deep") are used deliberately so BOTH a black and a white hatch stay visible on
# every segment -- pale fills lose a white hatch and dark fills lose a black one.
_PS_COMBO_COLORS = {
    "NE only":             "#4c72b0",
    "NE + phenylephrine":  "#dd8452",
    "NE + epinephrine":    "#55a868",
    "NE + dopamine":       "#c44e52",
    "NE + >=2 others":     "#8172b3",
}
_PS_COMBO_ORDER = ["NE only", "NE + phenylephrine", "NE + epinephrine",
                   "NE + dopamine", "NE + >=2 others"]
_PS_COMBO_LABEL = {
    "NE only":            "NE only",
    "NE + phenylephrine": "NE + phenylephrine",
    "NE + epinephrine":   "NE + epinephrine",
    "NE + dopamine":      "NE + dopamine",
    "NE + >=2 others":    "NE + \u22652 other pressors",
}
# (vaso_group, outcome) -> (hatch, hatch colour, label). Stripes vs dots separates
# vasopressin from no vasopressin; white vs black hatch separates survived from died.
_PS_BLOCKS = [
    ("vasopressin",    "survived", "///", "white", "Vasopressin \u2014 survived"),
    ("vasopressin",    "died",     "///", "black", "Vasopressin \u2014 died"),
    ("no_vasopressin", "survived", "...", "white", "No vasopressin \u2014 survived"),
    ("no_vasopressin", "died",     "...", "black", "No vasopressin \u2014 died"),
]


def _load_pressor_strategy_crosstab(fname: str = "pressor_strategy_outcome_crosstab.csv") -> dict:
    """{site: {(vaso_group, outcome, combination): n}} plus a pooled entry.

    fname selects a dose-floor variant written by 04; the restricted variants hold the
    same columns over a subset of patients, so everything downstream is unchanged.
    """
    out, totals = {}, {}
    for st in SITES:
        d = _read_epi_csv(st, fname)
        if d is None or d.empty:
            print(f"  strategy bars: {st} has no {fname} "
                  "(re-run 04 at that site) - site omitted")
            continue
        cells = {}
        for _, r in d.iterrows():
            n = _safe_float(r.get("n_patients"))
            cells[(str(r["vaso_group"]), str(r["outcome"]), str(r["combination"]))] = n or 0.0
        out[st] = cells
        totals[st] = _safe_float(d.iloc[0].get("n_all_ne_initiating")) or sum(cells.values())
    if not out:
        return {}
    pooled = {}
    for st, cells in out.items():
        if st in NOT_POOLED:
            continue
        for k, v in cells.items():
            pooled[k] = pooled.get(k, 0.0) + v
    if pooled:
        out["Pooled"] = pooled
        totals["Pooled"] = sum(totals[st] for st in out if st not in NOT_POOLED and st != "Pooled")
    return {"cells": out, "totals": totals}


# Marker per site for the paired slope plot, so overplotted pairs can still be told apart.
_PS_SITE_MARKERS = ["o", "s", "^", "D", "v", "P", "*", "X"]


# Which dimension of the crosstab a paired slope plot splits on. The other dimension is
# summed over, so each side is a share within its own group and both sides total 100%.
_PS_PAIRINGS = {
    "vaso": {
        "levels": ("no_vasopressin", "vasopressin"),
        "axis": 0,                                   # position of the level in the cell key
        "xlabels": ("No vasopressin", "Received vasopressin"),
        "stem": "fig_pressor_strategy_slope.png",
        "subtitle": "Each line = one pressor combination at one site",
    },
    "outcome": {
        "levels": ("survived", "died"),
        "axis": 1,
        "xlabels": ("Survived", "Died"),
        "stem": "fig_pressor_strategy_slope_outcome.png",
        "subtitle": "Each line = one pressor combination at one site",
    },
}


# Outcome colours for the NE-only figure. Survived/died is the only dimension this figure
# encodes by colour, so these are deliberately far apart rather than palette-adjacent.
_NE_ONLY_COLORS = {"survived": "#4c72b0", "died": "#c44e52"}


def _plot_ne_only_outcome() -> Path:
    """Vasopressin receipt and outcome among the NE-only patients alone.

    NE only accounts for ~85% of norepinephrine-initiating patients at every site, so in the
    combination-coloured figures it swallows the bar and the survived/died split gets pushed
    into hatch, where it is unreadable. This figure drops the other four combinations and
    spends the whole axis on the 2x2 that actually varies: vasopressin received (above zero)
    or not (below), survived or died.

    Deaths are stacked against the axis on both sides, so the band straddling zero is the
    total death burden and the two halves can be compared directly. Percentages are of each
    site's NE-only patients, so the two halves sum to 100%.

    The mortality difference between the halves is confounded by indication and is not a
    treatment effect: escalating to vasopressin on norepinephrine alone marks a patient whose
    shock kept worsening, and receipt also requires surviving long enough to receive it. The
    adjusted comparison is the discrete-time hazard model, not this figure.
    """
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    out = PAPER_PLOTS / _sfx("fig_ne_only_outcome.png")

    data = _load_pressor_strategy_crosstab()
    if not data:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.text(0.5, 0.5, "No crosstab available\n(re-run 04 at each site)", transform=ax.transAxes,
                ha="center", va="center", fontsize=13, color="#888")
        ax.set_axis_off()
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved {out.name} (placeholder)")
        return out

    cells, totals = data["cells"], data["totals"]
    sites = [x for x in SITES if x in cells] + (["Pooled"] if "Pooled" in cells else [])

    def _n(st, vg, oc):
        return cells[st].get((vg, oc, "NE only"), 0.0)

    # Denominator is the site's NE-only patients, not all NE initiators, so the two halves
    # of each bar sum to 100% and sites with different combination mixes stay comparable.
    ne_tot = {st: sum(_n(st, vg, oc) for vg in ("vasopressin", "no_vasopressin")
                      for oc in ("survived", "died")) for st in sites}
    sites = [st for st in sites if ne_tot.get(st, 0.0) > 0]
    if not sites:
        return out

    fig, ax = plt.subplots(figsize=(max(8.4, 1.85 * len(sites) + 4.2), 7.0))
    for xi, st in enumerate(sites):
        tot = ne_tot[st]
        for vg, sign in (("vasopressin", 1.0), ("no_vasopressin", -1.0)):
            y0 = 0.0
            # died first so it sits against the axis on both sides
            for oc in ("died", "survived"):
                v = 100.0 * _n(st, vg, oc) / tot
                if v <= 0:
                    continue
                ax.bar(xi, sign * v, bottom=y0, width=0.58, color=_NE_ONLY_COLORS[oc],
                       edgecolor="white", linewidth=0.8, zorder=3)
                ax.text(xi, y0 + sign * v / 2, f"{v:.0f}%", ha="center", va="center",
                        fontsize=10, color="white", fontweight="bold", zorder=5)
                y0 += sign * v
            # in-group mortality, which is the comparison the figure is for
            half_n = sum(_n(st, vg, o) for o in ("survived", "died"))
            if half_n > 0:
                mort = 100.0 * _n(st, vg, "died") / half_n
                ax.text(xi, y0 + sign * 2.0, f"{mort:.0f}% died",
                        ha="center", va="bottom" if sign > 0 else "top",
                        fontsize=9.5, fontweight="bold", color="#333333", zorder=5)

    ax.axhline(0, color="black", linewidth=1.8, zorder=6)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels(
        [f"{st}\n(NE only n={int(ne_tot[st]):,};\n{100.0 * ne_tot[st] / (totals.get(st) or ne_tot[st]):.0f}% of NE initiators)"
         for st in sites], fontsize=9.5)
    ax.set_ylabel("Percent of the site's NE-only patients (%)", fontsize=11)
    _lim = 12 + max(max(100.0 * sum(_n(st, vg, o) for o in ("survived", "died")) / ne_tot[st]
                        for st in sites for vg in ("vasopressin", "no_vasopressin")), 1.0)
    ax.set_ylim(-_lim, _lim)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _pos: f"{abs(t):.0f}"))
    ax.set_title("Vasopressin Receipt and In-Hospital Mortality Among NE-Only Patients",
                 fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.46, _lim * 0.95, "received vasopressin", fontsize=9.5, color="#333333",
            fontweight="bold", va="top")
    ax.text(-0.46, -_lim * 0.95, "no vasopressin", fontsize=9.5, color="#333333",
            fontweight="bold", va="bottom")

    handles = [Patch(facecolor=_NE_ONLY_COLORS[o], edgecolor="white", label=o.capitalize())
               for o in ("survived", "died")]
    leg = ax.legend(handles=handles, title="In-hospital outcome", fontsize=9.5,
                    title_fontsize=10, loc="upper left", bbox_to_anchor=(1.01, 1),
                    borderaxespad=0, framealpha=0.95, edgecolor="#ccc")
    fig.subplots_adjust(left=0.10, right=0.78, top=0.91, bottom=0.13)
    fig.savefig(out, dpi=150, bbox_inches="tight", bbox_extra_artists=[leg])
    plt.close(fig)
    print(f"  Saved {out.name}  ({len(sites)} sites, NE-only n={int(sum(ne_tot[s] for s in sites if s != 'Pooled')):,})")
    return out


def _plot_pressor_strategy_paired_stack(include_outcome: bool = False,
                                        nee_min: float | None = None) -> Path:
    """Stacked bar with each combination's vasopressin pair kept together.

    Segments run bottom to top as consecutive pairs -- for each pressor combination, the
    patients who received vasopressin then the patients who did not -- so the +/- vasopressin
    comparison for a given combination sits side by side in the stack instead of being split
    across two halves of the bar. Colour encodes the combination and hatch encodes
    vasopressin receipt (plain = received, black diagonal stripes = did not).

    include_outcome=True splits each of those into survived then died, adding a dotted hatch
    for deaths. That doubles the segment count to 20 and is hard to read; it is off by
    default and kept only so the variant can be produced without new code.

    nee_min restricts to patients whose peak NEE before the vasopressin decision exceeded
    that dose, reading the matching crosstab variant written by 04. The figure carries no
    title: the cohort restriction is not visible in the bars, so it has to be stated in the
    caption, and a title would only duplicate half of it.
    """
    from matplotlib.patches import Patch
    # matches the variant filenames written by 04: 0.15 -> "nee015"
    _tag = "" if nee_min is None else "_nee" + f"{nee_min:g}".replace("0.", "0")
    out = PAPER_PLOTS / _sfx("fig_pressor_strategy_paired_stack"
                             + ("_outcome" if include_outcome else "") + _tag + ".png")

    data = _load_pressor_strategy_crosstab(
        "pressor_strategy_outcome_crosstab.csv" if nee_min is None
        else "pressor_strategy_outcome_crosstab" + _tag + ".csv")
    if not data:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No crosstab available\n(re-run 04 at each site)", transform=ax.transAxes,
                ha="center", va="center", fontsize=13, color="#888")
        ax.set_axis_off()
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved {out.name} (placeholder)")
        return out

    cells, totals = data["cells"], data["totals"]
    sites = [x for x in SITES if x in cells] + (["Pooled"] if "Pooled" in cells else [])

    # (vaso_group, outcome-or-None, hatch, hatch colour) in stacking order within a combination
    if include_outcome:
        layers = [("vasopressin", "survived", "", "none"),
                  ("vasopressin", "died", "...", "black"),
                  ("no_vasopressin", "survived", "///", "black"),
                  ("no_vasopressin", "died", "xxx", "black")]
    else:
        layers = [("vasopressin", None, "", "none"),
                  ("no_vasopressin", None, "///", "black")]

    def _pct(st, vg, oc, c):
        tot = totals.get(st) or 1.0
        if oc is None:
            n = sum(cells[st].get((vg, o, c), 0.0) for o in ("survived", "died"))
        else:
            n = cells[st].get((vg, oc, c), 0.0)
        return 100.0 * n / tot

    combos = [c for c in _PS_COMBO_ORDER
              if any(_pct(st, vg, oc, c) > 0 for st in sites for vg, oc, _h, _hc in layers)]

    with plt.rc_context({"hatch.linewidth": 0.7}):
        fig, ax = plt.subplots(figsize=(max(8.6, 1.9 * len(sites) + 4.6), 7.2))
        for xi, st in enumerate(sites):
            y0 = 0.0
            for c in combos:
                pair_start = y0
                for vg, oc, hatch, hcol in layers:
                    v = _pct(st, vg, oc, c)
                    if v <= 0:
                        continue
                    ax.bar(xi, v, bottom=y0, width=0.6, color=_PS_COMBO_COLORS[c],
                           edgecolor=(hcol if hcol != "none" else "white"),
                           linewidth=0.0 if hcol != "none" else 0.5,
                           hatch=hatch or None, zorder=3)
                    if v >= 4:
                        ax.text(xi, y0 + v / 2, f"{v:.0f}", ha="center", va="center",
                                fontsize=8, color="white", fontweight="bold", zorder=5)
                    y0 += v
                # thin rule closing each combination's pair, so the pairs read as groups
                if y0 > pair_start and c != combos[-1]:
                    ax.plot([xi - 0.3, xi + 0.3], [y0, y0], color="black", linewidth=1.4,
                            solid_capstyle="butt", zorder=6)

        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels([f"{st}\n(n={int(totals.get(st) or 0):,})" for st in sites], fontsize=10)
        ax.set_ylabel("Percent of NE-initiating patients (%)" if nee_min is None
                      else f"Percent of patients with peak pre-vasopressin NEE > {nee_min:g} (%)",
                      fontsize=11)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        colour_handles = [Patch(facecolor=_PS_COMBO_COLORS[c], edgecolor="white",
                                label=_PS_COMBO_LABEL.get(c, c)) for c in combos]
        if include_outcome:
            pat_labels = [("", "none", "Vasopressin \u2014 survived"),
                          ("...", "black", "Vasopressin \u2014 died"),
                          ("///", "black", "No vasopressin \u2014 survived"),
                          ("xxx", "black", "No vasopressin \u2014 died")]
        else:
            pat_labels = [("", "none", "Received vasopressin"),
                          ("///", "black", "No vasopressin")]
        pat_handles = [Patch(facecolor="#bbbbbb",
                             edgecolor=(hc if hc != "none" else "white"),
                             hatch=h or None, label=lab) for h, hc, lab in pat_labels]
        leg1 = ax.legend(handles=colour_handles, title="Pressor combination before vasopressin",
                         fontsize=9, title_fontsize=9.5, loc="upper left",
                         bbox_to_anchor=(1.02, 1), borderaxespad=0,
                         framealpha=0.95, edgecolor="#ccc")
        ax.add_artist(leg1)
        leg2 = ax.legend(handles=pat_handles, title="Vasopressin receipt",
                         fontsize=9, title_fontsize=9.5, loc="lower left",
                         bbox_to_anchor=(1.02, 0), borderaxespad=0,
                         framealpha=0.95, edgecolor="#ccc")
        fig.subplots_adjust(left=0.09, right=0.70, top=0.90, bottom=0.10)
        fig.savefig(out, dpi=150, bbox_inches="tight", bbox_extra_artists=[leg1, leg2])
        plt.close(fig)
    print(f"  Saved {out.name}  ({len(sites)} bars, {len(combos)} combinations, "
          f"{len(layers)} layers each)")
    return out


def _plot_pressor_strategy_slope(pair_by: str = "vaso") -> Path:
    """Paired slope plot of pressor combination share, split on one crosstab dimension.

    pair_by="vaso"    -> no vasopressin (left) vs received vasopressin (right), summed over outcome
    pair_by="outcome" -> survived (left) vs died (right), summed over vasopressin receipt

    One connected pair per site x pressor combination. Colour encodes the combination and
    marker encodes the site; pairs are nudged horizontally per site so overlapping points
    stay separable. The y value is the combination's share WITHIN each side, so both sides
    sum to 100% and a flat line means the pressor mix does not differ between the two
    groups -- which is what the paired form is for.

    The axis is broken when needed: "NE only" accounts for ~80-88% of each group while the
    other combinations are all under 10%, so a single continuous axis would leave the
    middle two-thirds of the panel empty and squash the four minority combinations.
    """
    from matplotlib.lines import Line2D
    cfg = _PS_PAIRINGS[pair_by]
    out = PAPER_PLOTS / _sfx(cfg["stem"])

    data = _load_pressor_strategy_crosstab()
    if not data:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "No crosstab available\n(re-run 04 at each site)", transform=ax.transAxes,
                ha="center", va="center", fontsize=13, color="#888")
        ax.set_axis_off()
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved {out.name} (placeholder)")
        return out

    cells = data["cells"]
    sites = [x for x in SITES if x in cells] + (["Pooled"] if "Pooled" in cells else [])
    smark = {st: _PS_SITE_MARKERS[i % len(_PS_SITE_MARKERS)] for i, st in enumerate(sites)}
    lv_l, lv_r = cfg["levels"]
    _ax = cfg["axis"]

    def _n(st, level, c):
        """Patients at this site in `level` with combination c, summed over the other axis."""
        tot = 0.0
        for (vg, oc, cc), v in cells[st].items():
            if cc != c:
                continue
            if (vg if _ax == 0 else oc) == level:
                tot += v
        return tot

    grp_tot = {(st, lv): sum(_n(st, lv, c) for c in _PS_COMBO_ORDER)
               for st in sites for lv in (lv_l, lv_r)}
    combos = [c for c in _PS_COMBO_ORDER
              if any(_n(st, lv, c) > 0 for st in sites for lv in (lv_l, lv_r))]

    pairs = []
    for st in sites:
        for c in combos:
            tl = grp_tot.get((st, lv_l)) or 1.0
            tr = grp_tot.get((st, lv_r)) or 1.0
            yl = 100.0 * _n(st, lv_l, c) / tl
            yr = 100.0 * _n(st, lv_r, c) / tr
            if yl > 0 or yr > 0:
                pairs.append((c, st, yl, yr))
    if not pairs:
        return out

    ys = [y for _c, _s, a, b in pairs for y in (a, b)]
    lo_hi = max([y for y in ys if y < 50] or [10.0])
    hi_lo = min([y for y in ys if y >= 50] or [80.0])
    split = any(y >= 50 for y in ys) and any(y < 50 for y in ys)

    if split:
        fig, (ax_hi, ax_lo) = plt.subplots(
            2, 1, figsize=(10.2, 7.6), sharex=True,
            gridspec_kw={"height_ratios": [1.0, 1.6], "hspace": 0.07})
        axes = [ax_hi, ax_lo]
    else:
        fig, ax_lo = plt.subplots(figsize=(10.2, 7.2))
        ax_hi, axes = None, [ax_lo]

    for ax in axes:
        for si, st in enumerate(sites):
            dx = (si - (len(sites) - 1) / 2) * 0.035
            for c, st2, yl, yr in pairs:
                if st2 != st:
                    continue
                col = _PS_COMBO_COLORS[c]
                ax.plot([0 + dx, 1 + dx], [yl, yr], color=col, linewidth=1.3, alpha=0.75, zorder=3)
                for xx, yy in ((0 + dx, yl), (1 + dx, yr)):
                    ax.plot([xx], [yy], marker=smark[st], color=col, markersize=7,
                            markeredgecolor="white", markeredgewidth=0.8, linestyle="None", zorder=4)
        ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.8, zorder=0)
        ax.set_xlim(-0.22, 1.22)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    if split:
        ax_hi.set_ylim(max(0.0, hi_lo - 5), min(100.0, max(ys) + 4))
        ax_lo.set_ylim(0, lo_hi + 2)
        ax_hi.spines["bottom"].set_visible(False)
        ax_hi.tick_params(axis="x", length=0)
        _kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=8, linestyle="none",
                   color="#555555", mec="#555555", mew=1.1, clip_on=False)
        ax_hi.plot([0], [0], transform=ax_hi.transAxes, **_kw)
        ax_lo.plot([0], [1], transform=ax_lo.transAxes, **_kw)
        fig.text(0.035, 0.52, "Percent of that group's patients (%)", rotation=90,
                 va="center", ha="center", fontsize=11)
        _title_ax = ax_hi
    else:
        ax_lo.set_ylim(bottom=0)
        ax_lo.set_ylabel("Percent of that group's patients (%)", fontsize=11)
        _title_ax = ax_lo
    ax_lo.set_xticks([0, 1])
    ax_lo.set_xticklabels(list(cfg["xlabels"]), fontsize=11)

    _title_ax.set_title("Pressor Combination Before Vasopressin: Paired by "
                        f"{'Vasopressin Receipt' if pair_by == 'vaso' else 'Outcome'}\n"
                        + cfg["subtitle"], fontsize=12, fontweight="bold")

    combo_handles = [Line2D([0], [0], color=_PS_COMBO_COLORS[c], linewidth=3,
                            label=_PS_COMBO_LABEL.get(c, c)) for c in combos]
    site_handles = [Line2D([0], [0], marker=smark[st], color="#555555", linestyle="None",
                           markersize=7, markeredgecolor="white", label=st) for st in sites]
    leg1 = axes[0].legend(handles=combo_handles, title="Pressor combination",
                          fontsize=9, title_fontsize=9.5, loc="upper left",
                          bbox_to_anchor=(1.02, 1), borderaxespad=0,
                          framealpha=0.95, edgecolor="#ccc")
    axes[0].add_artist(leg1)
    leg2 = axes[-1].legend(handles=site_handles, title="Site", fontsize=9, title_fontsize=9.5,
                           loc="lower left", bbox_to_anchor=(1.02, 0), borderaxespad=0,
                           framealpha=0.95, edgecolor="#ccc")
    fig.subplots_adjust(left=0.11, right=0.70, top=0.90, bottom=0.09)
    # bbox_extra_artists: legends anchored outside the axes are not part of the axes
    # bounding box, so bbox_inches="tight" clips their right edge otherwise.
    fig.savefig(out, dpi=150, bbox_inches="tight", bbox_extra_artists=[leg1, leg2])
    plt.close(fig)
    print(f"  Saved {out.name}  ({len(sites)} sites x {len(combos)} combinations"
          f"{'; broken axis' if split else ''})")
    return out


def _plot_pressor_strategy_vaso_bars() -> Path:
    """Diverging bars: vasopressin above zero, no vasopressin below, outcome collapsed.

    Companion to _plot_pressor_strategy_outcome_bars. Dropping the survived/died dimension
    leaves one bar per site, so position carries vasopressin receipt and colour carries the
    pressor combination with nothing else competing. The two halves sum to 100% per site.
    """
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter
    out = PAPER_PLOTS / _sfx("fig_pressor_strategy_vaso_bars.png")

    data = _load_pressor_strategy_crosstab()
    if not data:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No crosstab available\n(re-run 04 at each site)", transform=ax.transAxes,
                ha="center", va="center", fontsize=13, color="#888")
        ax.set_axis_off()
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved {out.name} (placeholder)")
        return out

    cells, totals = data["cells"], data["totals"]
    sites = [x for x in SITES if x in cells] + (["Pooled"] if "Pooled" in cells else [])

    def _pct(st, vg, c):
        """Percent of this site's NE-initiating patients, summed over outcome."""
        tot = totals.get(st) or 1.0
        n = sum(cells[st].get((vg, oc, c), 0.0) for oc in ("survived", "died"))
        return 100.0 * n / tot

    combos = [c for c in _PS_COMBO_ORDER
              if any(_pct(st, vg, c) > 0 for st in sites
                     for vg in ("vasopressin", "no_vasopressin"))]

    fig, ax = plt.subplots(figsize=(max(8.5, 1.9 * len(sites) + 4.5), 6.8))
    for xi, st in enumerate(sites):
        for vg, sign in (("vasopressin", 1.0), ("no_vasopressin", -1.0)):
            y0 = 0.0
            for c in combos:
                v = _pct(st, vg, c)
                if v <= 0:
                    continue
                ax.bar(xi, sign * v, bottom=y0, width=0.56,
                       color=_PS_COMBO_COLORS[c], edgecolor="white", linewidth=0.6, zorder=3)
                if v >= 3.0:
                    ax.text(xi, y0 + sign * v / 2, f"{v:.0f}", ha="center", va="center",
                            fontsize=8.5, color="white", fontweight="bold", zorder=5)
                y0 += sign * v
            if abs(y0) > 0.5:
                ax.text(xi, y0 + sign * 1.5, f"{abs(y0):.0f}%", ha="center",
                        va="bottom" if sign > 0 else "top", fontsize=9,
                        fontweight="bold", color="#333333", zorder=5)

    ax.axhline(0, color="black", linewidth=1.6, zorder=6)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels([f"{st}\n(n={int(totals.get(st) or 0):,})" for st in sites], fontsize=10)
    ax.set_ylabel("Percent of NE-initiating patients\n(received vasopressin above, did not below)",
                  fontsize=11)
    _lim = 8 + max(
        max(abs(sum(sign * _pct(st, vg, c) for c in combos))
            for st in sites for vg, sign in (("vasopressin", 1.0), ("no_vasopressin", -1.0))),
        1.0,
    )
    ax.set_ylim(-_lim, _lim)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _pos: f"{abs(t):.0f}"))
    ax.set_title("Pressor Strategy by Vasopressin Receipt, Among All NE-Initiating Patients",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.42, _lim * 0.93, "received vasopressin", fontsize=9, color="#333333",
            fontweight="bold", va="top")
    ax.text(-0.42, -_lim * 0.93, "no vasopressin", fontsize=9, color="#333333",
            fontweight="bold", va="bottom")

    handles = [Patch(facecolor=_PS_COMBO_COLORS[c], edgecolor="white",
                     label=_PS_COMBO_LABEL.get(c, c)) for c in combos]
    ax.legend(handles=handles, title="Pressor combination before vasopressin",
              fontsize=9, title_fontsize=9.5, loc="upper left", bbox_to_anchor=(1.01, 1),
              borderaxespad=0, framealpha=0.95, edgecolor="#ccc")
    fig.subplots_adjust(left=0.11, right=0.74, top=0.92, bottom=0.11)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}  ({len(sites)} sites, {len(combos)} combinations)")
    return out


def _plot_pressor_strategy_outcome_bars() -> Path:
    """Diverging grouped bars: survived above zero, died below zero.

    Three things need to be visible at once -- pressor combination, whether vasopressin was
    received, and whether the patient survived. Encoding all three with colour plus two
    hatch dimensions was unreadable, so outcome moves to position (above vs below zero) and
    vasopressin receipt moves to bar position (left vs right of each site), leaving colour
    to carry the combination alone. Bar heights are percentages of that site's
    NE-initiating patients, so the four quadrants still sum to 100% per site.
    """
    from matplotlib.patches import Patch
    out = PAPER_PLOTS / _sfx("fig_pressor_strategy_outcome_bars.png")

    data = _load_pressor_strategy_crosstab()
    if not data:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No crosstab available\n(re-run 04 at each site)", transform=ax.transAxes,
                ha="center", va="center", fontsize=13, color="#888")
        ax.set_axis_off()
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved {out.name} (placeholder)")
        return out

    cells, totals = data["cells"], data["totals"]
    sites = [x for x in SITES if x in cells] + (["Pooled"] if "Pooled" in cells else [])
    combos = [c for c in _PS_COMBO_ORDER
              if any(cells[st].get((vg, oc, c), 0) > 0
                     for st in sites for vg in ("vasopressin", "no_vasopressin")
                     for oc in ("survived", "died"))]

    W = 0.34
    fig, ax = plt.subplots(figsize=(max(9.0, 2.5 * len(sites) + 4.0), 7.0))
    for xi, st in enumerate(sites):
        tot = totals.get(st) or 1.0
        for gi, vg in enumerate(("vasopressin", "no_vasopressin")):
            xpos = xi + (gi - 0.5) * (W + 0.04)
            for oc, sign in (("survived", 1.0), ("died", -1.0)):
                y0 = 0.0
                for c in combos:
                    v = 100.0 * cells[st].get((vg, oc, c), 0.0) / tot
                    if v <= 0:
                        continue
                    ax.bar(xpos, sign * v, bottom=y0, width=W,
                           color=_PS_COMBO_COLORS[c], edgecolor="white", linewidth=0.6, zorder=3)
                    if v >= 3.5:
                        ax.text(xpos, y0 + sign * v / 2, f"{v:.0f}", ha="center", va="center",
                                fontsize=8, color="white", fontweight="bold", zorder=5)
                    y0 += sign * v
                # block total at the end of each half
                if abs(y0) > 0.5:
                    ax.text(xpos, y0 + sign * 1.4, f"{abs(y0):.0f}%", ha="center",
                            va="bottom" if sign > 0 else "top", fontsize=8.5,
                            fontweight="bold", color="#333333", zorder=5)

    # which bar is which
    for xi, st in enumerate(sites):
        for gi, lab in enumerate(("vaso", "no vaso")):
            ax.annotate(lab, xy=(xi + (gi - 0.5) * (W + 0.04), 0), xycoords=("data", "data"),
                        xytext=(0, 0), textcoords="offset points", ha="center", va="center",
                        fontsize=7.5, color="#333333", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#bbbbbb", lw=0.5))

    ax.axhline(0, color="black", linewidth=1.6, zorder=6)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels([f"{st}\n(n={int(totals.get(st) or 0):,})" for st in sites], fontsize=10)
    ax.set_ylabel("Percent of NE-initiating patients\n(survived above, died below)", fontsize=11)
    _lim = 5 + max(
        max(abs(sum(100.0 * cells[st].get((vg, oc, c), 0.0) / (totals.get(st) or 1.0)
                    for c in combos))
            for st in sites for vg in ("vasopressin", "no_vasopressin") for oc in ("survived", "died")),
        1.0,
    )
    ax.set_ylim(-_lim, _lim)
    # Show magnitudes on both halves. A FuncFormatter rather than set_yticklabels, which
    # pins labels to whatever ticks existed at call time and silently mislabels the axis if
    # matplotlib later relocates them.
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _pos: f"{abs(t):.0f}"))
    ax.set_title("Pressor Strategy by Vasopressin Receipt and Outcome, "
                 "Among All NE-Initiating Patients",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.2, linestyle="--", linewidth=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = [Patch(facecolor=_PS_COMBO_COLORS[c], edgecolor="white",
                     label=_PS_COMBO_LABEL.get(c, c)) for c in combos]
    ax.legend(handles=handles, title="Pressor combination before vasopressin",
              fontsize=9, title_fontsize=9.5, loc="upper left", bbox_to_anchor=(1.01, 1),
              borderaxespad=0, framealpha=0.95, edgecolor="#ccc")
    fig.subplots_adjust(left=0.10, right=0.74, top=0.92, bottom=0.11)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}  ({len(sites)} sites x 2 bars, {len(combos)} combinations)")
    return out


def _plot_pressor_strategy_bars() -> Path:
    """
    Stacked bar chart: all NE-initiating patients by pressor strategy, per site + pooled.

    Bottom two segments (blues) = never-vasopressin patients, split by outcome.
    Middle blue = NE-only patients who eventually received vasopressin (direct).
    Orange segments = NE + single other pressor before vasopressin.
    Green = NE + ≥2 other pressors before vasopressin.
    """
    out = PAPER_PLOTS / f"fig_pressor_strategy_bars{SUFFIX}.png"

    _pool_keys = [
        "n_total", "ne_only_survived", "ne_only_died",
        "direct", "two_epi", "two_pe", "two_da", "two_ang", "three_plus",
    ]

    site_data = {}
    for s in SITES:
        cnt_df   = _read_epi_csv(s, "pressor_count_distribution.csv")
        combo_df = _read_epi_csv(s, "pressor_combo_breakdown.csv")
        nv_df    = _read_epi_csv(s, "never_vaso_mortality.csv")
        if cnt_df is None or combo_df is None:
            continue

        # Ever-vaso breakdown (patients with ≥1 pre-vasopressin feature hour)
        n_ever_vaso = _safe_float(cnt_df.iloc[0].get("n_total"))
        if n_ever_vaso is None or n_ever_vaso == 0:
            continue
        n_direct_row  = cnt_df[cnt_df["n_pressors"] == 1]
        n_direct      = _safe_float(n_direct_row.iloc[0]["n_patients"]) if not n_direct_row.empty else 0
        n_two_row     = cnt_df[cnt_df["n_pressors"] == 2]
        n_2           = _safe_float(n_two_row.iloc[0]["n_patients"]) if not n_two_row.empty else 0
        n_three_plus  = max(0, n_ever_vaso - (n_direct or 0) - (n_2 or 0))

        combo2   = combo_df[combo_df["n_pressors"] == 2]
        drug_ns  = {}
        for _, row in combo2.iterrows():
            drug = str(row["drug"])
            n_w  = _safe_float(row["n_with_drug"])
            if n_w is not None:
                drug_ns[drug] = n_w

        # Never-vaso breakdown (survived vs died).
        # Primary source: never_vaso_mortality.csv (written by 04_epi_analysis.py).
        # Fallback: baseline_table1.csv (hospital_death row), available at all sites
        # without re-running the pipeline.
        nv_survived = nv_died = 0
        if nv_df is not None and not nv_df.empty:
            nv_survived = _safe_float(nv_df.iloc[0].get("n_survived")) or 0
            nv_died     = _safe_float(nv_df.iloc[0].get("n_died"))     or 0
        else:
            bl_df = _read_site_csv(s, "baseline_table1.csv")
            if bl_df is not None:
                hd = bl_df[bl_df["variable"] == "hospital_death"]
                if not hd.empty:
                    n_nv      = _safe_float(hd.iloc[0].get("no_vaso_n"))  or 0
                    pct_died  = _safe_float(hd.iloc[0].get("no_vaso_pct")) or 0
                    nv_died     = round(n_nv * pct_died / 100)
                    nv_survived = round(n_nv) - nv_died

        n_total = n_ever_vaso + nv_survived + nv_died

        site_data[s] = {
            "n_total":        n_total,
            "ne_only_survived": nv_survived,
            "ne_only_died":     nv_died,
            "direct":           n_direct or 0,
            "two_epi":          drug_ns.get("epinephrine",    0),
            "two_pe":           drug_ns.get("phenylephrine",  0),
            "two_da":           drug_ns.get("dopamine",       0),
            "two_ang":          drug_ns.get("angiotensin ii", 0),
            "three_plus":       n_three_plus,
        }

    if not site_data:
        return out

    pool = {k: 0.0 for k in _pool_keys}
    for _s, d in site_data.items():
        if _s in NOT_POOLED:
            continue
        for k in _pool_keys:
            pool[k] += d.get(k, 0)
    site_data["Pooled"] = pool
    all_sites = list(site_data.keys())

    # Bottom-to-top: never-vaso survived → never-vaso died → NE-only→vaso →
    #                NE+PE → NE+EPI → NE+DA → NE+AngII → NE+≥2
    categories = [
        ("ne_only_survived", "NE only — survived (no vasopressin)",        _STRAT_COLORS["ne_only_survived"]),
        ("ne_only_died",     "NE only — died (no vasopressin)",             _STRAT_COLORS["ne_only_died"]),
        ("direct",           "NE only → vasopressin",                       _STRAT_COLORS["direct"]),
        ("two_pe",           "NE + Phenylephrine → vasopressin",            _STRAT_COLORS["two_pe"]),
        ("two_epi",          "NE + Epinephrine → vasopressin",              _STRAT_COLORS["two_epi"]),
        ("two_da",           "NE + Dopamine → vasopressin",                 _STRAT_COLORS["two_da"]),
        ("two_ang",          "NE + Angiotensin II → vasopressin",           _STRAT_COLORS["two_ang"]),
        ("three_plus",       "NE + ≥2 other pressors → vasopressin",       _STRAT_COLORS["three_plus"]),
    ]

    fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(all_sites)), 5.5))
    x       = np.arange(len(all_sites))
    bottoms = np.zeros(len(all_sites))

    for key, label, color in categories:
        vals = np.array([
            site_data[s].get(key, 0) / max(site_data[s]["n_total"], 1) * 100
            for s in all_sites
        ])
        ax.bar(x, vals, bottom=bottoms, color=color, label=label, width=0.65, edgecolor="white")
        for xi, (v, b) in enumerate(zip(vals, bottoms)):
            if v >= 5:
                ax.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center",
                        fontsize=8, fontweight="bold", color="white")
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{s}\n(n={int(site_data[s]['n_total']):,})" for s in all_sites],
        fontsize=10,
    )
    ax.set_ylabel("Proportion of NE-initiating patients (%)", fontsize=11)
    ax.set_ylim(0, 105)
    ax.set_xlabel("")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0,
              fontsize=9, framealpha=0.9)
    ax.set_title(
        "Pressor Strategy Distribution Among All NE-Initiating Patients, by Site — Sepsis-3 (CMS)",
        fontsize=12, pad=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")
    return out


def _plot_pressor_enrichment_bars() -> Path:
    """
    Grouped bar: % of vaso recipients who received any other pressor before vaso,
    by ICU type (left panel) and hospital type (right panel), per site.
    """
    out = PAPER_PLOTS / f"fig_pressor_enrichment_bars{SUFFIX}.png"

    icu_data = {}
    hosp_data = {}
    for s in SITES:
        icu_df = _read_epi_csv(s, "pressor_enrichment_by_icu_type.csv")
        ht_df  = _read_epi_csv(s, "pressor_enrichment_by_hospital_type.csv")
        if icu_df is not None:
            icu_data[s] = icu_df
        if ht_df is not None:
            hosp_data[s] = ht_df

    if not icu_data and not hosp_data:
        return out

    # Pool ICU types
    all_icu_types = sorted({
        str(v)
        for df in icu_data.values()
        for v in df["icu_type"].dropna()
    })

    # Pool hospital types
    all_ht = sorted({
        str(v)
        for df in hosp_data.values()
        for v in df["hospital_type"].dropna()
    })

    n_panels = (1 if icu_data else 0) + (1 if hosp_data else 0)
    if n_panels == 0:
        return out

    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5.5),
                              sharey=False)
    if n_panels == 1:
        axes = [axes]

    panel = 0

    def _bar_panel(ax, strat_col, label_col, all_strata, data_by_site, title):
        n_strata = len(all_strata)
        x = np.arange(n_strata)
        width = 0.8 / max(len(data_by_site), 1)
        for si, (s, df) in enumerate(data_by_site.items()):
            pcts = []
            for strat in all_strata:
                row = df[df[strat_col] == strat]
                if row.empty:
                    pcts.append(0)
                else:
                    pct = _safe_float(row.iloc[0]["pct_other_pressor"])
                    pcts.append(pct if pct is not None else 0)
            offset = (si - (len(data_by_site) - 1) / 2) * width
            ax.bar(x + offset, pcts, width=width * 0.9,
                   color=site_color(s), label=s, alpha=0.85, edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [l.replace("_", " ").title() for l in all_strata],
            rotation=30, ha="right", fontsize=9,
        )
        ax.set_ylabel("% receiving any non-NE pressor before vasopressin", fontsize=10)
        ax.set_ylim(0, 65)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.axhline(0, color="black", linewidth=0.5)

    if icu_data:
        _bar_panel(axes[panel], "icu_type", "icu_type", all_icu_types, icu_data,
                   "By ICU / Ward Type")
        panel += 1
    if hosp_data:
        _bar_panel(axes[panel], "hospital_type", "hospital_type", all_ht, hosp_data,
                   "By Hospital Type")

    fig.suptitle(
        "Enrichment of Pre-Vasopressin Other-Pressor Use by Clinical Setting — Sepsis-3 (CMS)",
        fontsize=12, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")
    return out


def _logrank_pval_from_summary(site_df: pd.DataFrame) -> float | None:
    """Approximate log-rank p-value from KM summary CSV (no patient-level data needed).

    Uses incremental events and at-risk counts at each 6-h time point to compute
    the standard log-rank statistic (observed - expected, Mantel-Cox variant).
    """
    from scipy.stats import chi2 as _chi2

    required = {"direct_to_vaso", "other_pressor_before_vaso"}
    if not required.issubset(set(site_df["pressor_strategy"].unique())):
        return None

    def _incremental(sub: pd.DataFrame) -> pd.DataFrame:
        sub = sub.sort_values("time_point").copy()
        sub["d"] = sub["n_events_cumulative"].diff().fillna(sub["n_events_cumulative"].iloc[0])
        return sub[["time_point", "n_at_risk", "d"]]

    g1 = _incremental(site_df[site_df["pressor_strategy"] == "direct_to_vaso"])
    g2 = _incremental(site_df[site_df["pressor_strategy"] == "other_pressor_before_vaso"])

    merged = pd.merge(
        g1.rename(columns={"n_at_risk": "n1", "d": "d1"}),
        g2.rename(columns={"n_at_risk": "n2", "d": "d2"}),
        on="time_point", how="outer",
    ).fillna(0).sort_values("time_point")

    # Only time points with at least one event
    merged = merged[(merged["d1"] + merged["d2"]) > 0].copy()
    if merged.empty:
        return None

    n = merged["n1"] + merged["n2"]
    d = merged["d1"] + merged["d2"]
    # Guard against n == 0
    valid = n > 1
    if not valid.any():
        return None

    e1 = (merged["n1"] * d / n).where(valid, other=0)
    obs_minus_exp = (merged["d1"] - e1).where(valid, other=0)
    var = (merged["n1"] * merged["n2"] * d * (n - d) / (n ** 2 * (n - 1).clip(lower=1))).where(valid, other=0)

    total_var = var.sum()
    if total_var <= 0:
        return None

    chi2_stat = obs_minus_exp.sum() ** 2 / total_var
    return float(_chi2.sf(chi2_stat, df=1))


def _plot_km_by_strategy() -> tuple:
    """KM survival curves by pressor strategy (from pressor_strategy_survival.csv).

    Returns (figure_path, {site: logrank_pvalue_or_None}).
    """
    out = PAPER_PLOTS / f"fig_pressor_strategy_km{SUFFIX}.png"

    site_dfs = {}
    for s in SITES:
        df = _read_epi_csv(s, "pressor_strategy_survival.csv")
        if df is not None and not df.empty:
            site_dfs[s] = df

    if not site_dfs:
        # No data yet (need to run 04_epi_analysis.py to generate this file)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.text(0.5, 0.5,
                "pressor_strategy_survival.csv not found.\n"
                "Run 04_epi_analysis.py (per site) to generate this file.",
                ha="center", va="center", fontsize=12, color="#a44",
                transform=ax.transAxes)
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {out.name} (placeholder — data not yet available)")
        return out, {}

    # Compute per-site log-rank p-values from summary data
    site_pvals = {s: _logrank_pval_from_summary(df) for s, df in site_dfs.items()}

    # Pool across sites: weight by n_total at each time point × strategy
    pool_dfs = []
    for s, df in site_dfs.items():
        if s in NOT_POOLED:
            continue
        df = df.copy()
        df["site"] = s
        pool_dfs.append(df)
    all_df = pd.concat(pool_dfs, ignore_index=True)

    _STRATS = {
        "direct_to_vaso":            ("Direct to vasopressin (NE only)", "#4e79a7"),
        "other_pressor_before_vaso": ("Other pressor before vasopressin", "#e15759"),
    }
    TIME_PTS = sorted(all_df["time_point"].unique())

    # Weighted mean KM survival at each time point (weighted by n_total)
    pooled = {}
    for strat in _STRATS:
        sub = all_df[all_df["pressor_strategy"] == strat]
        if sub.empty:
            continue
        rows = []
        for tp in TIME_PTS:
            tp_df = sub[sub["time_point"] == tp]
            if tp_df.empty:
                continue
            total_n = tp_df["n_total"].sum()
            km_pooled = (tp_df["km_survival"] * tp_df["n_total"]).sum() / total_n
            ci_lo = (tp_df["km_ci_lower"] * tp_df["n_total"]).sum() / total_n
            ci_hi = (tp_df["km_ci_upper"] * tp_df["n_total"]).sum() / total_n
            n_risk = tp_df["n_at_risk"].sum()
            rows.append({"time": tp, "km": km_pooled,
                         "ci_lo": ci_lo, "ci_hi": ci_hi, "n_risk": n_risk})
        if rows:
            pooled[strat] = pd.DataFrame(rows)

    fig, (ax, ax_risk) = plt.subplots(
        2, 1, figsize=(10, 6.5),
        gridspec_kw={"height_ratios": [3, 1]},
    )
    risk_groups = []
    for strat, (label, color) in _STRATS.items():
        if strat not in pooled:
            continue
        pdf = pooled[strat]
        ax.step(pdf["time"], pdf["km"], where="post", color=color,
                linewidth=2, label=label)
        ax.fill_between(pdf["time"], pdf["ci_lo"], pdf["ci_hi"],
                        step="post", alpha=0.15, color=color)
        tick_times = [0, 24, 48, 72, 96, 120]
        risk_at_ticks = []
        for t in tick_times:
            row = pdf[pdf["time"] <= t]
            risk_at_ticks.append(int(row["n_risk"].iloc[-1]) if not row.empty else 0)
        risk_groups.append((label, color, risk_at_ticks))

    ax.set_xlabel("Hours from norepinephrine initiation", fontsize=12)
    ax.set_ylabel("Survival probability", fontsize=12)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 24, 48, 72, 96, 120])
    ax.legend(fontsize=10, loc="lower left")
    ax.set_title(
        "Pooled KM Survival by Pre-Vasopressin Pressor Strategy — Sepsis-3 (CMS)",
        fontsize=12,
    )
    # Note: site-level log-rank p-values are shown in the table below the figure

    # At-risk table — hide all spines, background patch, and x-axis ticks/labels
    tick_times = [0, 24, 48, 72, 96, 120]
    ax_risk.patch.set_visible(False)
    for spine in ax_risk.spines.values():
        spine.set_visible(False)
    ax_risk.set_xlim(0, 120)
    ax_risk.set_ylim(-0.6, len(risk_groups) + 0.4)
    ax_risk.set_xticks([])          # no tick marks
    ax_risk.set_xticklabels([])     # no tick labels
    ax_risk.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    label_x = -0.12
    ax_risk.text(label_x, len(risk_groups) + 0.05, "No. at risk",
                 transform=ax_risk.get_yaxis_transform(),
                 ha="right", va="bottom", fontsize=8, style="italic", color="#555",
                 clip_on=False)
    for gi, (label, color, counts) in enumerate(risk_groups):
        y = len(risk_groups) - 1 - gi
        ax_risk.text(label_x, y, label,
                     transform=ax_risk.get_yaxis_transform(),
                     ha="right", va="center", fontsize=8, color=color, clip_on=False)
        for t, c in zip(tick_times, counts):
            ax_risk.text(t, y, str(c), ha="center", va="center",
                         fontsize=8, color=color)
    ax_risk.set_yticks([])
    ax_risk.set_xlabel("")

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")
    return out, site_pvals


def _plot_pressor_outcome_3panel() -> Path:
    """
    3-panel outcome summary: raw mortality | adjusted OR | PSM outcomes.
    One row per pressor strategy (per site shown as scatter; pooled highlighted).
    """
    out = PAPER_PLOTS / "fig_pressor_outcome_3panel.png"

    # Collect data
    mort_by_site  = {s: _read_epi_csv(s, "pressor_mortality_comparison.csv") for s in SITES}
    logreg_by_site = {s: _read_epi_csv(s, "pressor_strategy_mortality_logreg.csv") for s in SITES}
    psm_by_site   = {s: _read_epi_csv(s, "pressor_strategy_psm_outcomes.csv") for s in SITES}

    mort_by_site   = {s: v for s, v in mort_by_site.items()   if v is not None}
    logreg_by_site = {s: v for s, v in logreg_by_site.items() if v is not None}
    psm_by_site    = {s: v for s, v in psm_by_site.items()    if v is not None}

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # ── Panel 1: raw mortality rates ────────────────────────────────────────
    ax1 = axes[0]
    groups = [
        ("other_pressor_before_vaso", "Other pressor\nbefore vaso", _DRUG_COLORS["epinephrine"]),
        ("direct_to_vaso",            "Direct to\nvasopressin",      _DRUG_COLORS["direct"]),
    ]
    x_pos = np.arange(len(groups))
    pool_mort = {}
    for site in [x for x in mort_by_site if x in POOL_SITES]:
        df = mort_by_site[site]
        # Top-level rows only (group col, no 'drug' col filled)
        top = df[df["group"].isin(["other_pressor_before_vaso", "direct_to_vaso"]) &
                 (df["drug"].isna() if "drug" in df.columns else pd.Series(True, index=df.index))]
        for _, row in top.iterrows():
            g = row["group"]
            pct = _safe_float(row.get("mortality_pct"))
            n = _safe_float(row.get("n_patients"))
            nd = _safe_float(row.get("n_deaths"))
            if pct is not None:
                if g not in pool_mort:
                    pool_mort[g] = {"n": 0, "nd": 0}
                pool_mort[g]["n"] += n or 0
                pool_mort[g]["nd"] += nd or 0

    for xi, (grp, lbl, color) in enumerate(groups):
        if grp in pool_mort and pool_mort[grp]["n"] > 0:
            pct = pool_mort[grp]["nd"] / pool_mort[grp]["n"] * 100
            # Wilson 95% CI
            n, k = pool_mort[grp]["n"], pool_mort[grp]["nd"]
            se = np.sqrt(k/n * (1 - k/n) / n) if n > 0 else 0
            lo = max(0, pct - 1.96 * se * 100)
            hi = min(100, pct + 1.96 * se * 100)
            ax1.bar(xi, pct, color=color, alpha=0.8, width=0.55,
                    yerr=[[pct - lo], [hi - pct]], capsize=6,
                    error_kw={"ecolor": "black", "linewidth": 1.5})
            ax1.text(xi, pct + (hi - pct) + 1.5, f"{pct:.1f}%",
                     ha="center", va="bottom", fontsize=11, fontweight="bold")
        # Per-site dots
        for si, site in enumerate(mort_by_site):
            df = mort_by_site[site]
            top = df[df["group"] == grp]
            if "drug" in df.columns:
                top = top[top["drug"].isna()]
            if top.empty:
                continue
            pct_s = _safe_float(top.iloc[0].get("mortality_pct"))
            if pct_s is not None:
                ax1.scatter(xi + 0.3 + si * 0.07, pct_s,
                            color=site_color(site), s=40, zorder=5,
                            marker="o", label=site if xi == 0 else "")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl, _ in groups], fontsize=10)
    ax1.set_ylabel("In-hospital mortality (%)", fontsize=11)
    ax1.set_ylim(0, min(100, ax1.get_ylim()[1] + 15))
    ax1.set_title("Unadjusted\nmortality", fontsize=11)
    if mort_by_site:
        ax1.legend(fontsize=8, loc="upper right",
                   title="Sites", title_fontsize=8)

    # ── Panel 2: Adjusted OR forest plot ────────────────────────────────────
    ax2 = axes[1]
    y_pos = list(range(len(logreg_by_site)))
    ors, lo95, hi95, site_labels = [], [], [], []
    for site, df in logreg_by_site.items():
        if df.empty:
            continue
        r = df.iloc[0]
        ore = _safe_float(r.get("or_est"))
        orl = _safe_float(r.get("or_lo"))
        orh = _safe_float(r.get("or_hi"))
        if ore is None:
            continue
        ors.append(ore)
        lo95.append(orl)
        hi95.append(orh)
        site_labels.append(site)

    for i, (site, ore, orl, orh) in enumerate(zip(site_labels, ors, lo95, hi95)):
        y = len(ors) - 1 - i
        ax2.plot([orl, orh], [y, y], color=site_color(site), linewidth=2)
        ax2.scatter([ore], [y], color=site_color(site), s=60, zorder=5)
        ax2.text(1.02 * (orh or ore), y,
                 f"  {ore:.2f} ({orl:.2f}–{orh:.2f})" if orl and orh else f"  {ore:.2f}",
                 va="center", fontsize=9, color=site_color(site))

    ax2.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    ax2.set_yticks(list(range(len(ors))))
    ax2.set_yticklabels(list(reversed(site_labels)), fontsize=10)
    ax2.set_xlabel("Adjusted OR for in-hospital mortality\n(other-first vs direct to vasopressin)", fontsize=9)
    ax2.set_title("Adjusted OR\n(logistic regression)", fontsize=11)
    ax2.set_xlim(left=0)
    if not ors:
        ax2.text(0.5, 0.5, "No logreg data", ha="center", va="center",
                 transform=ax2.transAxes, color="#999")

    # ── Panel 3: PSM-matched outcomes ────────────────────────────────────────
    ax3 = axes[2]
    psm_rows = []
    for site, df in psm_by_site.items():
        other_row = df[df["group"] == "other_pressor_before_vaso"]
        direct_row = df[df["group"] == "direct_to_vaso"]
        if other_row.empty or direct_row.empty:
            continue
        mo = _safe_float(other_row.iloc[0].get("mortality_pct"))
        md = _safe_float(direct_row.iloc[0].get("mortality_pct"))
        nm = _safe_float(other_row.iloc[0].get("n_matched"))
        if mo is not None and md is not None:
            psm_rows.append((site, mo, md, nm))

    if psm_rows:
        for i, (site, mo, md, nm) in enumerate(reversed(psm_rows)):
            # Use two y-rows per site (offset by 0.22) so dots don't overlap
            y_other  = i + 0.15
            y_direct = i - 0.15
            rd = mo - md   # risk difference: positive = worse for other-pressor
            ax3.scatter([mo], [y_other],  color=_DRUG_COLORS["epinephrine"],
                        s=55, marker="s", zorder=5, label="Other-first" if i == 0 else "")
            ax3.scatter([md], [y_direct], color=_DRUG_COLORS["direct"],
                        s=55, marker="o", zorder=5, label="Direct" if i == 0 else "")
            # Line connects both dots at their actual y positions
            ax3.plot([md, mo], [y_direct, y_other],
                     color=site_color(site), linewidth=1.2, alpha=0.5)
            ax3.text(max(mo, md) + 0.3, i,
                     f"{rd:+.1f}%pts\nn={int(nm or 0)} pairs",
                     va="center", fontsize=8, color=site_color(site))

        ax3.set_yticks(list(range(len(psm_rows))))
        ax3.set_yticklabels([site for site, *_ in reversed(psm_rows)], fontsize=10)
        ax3.set_xlabel("In-hospital mortality (%) in matched sample", fontsize=9)
        ax3.set_title("PSM-matched\noutcomes", fontsize=11)
        ax3.legend(fontsize=8, loc="upper left",
                   handles=[
                       mpatches.Patch(color=_DRUG_COLORS["epinephrine"], label="Other-first"),
                       mpatches.Patch(color=_DRUG_COLORS["direct"],      label="Direct to vaso"),
                   ])
    else:
        ax3.text(0.5, 0.5, "No PSM data available", ha="center", va="center",
                 transform=ax3.transAxes, color="#999")
        ax3.set_title("PSM-matched\noutcomes", fontsize=11)

    fig.suptitle(
        "Outcome Evidence by Pre-Vasopressin Pressor Strategy — Sepsis-3 (CMS)",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")
    return out


# Shape per ICU/ward type, shared by every location scatter in this section so a given type
# is always the same marker across figures (a grey triangle in the highlight figure is still
# identifiably CT ICU via Fig 17's legend).
#
# The assignment is EXPLICIT rather than positional over the sorted type names. Positional
# assignment silently reshuffles every shape after any type that happens to be absent: when
# "Other ICU" appeared in the data, SICU moved from hexagon to triangle-left and Ward from
# triangle-right to pentagon, so the same type drew differently in two figures built from
# different cohorts. Keep these values stable - they are the published shape key.
# Colour for the per-unit scatter. The two ICU/ward types of interest take saturated
# colours from seaborn's "bright" palette; every other type takes a distinct light colour
# from seaborn's "pastel" palette, which separates them from each other far better than
# shades of grey did while still receding behind the highlighted pair. Pastels are handed
# out in sorted type order so a given type always draws the same colour.
_LOCATION_TYPE_HIGHLIGHT = {
    "ED / Emergency": "#023eff",      # seaborn bright blue
    "CT ICU":         "#e8000b",      # seaborn bright red
}
# seaborn "pastel", with the blue and red removed so nothing competes with the two
# highlighted colours.
_LOCATION_TYPE_PASTELS = [
    "#ffb482",   # orange
    "#8de5a1",   # green
    "#d0bbff",   # purple
    "#debb9b",   # brown
    "#fab0e4",   # pink
    "#cfcfcf",   # grey
    "#fffea3",   # yellow
    "#b9f2f0",   # teal
]


def _location_type_colors(types) -> dict:
    """{location_type: colour}: bright for ED / CT ICU, pastel for everything else."""
    out, spare = {}, list(_LOCATION_TYPE_PASTELS)
    for t in sorted(types):
        if t in _LOCATION_TYPE_HIGHLIGHT:
            out[t] = _LOCATION_TYPE_HIGHLIGHT[t]
        else:
            out[t] = spare.pop(0) if spare else "#cfcfcf"
    return out


_LOCATION_MARKER_MAP = {
    "Burn ICU":          "o",
    "CICU":              "s",
    "CT ICU":            "^",
    "ED / Emergency":    "D",
    "MICU":              "v",
    "Mixed/General ICU": "P",
    "Neuro ICU":         "*",
    "Other":             "X",
    "SICU":              "h",
    "Step-down / IMC":   "<",
    "Ward":              ">",
    "Other ICU":         "p",
    "OR / Procedural":   "d",
    "ICU (unspecified)": "8",
}
# Fallback markers for any type not listed above, handed out in sorted-name order so a given
# dataset always renders the same way.
_LOCATION_MARKER_FALLBACK = ["1", "2", "3", "4", "+", "x", "|", "_"]


def _location_marker_map(groups) -> dict:
    """{ICU/ward type: matplotlib marker} from the fixed key, with a stable fallback."""
    out, spare = {}, list(_LOCATION_MARKER_FALLBACK)
    for g in sorted(groups):
        if g in _LOCATION_MARKER_MAP:
            out[g] = _LOCATION_MARKER_MAP[g]
        else:
            out[g] = spare.pop(0) if spare else "o"
    return out


def _plot_location_hours_dose_scatter() -> Path:
    """
    Scatter: mean hours from NE start to vasopressin initiation (x-axis) vs
    mean NE dose at vasopressin initiation (y-axis), stratified by ICU/ward
    type at NE initiation.  One point per (site × ICU/ward type).
    Color = site; shape = ICU/ward type; size ∝ √n patients in that group.
    Data source: feature_at_initiation_by_icu.csv (x: mean time_hour at initiation; y: mean norepinephrine).
    """
    from matplotlib.lines import Line2D
    out = PAPER_PLOTS / f"fig_location_hours_dose_scatter{SUFFIX}.png"

    plot_df = _load_location_scatter_data()
    if plot_df.empty:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.text(0.5, 0.5, "No data available", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="#888")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
    all_groups = sorted(plot_df["group"].unique())
    group_marker = _location_marker_map(all_groups)

    fig, ax = plt.subplots(figsize=(8, 7))
    labeled: set = set()
    for _, row in plot_df.iterrows():
        color = site_color(row["site"])
        g     = row["group"]
        sz    = max(40, min(350, float(row["n"]) ** 0.5 * 8))
        ax.scatter(
            row["x"], row["y"],
            s=sz, c=color, alpha=0.85,
            marker=group_marker.get(g, "o"),
            edgecolors="white", linewidths=0.9, zorder=4,
            label=row["site"] if row["site"] not in labeled else None,
        )
        labeled.add(row["site"])
        ax.annotate(
            g[:16], (row["x"], row["y"]),
            xytext=(5, 3), textcoords="offset points",
            fontsize=7, color=color, zorder=5,
        )

    ax.set_xlabel("Geometric mean hours from NE start to vasopressin initiation", fontsize=11)
    ax.set_ylabel("Mean NE dose in the hour before vasopressin initiation (μg/kg/min)", fontsize=11)
    ax.set_title(
        "Location at NE Initiation: Timing vs. NE Dose at Vasopressin Start\n"
        "Each point = one ICU/ward type at one site",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.8)
    for sp in ax.spines.values():
        sp.set_color("#cccccc")

    site_legend = ax.legend(
        title="Site", fontsize=9, title_fontsize=9,
        loc="upper left", bbox_to_anchor=(1.01, 1),
        borderaxespad=0, framealpha=0.9, edgecolor="#ccc",
    )
    ax.add_artist(site_legend)
    shape_handles = [
        Line2D([0], [0], marker=group_marker.get(g, "o"), color="gray",
               linestyle="None", markersize=8, label=g)
        for g in all_groups
    ]
    ax.legend(
        handles=shape_handles, title="ICU / ward type",
        fontsize=7.5, title_fontsize=8,
        loc="lower right", bbox_to_anchor=(1.01, 0),
        borderaxespad=0, framealpha=0.9, edgecolor="#ccc",
    )
    fig.text(
        0.5, 0.01,
        "Color = site; shape = ICU/ward type.  "
        "Marker size ∝ √n patients in that group.",
        ha="center", fontsize=8, color="#555",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")
    return out


def _load_location_scatter_data() -> "pd.DataFrame":
    """Shared data loader for all location x timing scatter variants.

    x = GEOMETRIC MEAN hours from NE start to vasopressin initiation (expm1 of the mean of
    log1p, i.e. 02's geo_mean for the "time_hour" feature), y = mean NE dose at initiation,
    both per (site x ICU/ward type) from 02's feature_at_initiation_by_icu.csv.

    Neither the arithmetic mean nor the median works for this interval, and the three statistics
    rank the locations differently because the distributions differ in SHAPE, not just location:

      - the arithmetic mean is set by the few initiations beyond 24 h, and how many of those a
        group can have depends on how long it stays in the risk set (trajectories end at death /
        ICU discharge / the 120-h cap, and ED-initiated patients are followed a median 72-91 h
        against 112-120 h for ICU-initiated ones). It ranks locations by follow-up.
      - the median lands on integer hours with huge ties -- half of every location initiates
        within 2-3 h -- so it barely separates anything.
      - the geometric mean weights the central mass, which is where the difference actually is.

    These statistics INCLUDE patients who started vasopressin simultaneously with NE (02's
    AT_INIT_INCLUDE_SIMULTANEOUS_VASO), who contribute time_hour = 0. That inclusion, not the
    choice of statistic, is what determines the ED's rank, because such patients are 7% of NE
    starts in Rush's ED but 47% in NU's CT ICU. With them included the ED is the slowest or
    near-slowest location at every site (UCMC 4.27 h, 7th of 8 groups; NU 3.16 h, 7th of 10;
    RUSH 4.43 h, slowest of 6) and the CT ICU the fastest (UCMC 2.81 h, NU 1.71 h). Excluded,
    that ordering reverses and the ED reads as one of the fastest. The reversal is real and is
    about which decisions count as decisions, not about skew.

    02 also emits pct_le2, the share initiating within 2 h, the most interpretable single number
    for a duration and the one most clearly separated here: the ED has the lowest share at all
    three sites (39.1% UCMC, 46.2% NU, 35.0% RUSH) against 56.3% and 65.6% in the CT ICUs.

    The geometric mean rather than the arithmetic mean or the median is still used for the axis,
    for the reasons above: the arithmetic mean follows the >24 h tail, whose length depends on how
    long a group stays in the risk set, and the median is too coarse to separate groups at all.

    y stays the mean: NE dose at initiation is not skewed the same way, and the dose finding
    does not depend on the choice.
    """
    rows = []
    for s in SITES:
        df = _read_site_csv(s, "feature_at_initiation_by_icu.csv")
        # A site whose file predates the "hour before initiation" snapshot is not comparable
        # and is skipped -- but say so. Silently dropping a site makes it vanish from the
        # figure with no trace, which is how RUSH disappeared from the location scatters
        # after Box re-synced that site's older upload over a local regeneration.
        if df is None or df.empty:
            print(f"  location scatter: {s} has no feature_at_initiation_by_icu.csv - site omitted")
            continue
        if "snapshot" not in df.columns:
            print(f"  location scatter: {s} uses the old 'initiation hour' definition "
                  f"(no snapshot column) - site omitted; re-run 02 at that site")
            continue
        for group, gdf in df.groupby("group"):
            ne_row = gdf[gdf["feature"] == "norepinephrine"]
            t_row = gdf[gdf["feature"] == "time_hour"]
            if ne_row.empty or t_row.empty:
                continue
            x = _safe_float(t_row.iloc[0].get("geo_mean"))
            y = _safe_float(ne_row.iloc[0]["mean"])
            n = _safe_float(ne_row.iloc[0]["n"])
            if x is None or y is None:
                continue
            rows.append({"site": s, "group": group, "x": x, "y": y, "n": n or 20,
                         "x_q25": _safe_float(t_row.iloc[0].get("q25")),
                         "x_q75": _safe_float(t_row.iloc[0].get("q75"))})
    return pd.DataFrame(rows)


# Minimum vasopressin initiators for a unit to be plotted. Matches MIN_UNIT_N in
# 02_site_summary.py, which already withholds smaller units from the shared aggregate.
MIN_UNIT_N = 30


def _load_location_name_scatter_data() -> "pd.DataFrame":
    """One row per individual unit (location_name) across sites.

    x = GEOMETRIC MEAN hours from NE start to vasopressin initiation (see
    _load_location_scatter_data for why neither the arithmetic mean nor the median is used),
    y = mean NE dose in the hour before initiation,
    n = initiators, location_type = the unit's canonical ICU/ward type (two MICU pods charted
    as separate units share a type but appear as separate points).
    Site is deliberately not carried: units are the unit of analysis here, not systems.
    """
    rows = []
    for st in SITES:
        df = _read_site_csv(st, "feature_at_initiation_by_location_name.csv")
        if df is None or df.empty or "snapshot" not in df.columns:
            print(f"  unit scatter: {st} has no feature_at_initiation_by_location_name.csv "
                  "(re-run 01 then 02 at that site) - site omitted")
            continue
        for unit, gdf in df.groupby("group"):
            ne_row = gdf[gdf["feature"] == "norepinephrine"]
            t_row = gdf[gdf["feature"] == "time_hour"]
            if ne_row.empty or t_row.empty:
                continue
            x = _safe_float(t_row.iloc[0].get("geo_mean"))
            y = _safe_float(ne_row.iloc[0]["mean"])
            n = _safe_float(ne_row.iloc[0]["n"])
            if x is None or y is None:
                continue
            lt = ne_row.iloc[0].get("location_type")
            rows.append({"unit": str(unit), "location_type": (str(lt) if pd.notna(lt) else "Unknown"),
                         "x": x, "y": y, "n": n or 0,
                         "x_q25": _safe_float(t_row.iloc[0].get("q25")),
                         "x_q75": _safe_float(t_row.iloc[0].get("q75"))})
    return pd.DataFrame(rows)


def _plot_location_name_scatter() -> Path:
    """Timing vs NE dose at vasopressin start, one point per individual unit.

    Colour = location_type; no site encoding. Units with fewer than MIN_UNIT_N initiators
    are dropped (02 already withholds them, this is the belt-and-braces check).
    """
    from matplotlib.lines import Line2D
    out = PAPER_PLOTS / _sfx("fig_location_name_hours_dose_scatter.png")

    plot_df = _load_location_name_scatter_data()
    if not plot_df.empty:
        before = len(plot_df)
        plot_df = plot_df[plot_df["n"] >= MIN_UNIT_N]
        if before - len(plot_df):
            print(f"  unit scatter: dropped {before - len(plot_df)} unit(s) below {MIN_UNIT_N} initiators")
    if plot_df.empty:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.text(0.5, 0.5, "No per-unit data available\n(re-run 01 then 02 at each site)",
                transform=ax.transAxes, ha="center", va="center", fontsize=13, color="#888")
        ax.set_axis_off()
        fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
        print(f"  Saved {out.name} (placeholder)")
        return out

    types = sorted(plot_df["location_type"].unique())
    tcolor = _location_type_colors(types)
    # draw the greys first so the two highlighted types sit on top
    plot_df = plot_df.assign(_hl=plot_df["location_type"].isin(_LOCATION_TYPE_HIGHLIGHT))

    fig, ax = plt.subplots(figsize=(8.4, 7))
    for _, row in plot_df.sort_values(["_hl", "n"], ascending=[True, False]).iterrows():
        sz = max(40, min(420, float(row["n"]) ** 0.5 * 9))
        ax.scatter(row["x"], row["y"], s=sz, c=tcolor[row["location_type"]],
                   alpha=0.95,
                   edgecolors="white" if row["_hl"] else "#7a7a7a",
                   linewidths=0.9 if row["_hl"] else 0.7,
                   zorder=5 if row["_hl"] else 4)

    ax.set_xlabel("Geometric mean hours from NE start to vasopressin initiation", fontsize=11)
    ax.set_ylabel("Mean NE dose in the hour before vasopressin initiation (\u03bcg/kg/min)", fontsize=11)
    ax.set_title("Location at NE Initiation: Timing vs. NE Dose at Vasopressin Start\n"
                 "Each point = one individual unit, coloured by ICU/ward type",
                 fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.8)
    for sp in ax.spines.values():
        sp.set_color("#cccccc")

    _ordered = [t for t in types if t in _LOCATION_TYPE_HIGHLIGHT] +               [t for t in types if t not in _LOCATION_TYPE_HIGHLIGHT]
    handles = [Line2D([0], [0], marker="o", color=tcolor[t], linestyle="None", markersize=9,
                      markeredgecolor="white" if t in _LOCATION_TYPE_HIGHLIGHT else "#7a7a7a",
                      label=t) for t in _ordered]
    ax.legend(handles=handles, title="ICU / ward type", fontsize=8, title_fontsize=9,
              loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0,
              framealpha=0.9, edgecolor="#ccc")
    fig.text(0.5, 0.01,
             f"One point per unit; ED / Emergency in blue and CT ICU in red, other types in pastel; "
             f"units with <{MIN_UNIT_N} initiators omitted.  "
             "Marker size \u221d \u221an initiators in that unit.",
             ha="center", fontsize=8, color="#555")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}  ({len(plot_df)} units, {len(types)} types)")
    return out


# ── Values behind the unit-level scatter (Fig 17b-unit) ─────────────────────
# The figure is readable but not quotable: a reader cannot recover a unit's geometric
# mean from a marker position. These two tables publish the same numbers, the first
# per unit and the second collapsed to ICU/ward type with the ED contrast spelled out.

def _location_name_scatter_table_df() -> "pd.DataFrame":
    """Per-unit values behind the unit-level scatter, with the contributing site carried.

    _load_location_name_scatter_data drops the site because the figure does not encode it.
    The table keeps it: the unit names already identify their site, so a Site column
    discloses nothing further and makes the rows far easier to read. Rows are filtered to
    MIN_UNIT_N exactly as the figure is, so the table and the plot show the same units.
    """
    rows = []
    for st in SITES:
        df = _read_site_csv(st, "feature_at_initiation_by_location_name.csv")
        if df is None or df.empty or "snapshot" not in df.columns:
            continue
        for unit, gdf in df.groupby("group"):
            ne = gdf[gdf["feature"] == "norepinephrine"]
            th = gdf[gdf["feature"] == "time_hour"]
            if ne.empty or th.empty:
                continue
            ne, th = ne.iloc[0], th.iloc[0]
            x, y = _safe_float(th.get("geo_mean")), _safe_float(ne.get("mean"))
            n = _safe_float(ne.get("n")) or 0.0
            if x is None or y is None or n < MIN_UNIT_N:
                continue
            lt = ne.get("location_type")
            rows.append({
                "site": st, "unit": str(unit),
                "location_type": str(lt) if pd.notna(lt) else "Unknown",
                "n": n,
                "geo_h": x, "median_h": _safe_float(th.get("median")),
                "q25_h": _safe_float(th.get("q25")), "q75_h": _safe_float(th.get("q75")),
                "pct_le2": _safe_float(th.get("pct_le2")),
                "nee_mean": y, "nee_sd": _safe_float(ne.get("sd")),
                "nee_median": _safe_float(ne.get("median")),
            })
    return pd.DataFrame(rows)


def _wavg(values: "pd.Series", weights: "pd.Series") -> float:
    m = values.notna() & weights.notna()
    return float(np.average(values[m], weights=weights[m])) if m.any() else float("nan")


def build_location_name_scatter_table_html() -> str:
    """One row per plotted unit: the x and y of every marker in the unit-level scatter."""
    d = _location_name_scatter_table_df()
    if d.empty:
        return ('<div class="missing">No per-unit data available — '
                're-run 01 then 02 at each site.</div>')
    head = ["Unit", "Site", "ICU / ward type", "Initiators", "Geometric mean h",
            "Median h [IQR]", "% \u2264 2 h", "Mean NEE (\u03bcg/kg/min)", "Median NEE"]
    rows = []
    # ED first, then the remaining types by ascending geometric mean, units fastest-first
    _type_order = (d.groupby("location_type")
                    .apply(lambda g: _wavg(g["geo_h"], g["n"]), include_groups=False)
                    .sort_values())
    _types = (["ED / Emergency"] if "ED / Emergency" in _type_order.index else []) + \
             [t for t in _type_order.index if t != "ED / Emergency"]
    for t in _types:
        for _, r in d[d["location_type"] == t].sort_values("geo_h").iterrows():
            iqr = ("\u2014" if r["median_h"] is None or pd.isna(r["median_h"])
                   else f"{r['median_h']:.0f} [{r['q25_h']:.0f}, {r['q75_h']:.0f}]")
            rows.append([r["unit"], r["site"], t, f"{int(r['n']):,}",
                         f"{r['geo_h']:.2f}", iqr, f"{r['pct_le2']:.1f}",
                         f"{r['nee_mean']:.3f}", f"{r['nee_median']:.3f}"])
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<div class="table-scroll"><table class="data-tbl">'
            f'<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>')


def build_location_type_contrast_table_html() -> str:
    """ICU/ward type summary of the unit scatter, ending in the ED vs non-ED contrast.

    Averages are weighted by the number of initiators, so a type's figure is the average
    over its patients rather than over its units — a 533-initiator ED and a 89-initiator
    ED should not count equally. The ED row and the non-ED row therefore reproduce where
    the blue markers sit relative to everything else.
    """
    d = _location_name_scatter_table_df()
    if d.empty:
        return ('<div class="missing">No per-unit data available — '
                're-run 01 then 02 at each site.</div>')
    head = ["ICU / ward type", "Units", "Initiators", "Geometric mean h",
            "Range across units (h)", "Mean NEE (\u03bcg/kg/min)", "Range across units"]
    rows = []
    for t, g in sorted(d.groupby("location_type"),
                       key=lambda kv: _wavg(kv[1]["geo_h"], kv[1]["n"])):
        rows.append([t, f"{len(g)}", f"{int(g['n'].sum()):,}",
                     f"{_wavg(g['geo_h'], g['n']):.2f}",
                     f"{g['geo_h'].min():.2f}\u2013{g['geo_h'].max():.2f}",
                     f"{_wavg(g['nee_mean'], g['n']):.3f}",
                     f"{g['nee_mean'].min():.3f}\u2013{g['nee_mean'].max():.3f}"])
    ed = d[d["location_type"] == "ED / Emergency"]
    non = d[d["location_type"] != "ED / Emergency"]
    if not ed.empty and not non.empty:
        gh_e, gh_n = _wavg(ed["geo_h"], ed["n"]), _wavg(non["geo_h"], non["n"])
        ne_e, ne_n = _wavg(ed["nee_mean"], ed["n"]), _wavg(non["nee_mean"], non["n"])
        for lbl, g, gh, nee in (("All ED / Emergency", ed, gh_e, ne_e),
                                ("All non-ED units", non, gh_n, ne_n)):
            rows.append([f"<b>{lbl}</b>", f"<b>{len(g)}</b>", f"<b>{int(g['n'].sum()):,}</b>",
                         f"<b>{gh:.2f}</b>",
                         f"<b>{g['geo_h'].min():.2f}\u2013{g['geo_h'].max():.2f}</b>",
                         f"<b>{nee:.3f}</b>",
                         f"<b>{g['nee_mean'].min():.3f}\u2013{g['nee_mean'].max():.3f}</b>"])
        rows.append([f"<b>ED \u2212 non-ED difference</b>", "", "",
                     f"<b>{gh_e - gh_n:+.2f} h ({100 * (gh_e / gh_n - 1):+.1f}%)</b>", "",
                     f"<b>{ne_e - ne_n:+.3f} ({100 * (ne_e / ne_n - 1):+.1f}%)</b>", ""])
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    # cells carry intentional <b> markup, so they are not escaped here
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (f'<div class="table-scroll"><table class="data-tbl">'
            f'<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>')


def _plot_location_scatter_aggregated() -> Path:
    """
    Scatter aggregated across sites: one point per ICU/ward type.
    x = n-weighted average of the per-site GEOMETRIC MEAN hours NE→vasopressin, y = mean NE
    dose (n-weighted). Color = ICU/ward type (no site encoding).

    The x aggregate is an average of per-site geometric means, not a pooled geometric mean.
    Those differ, but only slightly, and unlike the median case the gap is bounded: a pooled
    geometric mean is expm1 of the n-weighted mean of log1p, and what is averaged here is
    expm1 of each site's mean of log1p, so the two coincide exactly when the site means of
    log1p are equal and differ by the convexity of expm1 otherwise. Averaging the per-site
    values is what the federated design permits, since only the aggregates leave each site.
    """
    from matplotlib.lines import Line2D
    out = PAPER_PLOTS / f"fig_location_hours_dose_scatter_agg{SUFFIX}.png"

    plot_df = _load_location_scatter_data()
    if plot_df.empty:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.text(0.5, 0.5, "No data available", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="#888")
        fig.savefig(out, dpi=150); plt.close(fig); return out

    # Weighted aggregation per ICU type (pooled sites only)
    plot_df = plot_df[plot_df["site"].isin(POOL_SITES)]
    agg = (
        plot_df
        .assign(wx=lambda d: d["x"] * d["n"], wy=lambda d: d["y"] * d["n"])
        .groupby("group")
        .agg(wx=("wx", "sum"), wy=("wy", "sum"), n=("n", "sum"), nsites=("site", "nunique"))
        .reset_index()
    )
    agg["x"] = agg["wx"] / agg["n"]
    agg["y"] = agg["wy"] / agg["n"]

    all_groups = sorted(agg["group"].unique())
    _COLORS  = ["#4e79a7", "#e15759", "#76b7b2", "#59a14f", "#edc948",
                "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac", "#f28e2b", "#d37295", "#a0cbe8"]
    group_marker = _location_marker_map(all_groups)
    group_color  = {g: _COLORS[i  % len(_COLORS)]  for i, g in enumerate(all_groups)}

    fig, ax = plt.subplots(figsize=(8, 7))
    for _, row in agg.iterrows():
        g   = row["group"]
        sz  = max(60, min(500, float(row["n"]) ** 0.5 * 8))
        ax.scatter(
            row["x"], row["y"],
            s=sz, c=group_color[g], alpha=0.88,
            marker=group_marker.get(g, "o"),
            edgecolors="white", linewidths=1.0, zorder=4,
        )
        ax.annotate(
            g[:20], (row["x"], row["y"]),
            xytext=(5, 4), textcoords="offset points",
            fontsize=8, color=group_color[g], zorder=5,
        )

    ax.set_xlabel("Geometric mean hours from NE start to vasopressin initiation", fontsize=11)
    ax.set_ylabel("Mean NE dose in the hour before vasopressin initiation (μg/kg/min)", fontsize=11)
    ax.set_title(
        "Location at NE Initiation: Timing vs. NE Dose at Vasopressin Start\n"
        "Each point = one ICU/ward type (aggregated across sites)",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.8)
    for sp in ax.spines.values():
        sp.set_color("#cccccc")

    shape_handles = [
        Line2D([0], [0], marker=group_marker.get(g, "o"), color=group_color[g],
               linestyle="None", markersize=9, label=g)
        for g in all_groups
    ]
    ax.legend(
        handles=shape_handles, title="ICU / ward type",
        fontsize=8, title_fontsize=9, loc="upper right",
        framealpha=0.9, edgecolor="#ccc",
    )
    fig.text(
        0.5, 0.01,
        "Color & shape = ICU/ward type.  Marker size ∝ √n patients (n-weighted across sites).",
        ha="center", fontsize=8, color="#555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")
    return out


def _save_scatter_legend(
    group_marker: dict,
    all_groups: "list[str]",
    highlight_groups: "list[str]",
    sites: "list[str]",
    out_name: str,
) -> Path:
    """Write the highlight scatter's full key to its own PNG: shape, colour and size.

    The plot itself is drawn without legends so it can be placed at figure width without a
    legend box over the data; this file is the key to sit beside it. Named with the `fig_`
    prefix so 11_manuscript_plots.py exports it like any other panel.
    """
    from matplotlib.lines import Line2D
    out = PAPER_PLOTS / _sfx(out_name)
    hl = set(highlight_groups)

    shape_handles = [
        Line2D([0], [0], marker=group_marker.get(g, "o"),
               color=("#333333" if g in hl else "gray"),
               linestyle="None", markersize=8,
               label=(f"{g}  (in colour)" if g in hl else g))
        for g in all_groups
    ]
    site_handles = [
        Line2D([0], [0], marker="o", color=site_color(x), linestyle="None",
               markersize=8, markeredgecolor="white", label=x)
        for x in sites
    ]
    # Same size formula as the scatter: s = clip(sqrt(n) * 8, 40, 350); a legend handle takes
    # markersize in points, which is sqrt of scatter's area-based `s`.
    size_handles = [
        Line2D([0], [0], marker="o", color="#888888", linestyle="None",
               markersize=max(40.0, min(350.0, n ** 0.5 * 8)) ** 0.5,
               markeredgecolor="white", label=f"{n:,}")
        for n in (10, 50, 100, 250, 500)
    ]

    n_rows = len(shape_handles) + len(site_handles) + len(size_handles) + 6
    fig = plt.figure(figsize=(3.1, max(3.0, 0.23 * n_rows)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    legs = []
    y = 1.0
    for handles, title, gap in (
        (shape_handles, "Shape: ICU / ward type", 0.055),
        (site_handles, "Colour: site", 0.055),
        (size_handles, "Size: n patients", 0.0),
    ):
        leg = ax.legend(
            handles=handles, title=title, loc="upper left",
            bbox_to_anchor=(0.02, y), borderaxespad=0,
            fontsize=7.5, title_fontsize=8, framealpha=0, edgecolor="none",
            handletextpad=0.6, labelspacing=0.45,
        )
        leg._legend_box.align = "left"
        ax.add_artist(leg)
        legs.append(leg)
        fig.canvas.draw()
        h = leg.get_window_extent().transformed(ax.transAxes.inverted()).height
        y -= h + gap

    # Crop to the legend artists. bbox_inches="tight" would include the full (invisible)
    # axes, leaving a tall band of blank canvas under the last block.
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    bb = Bbox.union([l.get_window_extent() for l in legs])
    bb = bb.transformed(fig.dpi_scale_trans.inverted()).expanded(1.05, 1.05)
    fig.savefig(out, dpi=150, bbox_inches=bb, facecolor="white")
    plt.close(fig)
    print(f"  Saved {out.name}")
    return out


# Light grey for every ICU/ward type that is not highlighted. Highlighted points keep the
# site colour used everywhere else in the report; the shape always carries the location, on
# the same mapping as Fig 17 (_location_marker_map).
_HIGHLIGHT_GREY = "#d3d3d3"


def _plot_location_scatter_highlight(
    highlight_groups: "list[str]",
    out_name: str,
    highlight_label: str,
    legend_out: str = None,
) -> Path:
    """
    Same (site x ICU) scatter as Fig 17, with only `highlight_groups` in colour.

    Shape = ICU/ward type on Fig 17's mapping; colour = contributing site for the highlighted
    types, light grey for every other type.

    No legend is drawn on the plot. When `legend_out` is given the full key (shape, colour,
    size) is written to that PNG instead, via _save_scatter_legend, so the figure can be
    placed at width without a legend box sitting over the data.
    """
    out = PAPER_PLOTS / _sfx(out_name)

    plot_df = _load_location_scatter_data()
    if plot_df.empty:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.text(0.5, 0.5, "No data available", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="#888")
        fig.savefig(out, dpi=150); plt.close(fig); return out

    all_groups = sorted(plot_df["group"].unique())
    group_marker = _location_marker_map(all_groups)

    hl_set = set(highlight_groups)
    grey = plot_df[~plot_df["group"].isin(hl_set)]
    colored = plot_df[plot_df["group"].isin(hl_set)]

    fig, ax = plt.subplots(figsize=(8, 7))

    # Background: every other ICU/ward type, same shape as Fig 17 but light grey.
    for _, row in grey.iterrows():
        sz = max(40, min(350, float(row["n"]) ** 0.5 * 8))
        ax.scatter(
            row["x"], row["y"],
            s=sz, c=_HIGHLIGHT_GREY, alpha=0.9,
            marker=group_marker.get(row["group"], "o"),
            edgecolors="white", linewidths=0.6, zorder=3,
        )

    # Highlighted: colour = site, shape = ICU/ward type, labelled like Fig 17.
    labeled: set = set()
    for _, row in colored.iterrows():
        color = site_color(row["site"])
        sz = max(40, min(350, float(row["n"]) ** 0.5 * 8))
        ax.scatter(
            row["x"], row["y"],
            s=sz, c=color, alpha=0.9,
            marker=group_marker.get(row["group"], "o"),
            edgecolors="white", linewidths=0.9, zorder=5,
            label=row["site"] if row["site"] not in labeled else None,
        )
        labeled.add(row["site"])
        # No per-point text: the shape key in the separate legend PNG identifies the type.

    ax.set_xlabel("Geometric mean hours from NE start to vasopressin initiation", fontsize=11)
    ax.set_ylabel("Mean NE dose in the hour before vasopressin initiation (\u03bcg/kg/min)", fontsize=11)
    ax.set_title(
        f"Location at NE Initiation: {highlight_label} Highlighted\n"
        "Each point = one ICU/ward type at one site",
        fontsize=12, fontweight="bold",
    )
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.8)
    for sp in ax.spines.values():
        sp.set_color("#cccccc")

    # No legend on the plot: the key goes to its own PNG (see the docstring). The scatter
    # calls carry `label=` for the site colours, so drop any legend matplotlib made for them.
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out.name}")

    if legend_out:
        _save_scatter_legend(
            group_marker, all_groups, highlight_groups,
            [x for x in SITES if x in set(colored["site"])], legend_out,
        )
    return out


def build_pressor_before_vaso_table_html() -> str:
    """Matches Table 31 from the consolidated report exactly:
    median distinct pressor count, N(%) per count-k with drug breakdown,
    median dose per non-NE drug, and in-hospital mortality by strategy."""
    summary_by_site, count_by_site, combo_by_site, dose_by_site = {}, {}, {}, {}
    for s in SITES:
        sm = _read_epi_csv(s, "pressor_count_summary.csv")
        ct = _read_epi_csv(s, "pressor_count_distribution.csv")
        cb = _read_epi_csv(s, "pressor_combo_breakdown.csv")
        do = _read_epi_csv(s, "pressor_dose_distribution.csv")
        if sm is not None and not sm.empty:
            summary_by_site[s] = sm.iloc[0]
        if ct is not None and not ct.empty:
            count_by_site[s] = ct
        if cb is not None and not cb.empty:
            combo_by_site[s] = cb
        if do is not None and not do.empty:
            dose_by_site[s] = do
    present = [s for s in SITES if s in summary_by_site]
    if not present:
        return ('<div class="missing">No pressor_count_summary.csv found for any site '
                '— rerun 04_epi_analysis.py at each site.</div>')

    hdr = "".join(
        f'<th style="background:{site_color(s)};color:white;">'
        f'{esc(s)} (n={int(summary_by_site[s]["n_ever_vaso"]):,})</th>'
        for s in present
    )
    hdr += '<th style="background:#555;color:white;">Pooled (all sites)</th>'

    rows_html = ""

    # ── Median (IQR) number of distinct pressors ──────────────────────────────
    cells, site_stats = "", []
    for s in present:
        row = summary_by_site[s]
        mean = _safe_float(row.get("mean_n_pressors"))
        sd   = _safe_float(row.get("sd_n_pressors"))
        med  = _safe_float(row.get("median_n_pressors"))
        q25  = _safe_float(row.get("q25_n_pressors"))
        q75  = _safe_float(row.get("q75_n_pressors"))
        n    = _safe_float(row.get("n_ever_vaso"))
        cells += f"<td>{fmt_median_iqr({'median': med, 'q25': q25, 'q75': q75} if med is not None else None, dp=1)}</td>"
        site_stats.append((mean, sd, n))
    pooled_mean, pooled_sd = pooled_mean_sd(_pl(site_stats, present))
    site_meds = [_safe_float(summary_by_site[s].get("median_n_pressors")) for s in present]
    cells += f"<td>{fmt_pooled_cont(pooled_mean, pooled_sd, _pl(site_meds, present), dp=2)}</td>"
    rows_html += f'<tr><td class="metric">Median No. of distinct pressors</td>{cells}</tr>'

    # ── N (%) by count k, with drug breakdown sub-lines for k ≥ 2 ────────────
    max_k = max(
        (int(count_by_site[s]["n_pressors"].max()) for s in present if s in count_by_site),
        default=0,
    )
    for k in range(1, max_k + 1):
        cells, pooled_pairs = "", []
        for s in present:
            cdf = count_by_site.get(s)
            row = (cdf[cdf["n_pressors"] == k].iloc[0]
                   if cdf is not None and (cdf["n_pressors"] == k).any() else None)
            n_pat = _safe_float(row.get("n_patients")) if row is not None else None
            n_tot = _safe_float(row.get("n_total"))    if row is not None else None
            main_line = (f"{n_pat / n_tot * 100:.1f}% ({int(n_pat):,}/{int(n_tot):,})"
                         if n_pat is not None and n_tot else "—")
            breakdown_lines = []
            cbdf = combo_by_site.get(s)
            if k >= 2 and cbdf is not None:
                sub = cbdf[cbdf["n_pressors"] == k]
                for _, brow in sub.sort_values("pct", ascending=False, na_position="last").iterrows():
                    drug_lbl = _PRESSOR_DOSE_LABELS.get(brow["drug"], brow["drug"])
                    bpct = _safe_float(brow.get("pct"))
                    bn   = _safe_float(brow.get("n_with_drug"))
                    btot = _safe_float(brow.get("n_total_at_k"))
                    if bpct is not None and bn is not None and btot:
                        breakdown_lines.append(
                            f"&emsp;{esc(drug_lbl)} {bpct:.1f}% ({int(bn):,}/{int(btot):,})")
                    else:
                        breakdown_lines.append(f"&emsp;{esc(drug_lbl)} —")
            cell_html = (main_line if not breakdown_lines
                         else main_line + "<br>" + "<br>".join(breakdown_lines))
            cells += f"<td>{cell_html}</td>"
            pooled_pairs.append((n_pat, n_tot))
        pct, num, den = pooled_prop(_pl(pooled_pairs, present))
        pooled_main = f"{pct:.1f}% ({num:,}/{den:,})" if pct is not None else "—"
        pooled_breakdown = []
        if k >= 2:
            for drug in _PRESSOR_DOSE_DRUGS:
                pairs = []
                for s in [x for x in present if x in POOL_SITES]:
                    cbdf = combo_by_site.get(s)
                    if cbdf is None:
                        continue
                    sub = cbdf[(cbdf["n_pressors"] == k) & (cbdf["drug"] == drug)]
                    if sub.empty:
                        continue
                    brow = sub.iloc[0]
                    pairs.append((_safe_float(brow.get("n_with_drug")),
                                  _safe_float(brow.get("n_total_at_k"))))
                bpct, bn, btot = pooled_prop(pairs)
                drug_lbl = _PRESSOR_DOSE_LABELS.get(drug, drug)
                if bpct is not None:
                    pooled_breakdown.append(
                        f"&emsp;{esc(drug_lbl)} {bpct:.1f}% ({bn:,}/{btot:,})")
        pooled_cell = f"<strong>{pooled_main}</strong>"
        if pooled_breakdown:
            pooled_cell += "<br>" + "<br>".join(pooled_breakdown)
        cells += f"<td>{pooled_cell}</td>"
        rows_html += (f'<tr><td class="metric">N (%) of patients on '
                      f'{k} pressor{"s" if k != 1 else ""}</td>{cells}</tr>')

    # ── Median (IQR) dose per non-NE drug (patient-hours with dose > 0) ───────
    for drug in _PRESSOR_DOSE_DRUGS:
        cells, site_stats = "", []
        for s in present:
            ddf = dose_by_site.get(s)
            row = (ddf[ddf["drug"] == drug].iloc[0]
                   if ddf is not None and (ddf["drug"] == drug).any() else None)
            mean = _safe_float(row.get("mean"))   if row is not None else None
            sd   = _safe_float(row.get("sd"))     if row is not None else None
            med  = _safe_float(row.get("median")) if row is not None else None
            q25  = _safe_float(row.get("q25"))    if row is not None else None
            q75  = _safe_float(row.get("q75"))    if row is not None else None
            n    = _safe_float(row.get("n_patient_hours")) if row is not None else None
            cells += f"<td>{fmt_median_iqr({'median': med, 'q25': q25, 'q75': q75} if med is not None else None, dp=3)}</td>"
            site_stats.append((mean, sd, n))
        pooled_mean, pooled_sd = pooled_mean_sd(_pl(site_stats, present))
        site_meds = [
            _safe_float(
                (dose_by_site[s][dose_by_site[s]["drug"] == drug].iloc[0].get("median")
                 if s in dose_by_site and (dose_by_site[s]["drug"] == drug).any() else None)
            )
            for s in present
        ]
        cells += f"<td>{fmt_pooled_cont(pooled_mean, pooled_sd, _pl(site_meds, present), dp=3)}</td>"
        rows_html += (f'<tr><td class="metric">Median dose — '
                      f'{esc(_PRESSOR_DOSE_LABELS[drug])} (µg/kg/min)</td>{cells}</tr>')

    # ── Mortality by strategy ─────────────────────────────────────────────────
    mort_by_site = {s: _read_epi_csv(s, "pressor_mortality_comparison.csv")
                    for s in present}
    mort_by_site = {s: v for s, v in mort_by_site.items()
                    if v is not None and not v.empty}
    if mort_by_site:
        rows_html += ('<tr><td class="metric" colspan="999" '
                      'style="background:#f0f0f0;font-weight:bold;">'
                      'In-hospital mortality by pressor strategy before vasopressin'
                      '</td></tr>')

        def _mort_row(label: str, grp_filter, drug_filter=None) -> str:
            cells, pooled_pairs = "", []
            for s in present:
                mdf = mort_by_site.get(s)
                if mdf is None:
                    cells += "<td>—</td>"
                    pooled_pairs.append((None, None))
                    continue
                row = mdf[grp_filter(mdf)]
                if drug_filter is not None:
                    row = row[drug_filter(row)]
                row = row.iloc[0] if not row.empty else None
                if row is None:
                    cells += "<td>—</td>"
                    pooled_pairs.append((None, None))
                    continue
                nd = _safe_float(row.get("n_deaths"))
                n  = _safe_float(row.get("n_patients"))
                if nd is not None and n is not None:
                    cells += f"<td>{nd / n * 100:.1f}% ({int(nd):,}/{int(n):,})</td>"
                    pooled_pairs.append((nd, n))
                else:
                    cells += "<td>—</td>"
                    pooled_pairs.append((None, None))
            pct, num, den = pooled_prop(_pl(pooled_pairs, present))
            cells += (f"<td><strong>{pct:.1f}% ({num:,}/{den:,})</strong></td>"
                      if pct is not None else "<td>—</td>")
            # Preserve leading &emsp; indent (raw HTML) without double-escaping it.
            if label.startswith("&emsp;"):
                metric_td = f'<td class="metric">&emsp;{esc(label[6:])}</td>'
            else:
                metric_td = f'<td class="metric">{esc(label)}</td>'
            return f'<tr>{metric_td}{cells}</tr>'

        rows_html += _mort_row(
            "Mortality — any other pressor before vaso",
            lambda df: df["group"] == "other_pressor_before_vaso",
        )
        rows_html += _mort_row(
            "Mortality — direct to vaso (NE only before vaso)",
            lambda df: df["group"] == "direct_to_vaso",
        )
        for drug in _PRESSOR_DOSE_DRUGS:
            lbl = _PRESSOR_DOSE_LABELS.get(drug, drug)
            rows_html += _mort_row(
                f"&emsp;Mortality — {lbl} before vaso",
                lambda df, _d=drug: (df["group"] == "drug_specific") & (df["drug"] == _d),
            )

    return f"""<div class="table-scroll">
<table class="data-tbl">
<thead><tr><th class="metric">Metric</th>{hdr}</tr></thead>
<tbody>{rows_html}</tbody>
</table></div>"""


def _build_pressor_mortality_table() -> str:
    """Table 4: raw mortality by strategy and drug-specific subgroup."""
    site_dfs = {s: _read_epi_csv(s, "pressor_mortality_comparison.csv") for s in SITES}
    site_dfs = {s: v for s, v in site_dfs.items() if v is not None}
    if not site_dfs:
        return '<div class="missing">No pressor_mortality_comparison.csv found.</div>'

    hdr = "".join(
        f'<th style="background:{site_color(s)};color:white;">{esc(s)}</th>'
        for s in site_dfs
    )
    hdr += '<th style="background:#555;color:white;">Pooled</th>'

    rows = ""
    # Top-level strategy rows
    for grp, lbl in [
        ("other_pressor_before_vaso", "Any other pressor before vasopressin"),
        ("direct_to_vaso",            "Direct to vasopressin (NE only)"),
    ]:
        cells, pool_pairs = "", []
        for s, df in site_dfs.items():
            row = df[df["group"] == grp]
            if "drug" in df.columns:
                row = row[row["drug"].isna()]
            if row.empty:
                cells += "<td>—</td>"
                pool_pairs.append((None, None))
                continue
            r = row.iloc[0]
            n = _safe_float(r.get("n_patients"))
            nd = _safe_float(r.get("n_deaths"))
            pct = _safe_float(r.get("mortality_pct"))
            if pct is not None and n is not None and nd is not None:
                cells += f"<td>{pct:.1f}% ({int(nd):,}/{int(n):,})</td>"
                pool_pairs.append((nd, n))
            else:
                cells += "<td>—</td>"
                pool_pairs.append((None, None))
        ppct, pn, pd_ = pooled_prop(_pl(pool_pairs, list(site_dfs)))
        pool_txt = f"{ppct:.1f}% ({pn:,}/{pd_:,})" if ppct is not None else "—"
        rows += f'<tr><td class="metric">{esc(lbl)}</td>{cells}<td>{pool_txt}</td></tr>'

    # Drug-specific rows
    all_drugs = sorted({
        str(r["drug"])
        for df in site_dfs.values()
        for _, r in df.iterrows()
        if "drug" in df.columns and not pd.isna(r.get("drug", pd.NA))
           and str(r.get("group", "")) == "drug_specific"
    })
    if all_drugs:
        rows += '<tr class="section-hdr"><td colspan="999">Drug-specific mortality (any use before vaso)</td></tr>'
        for drug in all_drugs:
            cells, pool_pairs = "", []
            for s, df in site_dfs.items():
                row = df[(df["group"] == "drug_specific") & (df["drug"] == drug)] if "drug" in df.columns else pd.DataFrame()
                if row.empty:
                    cells += "<td>—</td>"
                    pool_pairs.append((None, None))
                    continue
                r = row.iloc[0]
                n = _safe_float(r.get("n_patients"))
                nd = _safe_float(r.get("n_deaths"))
                pct = _safe_float(r.get("mortality_pct"))
                if pct is not None and n is not None and nd is not None:
                    cells += f"<td>{pct:.1f}% ({int(nd):,}/{int(n):,})</td>"
                    pool_pairs.append((nd, n))
                else:
                    cells += "<td>—</td>"
                    pool_pairs.append((None, None))
            ppct, pn, pd_ = pooled_prop(_pl(pool_pairs, list(site_dfs)))
            pool_txt = f"{ppct:.1f}% ({pn:,}/{pd_:,})" if ppct is not None else "—"
            rows += (f'<tr><td class="metric">&nbsp;&nbsp;{esc(_DRUG_LABELS.get(drug, drug))}</td>'
                     f'{cells}<td>{pool_txt}</td></tr>')

    return (f'<div class="table-scroll"><table class="data-tbl">'
            f'<thead><tr><th>Group</th>{hdr}</tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


def _build_logreg_table() -> str:
    """Table 5: adjusted OR for mortality by strategy."""
    site_dfs = {s: _read_epi_csv(s, "pressor_strategy_mortality_logreg.csv") for s in SITES}
    site_dfs = {s: v for s, v in site_dfs.items() if v is not None and not v.empty}
    if not site_dfs:
        return '<div class="missing">No pressor_strategy_mortality_logreg.csv found.</div>'

    hdr = "".join(
        f'<th style="background:{site_color(s)};color:white;">{esc(s)}</th>'
        for s in site_dfs
    )
    rows = ""
    for lbl, col_or_fn in [
        ("Adjusted OR (95% CI)", "or"),
        ("p-value",              "pval"),
        ("N observations",       "n_obs"),
    ]:
        cells = ""
        for s, df in site_dfs.items():
            r = df.iloc[0]
            if lbl == "Adjusted OR (95% CI)":
                ore = _safe_float(r.get("or_est"))
                orl = _safe_float(r.get("or_lo"))
                orh = _safe_float(r.get("or_hi"))
                if ore is not None:
                    cells += (f"<td>{ore:.2f} ({orl:.2f}–{orh:.2f})</td>"
                              if orl and orh else f"<td>{ore:.2f}</td>")
                else:
                    cells += "<td>—</td>"
            elif lbl == "p-value":
                pv = _safe_float(r.get("pval"))
                cells += (f"<td>{'<0.001' if pv < 0.001 else f'{pv:.3f}'}</td>"
                          if pv is not None else "<td>—</td>")
            else:
                n = _safe_float(r.get("n_obs"))
                cells += f"<td>{int(n):,}</td>" if n else "<td>—</td>"
        rows += f'<tr><td class="metric">{esc(lbl)}</td>{cells}</tr>'

    # Covariates row
    first_r = list(site_dfs.values())[0].iloc[0]
    cov_str = str(first_r.get("covariates", "")).replace("_", " ").replace(";", ";")
    rows += (f'<tr><td class="metric">Adjusted for</td>'
             f'<td colspan="{len(site_dfs)}" style="font-size:0.85em;">{esc(cov_str)}</td></tr>')

    return (f'<div class="table-scroll"><table class="data-tbl">'
            f'<thead><tr><th>Metric</th>{hdr}</tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


def _build_psm_table() -> str:
    """Table 6: PSM-matched outcomes."""
    site_dfs = {s: _read_epi_csv(s, "pressor_strategy_psm_outcomes.csv") for s in SITES}
    site_dfs = {s: v for s, v in site_dfs.items() if v is not None and not v.empty}
    if not site_dfs:
        return '<div class="missing">No pressor_strategy_psm_outcomes.csv found.</div>'

    hdr = "".join(
        f'<th style="background:{site_color(s)};color:white;">{esc(s)}</th>'
        for s in site_dfs
    )
    hdr += '<th style="background:#555;color:white;">Pooled</th>'

    rows = ""
    for grp, lbl in [
        ("other_pressor_before_vaso", "Mortality — other pressor before vaso"),
        ("direct_to_vaso",            "Mortality — direct to vasopressin"),
    ]:
        cells, pool_pairs = "", []
        for s, df in site_dfs.items():
            row = df[df["group"] == grp]
            if row.empty:
                cells += "<td>—</td>"
                pool_pairs.append((None, None))
                continue
            r = row.iloc[0]
            nm = _safe_float(r.get("n_matched"))
            nd = _safe_float(r.get("n_deaths"))
            pct = _safe_float(r.get("mortality_pct"))
            if pct is not None and nm and nd is not None:
                cells += f"<td>{pct:.1f}% ({int(nd):,}/{int(nm):,})</td>"
                pool_pairs.append((nd, nm))
            else:
                cells += "<td>—</td>"
                pool_pairs.append((None, None))
        ppct, pn, pd_ = pooled_prop(_pl(pool_pairs, list(site_dfs)))
        pool_txt = f"{ppct:.1f}% ({pn:,}/{pd_:,})" if ppct is not None else "—"
        rows += f'<tr><td class="metric">{esc(lbl)}</td>{cells}<td>{pool_txt}</td></tr>'

    # N pairs row
    cells = ""
    for s, df in site_dfs.items():
        row = df[df["group"] == "other_pressor_before_vaso"]
        nm = _safe_float(row.iloc[0].get("n_matched")) if not row.empty else None
        cells += f"<td>{int(nm):,}</td>" if nm else "<td>—</td>"
    cells += "<td>—</td>"
    rows += f'<tr><td class="metric">N matched pairs (1:1 NNM)</td>{cells}</tr>'

    return (f'<div class="table-scroll"><table class="data-tbl">'
            f'<thead><tr><th>Metric</th>{hdr}</tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


def _fmt_n_pct(n, pct) -> str:
    if n is None or pd.isna(n):
        return "—"
    return f"{int(n):,} ({pct:.1f}%)" if pct is not None and pd.notna(pct) else f"{int(n):,}"


def build_vasopressor_combinations_table_html() -> str:
    p = RESULTS_DIR / f"vasopressor_combinations_{COHORT}{SUFFIX}.csv"
    if not p.exists():
        return f'<div class="missing">{esc(p.name)} not found — run 09_cohort_descriptives.py.</div>'
    df = pd.read_csv(p)
    drugs = [d for d in ["VASO", "NE", "PHENYL", "DOPA", "EPI", "ANGII"] if d in set(df["drug"])]
    combo = [d for d in drugs if f"n_combined_{d}" in df.columns]
    head = (["Site", "N", "Vasopressor", "Any use", "Single agent", "First agent"]
            + [f"+ {d}" for d in combo])
    rows = []
    for site in list(dict.fromkeys(df["site"])):
        sub = df[df["site"] == site].set_index("drug")
        for d in drugs:
            if d not in sub.index:
                continue
            r = sub.loc[d]
            cells = [site, f"{int(r['n_total_patients']):,}", d,
                     _fmt_n_pct(r.get("n_any_use"), r.get("pct_any_use")),
                     _fmt_n_pct(r.get("n_single_agent"), r.get("pct_single_agent")),
                     _fmt_n_pct(r.get("n_first_agent"), r.get("pct_first_agent"))]
            cells += ["—" if c == d else _fmt_n_pct(r.get(f"n_combined_{c}"), r.get(f"pct_combined_{c}"))
                      for c in combo]
            rows.append(cells)
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="table-scroll"><table class="data-tbl"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def build_vaso_timing_table_html() -> str:
    p = RESULTS_DIR / f"vaso_timing_{COHORT}{SUFFIX}.csv"
    if not p.exists():
        return f'<div class="missing">{esc(p.name)} not found — run 09_cohort_descriptives.py.</div>'
    df = pd.read_csv(p)
    sites = [s for s in dict.fromkeys(df["site"]) if not str(s).startswith("Pooled")]
    pooled = next((s for s in dict.fromkeys(df["site"]) if str(s).startswith("Pooled")), None)
    head = ["Co-drug", "When"] + sites + ([f"{pooled}: n (%)"] if pooled else [])
    rows = []
    for d in [x for x in ["NE", "PHENYL", "DOPA", "EPI", "ANGII"] if x in set(df["drug"])]:
        for when, lbl in [("before", "Before vasopressin"), ("after", "After vasopressin"), ("all", "Any time")]:
            sub = df[(df["drug"] == d) & (df["direction"] == when)]
            if sub.empty:
                continue
            cells = [d, lbl]
            for s in sites:
                r = sub[sub["site"] == s]
                if r.empty:
                    cells.append("—")
                    continue
                r = r.iloc[0]
                if bool(r.get("suppressed")) or pd.isna(r.get("median_h")):
                    cells.append(f"{int(r['n'])} (n<11)" if int(r["n"]) < 11 else f"{int(r['n']):,}")
                else:
                    cells.append(f"{r['median_h']:.1f} [{r['q25_h']:.1f}, {r['q75_h']:.1f}] (n={int(r['n']):,})")
            if pooled:
                r = sub[sub["site"] == pooled]
                cells.append(_fmt_n_pct(r.iloc[0]["n"], r.iloc[0]["pct_of_vaso"]) if len(r) else "—")
            rows.append(cells)
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="table-scroll"><table class="data-tbl"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def section4_html() -> str:
    parts = [
        '<div class="section" id="section-4">',
        '<div class="question-box"><h4>Research question</h4>'
        '<p>Who gets another vasopressor before vasopressin? '
        'What pressors are used, why are they chosen, '
        'and what is the outcome impact?</p></div>',
        '<h3>4A — What pressors do patients receive before vasopressin?</h3>',
    ]

    # Fig 4: dose contribution by hour
    f4 = ms_png("ms_dose_contribution_by_hour")
    parts.append(
        figure_block(
            img_tag(f4, "NEE contribution per drug 24h before vasopressin"),
            "Pooled Mean NEE-Equivalent Contribution per Drug in the 24 Hours Before "
            "Vasopressin Initiation — Sepsis-3 (CMS)",
            (
                "Stacked bar chart showing the mean norepinephrine-equivalent dose (µg/kg/min) "
                "contributed by each vasopressor drug at each of the 24 hours before first "
                "vasopressin administration (hour 0 = vasopressin start). "
                "Norepinephrine contributes the majority of pressor burden throughout the "
                "pre-vasopressin period; contributions from phenylephrine, epinephrine, "
                "dopamine, and angiotensin II reflect supplementation strategies at "
                "individual sites. NEE weights: NE×1, epinephrine×1, phenylephrine×0.1, "
                "dopamine×0.01, angiotensin II×10."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Fig 5: dose contribution by NEE bin
    f5 = ms_png("ms_dose_contribution_by_nee_bin")
    parts.append(
        figure_block(
            img_tag(f5, "NEE contribution per drug by NEE dose bin"),
            "Pooled Mean NEE-Equivalent Contribution per Drug, by NEE Dose Bin "
            "(All Patient-Hours) — Sepsis-3 (CMS)",
            (
                "Decomposition of total pressor burden by contributing drug, stratified "
                "by total NEE dose at vasopressin initiation. "
                "At higher dose bins, contributions from supplemental vasopressors become "
                "more prominent, suggesting multi-agent escalation precedes vasopressin "
                "initiation for the highest-burden patients. "
                "Each bar represents the mean NEE-equivalent contribution across all "
                "patient-hours within that dose bin."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Fig 6: patients receiving each vasopressor over 120h
    f6 = ms_png("ms_pressor_counts_full_traj_with_vaso")
    parts.append(
        figure_block(
            img_tag(f6, "Patients on each vasopressor over 120h trajectory"),
            "Patients Receiving Each Vasopressor Over the Full 120-Hour Trajectory, "
            "Including Vasopressin — Sepsis-3 (CMS)",
            (
                "Number of patients actively receiving each vasopressor at each trajectory "
                "hour (hour 0 = norepinephrine initiation). Vasopressin (black) rises "
                "sharply over the first 24–48 hours while norepinephrine use remains "
                "sustained. Smaller counts for phenylephrine, epinephrine, dopamine, and "
                "angiotensin II reflect site-specific supplementation practices. "
                "Patients who were never on vasopressin contribute to all non-vasopressin "
                "drug counts."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Fig 7 (NEW): pressor strategy bars
    f7 = _plot_pressor_strategy_bars()
    parts.append(
        figure_block(
            img_tag(f7, "Pre-vasopressin pressor strategy distribution by site"),
            "Pre-Vasopressin Pressor Strategy Distribution, by Site — Sepsis-3 (CMS)",
            (
                "Proportion of vasopressin recipients in each pre-vasopressin pressor "
                "strategy: norepinephrine only escalated directly to vasopressin "
                "(gray), or norepinephrine plus one or more supplemental vasopressors "
                "initiated before vasopressin (colored by drug). "
                "For patients with NE + 1 additional drug, the breakdown by supplemental "
                "agent is shown. 'NE + ≥2 others' includes patients who received two or "
                "more non-NE vasopressors before vasopressin. "
                "Site variation reflects local formulary constraints, protocol differences, "
                "and prescribing culture."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Four-block version: vasopressin receipt x outcome x pressor combination
    f7b = _plot_pressor_strategy_outcome_bars()
    parts.append(
        figure_block(
            img_tag(f7b, "Pressor strategy by vasopressin receipt and outcome"),
            "Pressor Strategy by Vasopressin Receipt and Outcome, Among All NE-Initiating Patients — Sepsis-3 (CMS)",
            (
                "Every norepinephrine-initiating patient appears exactly once. Colour encodes the "
                "mutually exclusive pressor combination received before vasopressin (or, for patients "
                "who never received it, across the whole trajectory). Hatch encodes the block: "
                "diagonal stripes for patients who received vasopressin and dots for those who did "
                "not, with a white hatch for survivors and a black hatch for deaths. Thick black "
                "rules separate the four blocks, which run vasopressin (survived, then died) "
                "followed by no vasopressin (survived, then died). Angiotensin II is not shown "
                "because no patient at any contributing CLIF site received it. Cells with fewer "
                "than 11 patients are suppressed at the contributing site and read as zero here."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Same crosstab with the outcome dimension collapsed
    f7c = _plot_pressor_strategy_vaso_bars()
    parts.append(
        figure_block(
            img_tag(f7c, "Pressor strategy by vasopressin receipt"),
            "Pressor Strategy by Vasopressin Receipt, Among All NE-Initiating Patients \u2014 Sepsis-3 (CMS)",
            (
                "The same patients and the same mutually exclusive pressor combinations as the "
                "previous figure, with the survived/died dimension collapsed: patients who received "
                "vasopressin are plotted above the axis and those who did not below it, so the two "
                "halves sum to 100% of each site's norepinephrine-initiating patients. Colour "
                "encodes the pressor combination received before vasopressin, or across the whole "
                "trajectory for patients who never received it."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Paired slope view of the same crosstab
    f7d = _plot_pressor_strategy_slope()
    parts.append(
        figure_block(
            img_tag(f7d, "Pressor combination paired by vasopressin receipt"),
            "Pressor Combination Before Vasopressin, Paired by Vasopressin Receipt \u2014 Sepsis-3 (CMS)",
            (
                "Each line connects one pressor combination at one site between patients who did "
                "not receive vasopressin (left) and those who did (right). The y value is that "
                "combination's share within each group, so both sides sum to 100% and a flat line "
                "means the pressor mix was the same regardless of whether vasopressin followed. "
                "Colour encodes the combination and marker encodes the site; pairs are nudged "
                "horizontally per site so overlapping points remain separable."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Same pairing, split on outcome instead of vasopressin receipt
    f7e = _plot_pressor_strategy_slope(pair_by="outcome")
    parts.append(
        figure_block(
            img_tag(f7e, "Pressor combination paired by outcome"),
            "Pressor Combination Before Vasopressin, Paired by Outcome \u2014 Sepsis-3 (CMS)",
            (
                "As the previous figure, but each line connects one pressor combination at one "
                "site between patients who survived (left) and those who died (right), summed "
                "over vasopressin receipt. The y value is that combination's share within each "
                "outcome group, so both sides sum to 100% and a flat line means the pressor mix "
                "was the same among survivors and deaths."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Vasopressin receipt paired within each combination
    f7f = _plot_pressor_strategy_paired_stack()
    f7h = _plot_pressor_strategy_paired_stack(nee_min=0.15)
    f7g = _plot_ne_only_outcome()
    parts.append(
        figure_block(
            img_tag(f7f, "Pressor strategy with vasopressin receipt paired within combination"),
            "Pressor Strategy With Vasopressin Receipt Paired Within Each Combination \u2014 Sepsis-3 (CMS)",
            (
                "The same patients and combinations as the preceding figures, stacked so that each "
                "combination's vasopressin and no-vasopressin segments sit adjacently: for every "
                "pressor combination, patients who received vasopressin (plain fill) are followed "
                "immediately by those who did not (black diagonal stripes), with a thin rule "
                "closing each pair. Colour encodes the combination. Bars total 100% of each "
                "site's norepinephrine-initiating patients."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Same figure restricted to patients whose shock reached a meaningful NE dose
    parts.append(
        figure_block(
            img_tag(f7h, "Pressor strategy paired within combination, peak pre-vasopressin NEE > 0.15"),
            "Pressor Strategy With Vasopressin Receipt Paired Within Each Combination, "
            "Peak Pre-Vasopressin NEE > 0.15 μg/kg/min — Sepsis-3 (CMS)",
            (
                "As the preceding figure, restricted to patients whose peak norepinephrine-equivalent "
                "dose during the pre-vasopressin window exceeded 0.15 μg/kg/min. The peak is taken "
                "over that window rather than the whole trajectory because post-vasopressin dose is "
                "itself affected by vasopressin and so cannot describe severity at the point the "
                "vasopressin decision was made; patients started on vasopressin in their first hour "
                "have no such window and are therefore excluded. Bars total 100% of the restricted "
                "group at each site, so shares are not comparable with the unrestricted figure in "
                "absolute terms."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # The 2x2 that the combination-coloured figures cannot show legibly
    parts.append(
        figure_block(
            img_tag(f7g, "Vasopressin receipt and mortality among NE-only patients"),
            "Vasopressin Receipt and In-Hospital Mortality Among NE-Only Patients — Sepsis-3 (CMS)",
            (
                "Restricted to patients whose only vasoactive besides vasopressin was "
                "norepinephrine, which is roughly 85% of norepinephrine initiators at every "
                "site. Patients who received vasopressin are plotted above the axis and those "
                "who did not below it, with deaths stacked against the axis on both sides; "
                "percentages are of each site's NE-only patients, so the two halves sum to 100%. "
                "The higher mortality among vasopressin recipients is confounded by indication "
                "and is not a treatment effect: escalation to vasopressin on norepinephrine "
                "alone marks worsening shock, and receipt requires surviving long enough to "
                "receive it. The adjusted comparison is the discrete-time initiation hazard "
                "model, not this figure."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Table 3: pressor count / dose
    parts.append(
        table_block(
            build_pressor_before_vaso_table_html(),
            "Number of Distinct Pressors and Dose of Each, Between Norepinephrine Start "
            "and Vasopressin Initiation, by Site — Sepsis-3 (CMS)",
            abbrevs=_ABBREVS_PRESSOR,
            extra_note=(
                "Pressor count includes norepinephrine itself. "
                "'Direct to vaso' = received no non-NE vasopressor before vasopressin. "
                "Drug breakdown sub-lines show, among patients on exactly k pressors, "
                "which non-NE drugs were used (not mutually exclusive for k ≥ 3). "
                "Dose = median (IQR) µg/kg/min across patient-hours with dose > 0. "
                "Cells with fewer than 11 patients are suppressed."
            ),
        )
    )

    parts.append(
        table_block(
            build_vasopressor_combinations_table_html(),
            "Vasopressor Combinations: Any Use, Single-Agent Use, First Agent, and Co-Administration, "
            "by Site and Pooled — Sepsis-3 (CMS)",
            abbrevs=_ABBREVS_PRESSOR + [("VASO", "vasopressin"), ("PHENYL", "phenylephrine"),
                                        ("DOPA", "dopamine")],
            extra_note=("Any use = ever received; single agent = sole vasopressor; first agent = first "
                        "vasopressor started; + X = co-administered with X at any point. Counts are "
                        "additive across sites; percentages use each row's own denominator."),
        )
    )
    parts.append(
        table_block(
            build_vaso_timing_table_html(),
            "Timing of Co-Vasopressors Relative to Vasopressin Initiation, by Site — Sepsis-3 (CMS)",
            abbrevs=_ABBREVS_PRESSOR,
            extra_note=("Median [IQR] hours from vasopressin start (negative = before, positive = after), "
                        "shown per site: medians and IQRs cannot be combined from site summaries. The "
                        "pooled column reports patient counts only. Cells with fewer than 11 patients "
                        "are suppressed."),
        )
    )

    parts.append('<h3>4B — Why do patients receive another pressor before vasopressin?</h3>')

    # Fig 8 (NEW): enrichment bar chart
    f8 = _plot_pressor_enrichment_bars()
    parts.append(
        figure_block(
            img_tag(f8, "Enrichment of pre-vaso other-pressor use by clinical setting"),
            "Enrichment of Pre-Vasopressin Other-Pressor Use by Hospital Type and "
            "ICU Type — Sepsis-3 (CMS)",
            (
                "Proportion of vasopressin recipients who received any non-norepinephrine "
                "vasopressor before vasopressin initiation, stratified by "
                "ICU/ward type (left panel) and hospital type (right panel). "
                "Bars represent the percentage per category at each site. "
                "Cardiac and cardiothoracic ICUs show higher rates of supplemental pressor "
                "use, consistent with hemodynamic protocols in those settings. "
                "Community hospitals may differ from academic centers in available "
                "formulary (e.g., restricted angiotensin II access)."
            ),
            abbrevs=[
                ("ICU", "intensive care unit"),
                ("NE", "norepinephrine"),
                ("MICU", "medical ICU"),
                ("SICU", "surgical ICU"),
                ("CICU", "cardiac ICU"),
            ],
        )
    )

    parts.append('<h3>4C — What is the outcome impact of receiving another pressor before vasopressin?</h3>')

    # Fig 9 (NEW): KM by strategy
    f9, site_pvals = _plot_km_by_strategy()
    parts.append(
        figure_block(
            img_tag(f9, "KM survival by pre-vasopressin pressor strategy"),
            "Kaplan-Meier Survival Curves by Pre-Vasopressin Pressor Strategy — "
            "Sepsis-3 (CMS)",
            (
                "Time-to-in-hospital-death from norepinephrine initiation (t=0), "
                "stratified by whether patients received any non-norepinephrine "
                "vasopressor before vasopressin initiation ('other pressor before vaso', "
                "red) versus those who escalated directly from norepinephrine to "
                "vasopressin ('direct to vasopressin', blue). "
                "Survival estimates are pooled across sites using sample-size weighting. "
                "Shaded bands = 95% CI. Number-at-risk table below. "
                "Competing events (hospital discharge alive) are not modeled; "
                "KM estimates therefore represent an upper bound on mortality risk. "
                "This unadjusted comparison reflects differences in patient severity and "
                "prescribing practice — see adjusted and PSM analyses in Tables 5 and 6."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Log-rank p-value table (site-level, from summary KM data)
    if site_pvals:
        def _fmt_p(p):
            if p is None:
                return "—"
            if p < 0.001:
                return "< 0.001"
            return f"{p:.3f}"

        rows_html = ""
        for s, pv in site_pvals.items():
            # Pull N per strategy from the survival CSV
            df_s = _read_epi_csv(s, "pressor_strategy_survival.csv")
            n_direct = n_other = "—"
            if df_s is not None:
                for strat, col in [("direct_to_vaso", "n_direct"), ("other_pressor_before_vaso", "n_other")]:
                    sub = df_s[df_s["pressor_strategy"] == strat]
                    if not sub.empty:
                        val = int(sub["n_total"].iloc[0])
                        if col == "n_direct":
                            n_direct = f"{val:,}"
                        else:
                            n_other = f"{val:,}"
            rows_html += (
                f"<tr><td class='metric'>{s}</td>"
                f"<td style='text-align:right'>{n_direct}</td>"
                f"<td style='text-align:right'>{n_other}</td>"
                f"<td style='text-align:center'><b>{_fmt_p(pv)}</b></td></tr>"
            )

        pval_table_html = (
            "<p class='table-title' style='margin-top:8px'>"
            "Site-Level Log-Rank p-Values — KM by Pre-Vasopressin Pressor Strategy</p>"
            "<table class='data-tbl' style='max-width:540px'>"
            "<thead><tr>"
            "<th>Site</th>"
            "<th style='text-align:right'>N — Direct to vasopressin</th>"
            "<th style='text-align:right'>N — Other pressor first</th>"
            "<th style='text-align:center'>Log-rank p</th>"
            "</tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            "</table>"
            "<p class='table-footnote'>"
            "Log-rank p-value computed per site from KM summary statistics "
            "(incremental observed vs. expected events at each 6-h time point, Mantel-Cox). "
            "Pooled patient-level log-rank is not available in the federated setting."
            "</p>"
        )
        parts.append(pval_table_html)

    # Table 4: raw mortality
    parts.append(
        table_block(
            _build_pressor_mortality_table(),
            "In-Hospital Mortality by Pressor Strategy Before Vasopressin — Sepsis-3 (CMS)",
            abbrevs=_ABBREVS_PRESSOR,
            extra_note=(
                "Unadjusted mortality rates. 'Drug-specific' rows show mortality among "
                "all vasopressin recipients who received that drug at any point before "
                "vasopressin (not mutually exclusive). "
                "Cells with fewer than 11 patients are suppressed (–)."
            ),
        )
    )

    # Table 5: adjusted OR
    parts.append(
        table_block(
            _build_logreg_table(),
            "Adjusted Odds Ratio for In-Hospital Mortality: Other Pressor Before "
            "Vasopressin vs. Direct to Vasopressin — Sepsis-3 (CMS)",
            abbrevs=_ABBREVS_PRESSOR,
            extra_note=(
                "Logistic regression fitted independently at each site. "
                "OR >1 indicates higher odds of in-hospital death among patients who "
                "received any non-NE vasopressor before vasopressin relative to direct "
                "escalation. Models adjusted for severity at vasopressin initiation "
                "(SOFA, NE dose, MAP, lactate, age) and ICU type; hospital type dropped "
                "if collinear. Results are not meta-analysed across sites — compare "
                "direction and magnitude rather than pooling."
            ),
        )
    )

    # Fig 10 (NEW): 3-panel outcome
    f10 = _plot_pressor_outcome_3panel()
    parts.append(
        figure_block(
            img_tag(f10, "3-panel outcome summary by pressor strategy"),
            "Unadjusted Mortality, Adjusted OR, and PSM-Matched Outcome by Pressor "
            "Strategy — Sepsis-3 (CMS)",
            (
                "Three complementary evidence panels for the mortality comparison between "
                "patients who received another vasopressor before vasopressin vs. those "
                "who escalated directly. "
                "Left: pooled unadjusted in-hospital mortality rates (bars) with "
                "site-level rates (dots). "
                "Center: adjusted odds ratios from site-level logistic regression "
                "(point estimate + 95% CI; vertical dashed line = OR 1.0). "
                "Right: propensity score-matched outcomes (squares = other-first, "
                "circles = direct; risk difference annotated). "
                "Convergence across all three panels would support a causal interpretation; "
                "divergence suggests residual confounding."
            ),
            abbrevs=_ABBREVS_PRESSOR,
        )
    )

    # Table 6: PSM outcomes
    parts.append(
        table_block(
            _build_psm_table(),
            "Propensity Score-Matched Mortality: Other Pressor Before Vasopressin vs. "
            "Direct to Vasopressin — Sepsis-3 (CMS)",
            abbrevs=_ABBREVS_PRESSOR,
            extra_note=(
                "1:1 nearest-neighbour matching on logit of propensity score "
                "(caliper = 0.2 × SD of logit PS). "
                "PS model covariates: SOFA, NE dose, MAP, lactate, age at vasopressin "
                "initiation, and ICU type dummies. "
                "NNM = nearest-neighbour matching; see pressor_strategy_psm_balance.csv "
                "for covariate balance before and after matching."
            ),
        )
    )

    parts.append("</div>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# ── Section 5: Sources of variation ──────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def _html_df(df: pd.DataFrame) -> str:
    th = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f'<div class="table-scroll"><table class="data-tbl"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _result_path(name: str) -> Path:
    """Same arm-first resolution as _fig, for CSV / JSON tables."""
    cand = MODEL_RESULTS / name
    return cand if cand.exists() else RESULTS_DIR / name


def _read_result(name: str):
    p = _result_path(name)
    try:
        return pd.read_csv(p) if p.exists() else None
    except Exception:
        return None


def _site_effects_table() -> str:
    eff = _read_result(f"site_effects_{COHORT}{SUFFIX}.csv")
    if eff is None:
        return f'<div class="missing">site_effects_{COHORT}{SUFFIX}.csv not found — run 08_cross_site_variation_analysis.py.</div>'
    if "cloglog" not in eff.columns:
        return (f'<div class="missing">site_effects_{COHORT}{SUFFIX}.csv predates the complementary '
                'log-log model (it still has a <code>logit</code> column) — re-run 05 at each site, then 08.</div>')
    dlp = _result_path(f"site_effects_dl_{COHORT}{SUFFIX}.json")
    dl = json.loads(dlp.read_text(encoding="utf-8")) if dlp.exists() else {}
    rows = [[r.site, f"{int(r.n_patients):,}", f"{r.cloglog:.2f} ({r.cloglog - 1.96 * r.se:.2f}, {r.cloglog + 1.96 * r.se:.2f})",
             f"{100 * r.p_ref:.1f}%", r.icu_ref, getattr(r, "device_ref", "")] for r in eff.itertuples()]
    if dl.get("k"):
        # cloglog inverse link: h = 1 - exp(-exp(eta))
        pm = 1 - np.exp(-np.exp(np.clip(dl["mu"], -500, 30)))
        rows.append([f"DL pooled (k={dl['k']})", "", f"{dl['mu']:.2f} ({dl['ci_lo']:.2f}, {dl['ci_hi']:.2f})",
                     f"{100 * pm:.1f}%", f"τ²={dl['tau2']:.3f}; I²={100 * dl['I2']:.0f}%",
                     f"ICC={dl['icc']:.3f}; MHR={dl.get('mhr', float('nan')):.2f}"])
    return _html_df(pd.DataFrame(rows, columns=["Site", "Patients", "Site effect, cloglog (95% CI)",
                                                 "P(vasopressin starts in the hour), reference patient",
                                                 "Reference ICU type / heterogeneity", "Reference device / ICC, MHR"]))


def _variance_table() -> str:
    va = _read_result(f"variance_attribution_{COHORT}{SUFFIX}.csv")
    if va is None:
        return f'<div class="missing">variance_attribution_{COHORT}{SUFFIX}.csv not found — run 08.</div>'
    wide = va.pivot_table(index="component", columns="site", values="pct", aggfunc="first")
    order = [c for c in ["Age", "P/F ratio", "Creatinine", "Platelets", "Bilirubin", "GCS", "Lactate",
                         "RRT", "Device category",
                         "NEE dose", "Time on NE", "ICU type", "Site", "Unexplained"] if c in wide.index]
    wide = wide.loc[order]
    cols = [c for c in wide.columns if not str(c).startswith("All ")] + [c for c in wide.columns if str(c).startswith("All ")]
    out = wide[cols].round(1).astype(str) + "%"
    out.insert(0, "Component", out.index)
    return _html_df(out.reset_index(drop=True))


def _p_reference_table() -> str:
    pr = _read_result(f"p_vaso_reference_{COHORT}{SUFFIX}.csv")
    if pr is None:
        return f'<div class="missing">p_vaso_reference_{COHORT}{SUFFIX}.csv not found — run 08.</div>'
    ts = sorted(pr["t_hours"].unique())

    def cell(r):
        if pd.isna(r["p_lo"]):
            return f"{100 * r['p']:.1f}%"
        return f"{100 * r['p']:.1f}% ({100 * r['p_lo']:.1f}–{100 * r['p_hi']:.1f})"

    rows = []
    for who in dict.fromkeys(pr["who"]):
        sub = pr[pr["who"] == who].set_index("t_hours")
        rows.append([who] + [cell(sub.loc[t]) if t in sub.index else "—" for t in ts])
    return _html_df(pd.DataFrame(rows, columns=["Site / model"] + [f"t = {int(t)} h" for t in ts]))


def _coefficient_table() -> str:
    cw = _read_result(f"coefficient_table_all_models_{COHORT}_wide.csv")
    if cw is None:
        return f'<div class="missing">coefficient_table_all_models_{COHORT}_wide.csv not found — run 08.</div>'
    cols = list(cw.columns)
    if VERSION == "clif":
        cols = [c for c in cols if not str(c).startswith("MIMIC") and "with_mimic" not in str(c)]
    else:
        cols = [c for c in cols if not (str(c).startswith("DL pooled (") and "with_mimic" not in str(c))]
    return _html_df(cw[cols].drop(columns=["term"], errors="ignore").rename(columns={"label": "Covariate"}).fillna("—"))


def _fig(stem: str, svg: bool = False) -> Path:
    """Locate a figure, preferring this model arm's folder over the arm-invariant one.

    08 writes into models/<arm>/; 07, 09 and this script write at the cohort level. Returning
    the arm-level path when it exists means the report shows THIS arm's site effects and
    variance attribution, while still finding the shared figures. When neither exists the
    cohort-level path is returned so the caller's own missing-file message names it.
    """
    name = f"{stem}.{'svg' if svg else 'png'}"
    cand = MODEL_PLOTS / name
    return cand if cand.exists() else CROSS_PLOTS / name


def section5_html() -> str:
    pool_note = ("CLIF sites only." if VERSION == "clif" else
                 "CLIF sites plus MIMIC-all and MIMIC-anchoryears (supplement). MIMIC-all is shown but not "
                 "pooled, because it contains every MIMIC-anchoryears patient.")
    parts = [
        '<div class="section" id="section-5">',
        '<div class="question-box"><h4>Research question</h4>'
        '<p>What is the source of variation in vasopressin use? How much is attributable to patients, '
        'ICU type, and site, and what does a reference patient\'s probability of receiving vasopressin '
        'look like across sites and over time? ' + esc(pool_note) + '</p></div>',
        '<h3>5A — Site effects</h3>',
    ]
    # Keep in step with REF_* in code/05_site_variation_analysis.py and REF in 08. These are the
    # medians of each covariate at the vasopressin initiation hour among initiators, pooled over
    # the CLIF sites and weighted by initiator count (n = 4,486).
    ref_txt = ("age 65 y, P/F 205 mmHg, invasive mechanical ventilation, creatinine 1.75 mg/dL, no RRT, "
               "platelets 173 ×10³/µL, bilirubin 0.9 mg/dL, GCS 7, NEE 0.163 µg/kg/min, t = 5 h")
    ref_txt_nonee = ("age 65 y, P/F 205 mmHg, invasive mechanical ventilation, creatinine 1.75 mg/dL, no RRT, "
                     "platelets 173 ×10³/µL, bilirubin 0.9 mg/dL, GCS 7")
    ref_basis = ("The reference patient is the median of each covariate at the vasopressin initiation "
                 "hour among patients who start vasopressin, pooled across the CLIF sites and weighted "
                 "by initiator count. It is therefore conditioned on the outcome: it describes the "
                 "patient clinicians treat, not the average patient at risk.")
    model_txt = ("cloglog[P(vasopressin starts in the hour)] ~ age + P/F ratio + respiratory device category + creatinine "
                 "+ RRT + platelets + bilirubin + GCS + ICU type + restricted cubic spline of NEE (4 knots) "
                 "+ (1 | ICU unit) + (1 | hospital); fit on the hours up to and including each patient&#8217;s first "
                 "vasopressin hour, with NEE taken from the previous hour (the dose the clinician saw before acting)")
    model_note = ("ICU type is a fixed effect; ICU unit and hospital enter as random intercepts, so the coefficients "
                  "describe an average unit in an average hospital. Hours since norepinephrine start is not a covariate, "
                  "so the baseline hourly hazard is constant over the hours a patient spends on norepinephrine. Where "
                  "neither grouping factor is identifiable at a site &#8212; no ICU unit recorded and a single hospital "
                  "&#8212; that site contributes the fixed effects only.")
    link_txt = ("The link is complementary log-log rather than logit, so the model is the grouped-time analogue of a Cox "
                "proportional-hazards model: exp(&#946;) is a hazard ratio for starting vasopressin in the hour, and the "
                "coefficients do not depend on the width of the hourly interval.")

    parts.append(figure_block(
        img_tag(_fig(f"site_effects_forest_{COHORT}{SUFFIX}"), "Site effects"),
        "Site Effects on the Complementary Log-Log Hourly Hazard of Starting Vasopressin, for the Reference Patient — Sepsis-3 (CMS)",
        (f"Each site fit the same discrete-time hazard model to patient-hours (<i>{esc(model_txt)}</i>). "
         + esc(model_note) + " " + esc(link_txt) + " The site effect is the predicted complementary log-log hourly hazard of vasopressin "
         f"use for the reference patient ({esc(ref_txt)}), averaged over "
         "the site&#8217;s own ICU-type mix, with a delta-method 95% CI. The diamond is the DerSimonian-Laird "
         "random-effects pooled effect; τ² is the between-site variance. Open triangles (where shown) are "
         "the corresponding site effects from a pooled patient-level mixed model with health-system fixed "
         "effects and random intercepts for hospital and ICU unit, fit at sites whose patient data are "
         "available to the coordinating center. " + esc(pool_note)),
        abbrevs=_ABBREVS_VARIATION,
    ))
    parts.append(table_block(
        _site_effects_table(),
        "Site Effects at the Reference Patient and DL Pooled Estimate — Sepsis-3 (CMS)",
        abbrevs=_ABBREVS_VARIATION + [("MHR", "median hazard ratio"), ("ICC", "intraclass correlation")],
        extra_note=("Reference device is invasive mechanical ventilation, the modal device at the initiation "
                    "hour at every site (82-94%), and so is identical across sites; earlier versions of this "
                    "report used room air, which MIMIC does not record, so MIMIC&#8217;s reference patient was on "
                    "nasal cannula."),
    ))

    parts.append('<h3>5B — How much of the variation is at each level?</h3>')
    parts.append(figure_block(
        img_tag(_fig(f"variance_attribution_{COHORT}{SUFFIX}"), "Variance attribution"),
        "Variance in Vasopressin Use Attributed to Patient Factors, Clinical Trajectory, ICU Type, and Site — Sepsis-3 (CMS)",
        ("Share of total latent-scale variance (Nakagawa and Schielzeth). Patient and trajectory components are the "
         "variance of each covariate group&#8217;s linear-predictor contribution within each site&#8217;s model "
         "(ICU type is one of these groups, via its fixed-effect dummies); site is the DL between-site variance; "
         "the residual is the fixed complementary log-log variance π²/6, the variance of the standard Gumbel "
         "latent distribution (a logit model would use π²/3). The bottom bar is the patient-weighted mean across sites."),
        abbrevs=_ABBREVS_VARIATION,
    ))
    parts.append(table_block(_variance_table(), "Variance Attribution by Site (% of Total Latent Variance) — Sepsis-3 (CMS)",
                             abbrevs=_ABBREVS_VARIATION))

    parts.append('<h3>5C — Probability of vasopressin for the reference patient</h3>')
    # Hours since NE start is only a model covariate when 05's INCLUDE_TIME_SPLINE is set;
    # without it there is one panel, no vs-time figure, and one column in the reference table.
    _time_fig = _fig(f"p_vaso_vs_time_{COHORT}{SUFFIX}")
    _has_time = _time_fig.exists()
    parts.append(figure_block(
        img_tag(_fig(f"p_vaso_vs_nee_{COHORT}{SUFFIX}"), "P(vasopressin) vs NEE"),
        "Hourly Probability of Starting Vasopressin vs. NEE of the Previous Hour"
        + (", at 0, 3, 4, 5, 6, and 12 Hours After Norepinephrine Start" if _has_time else "")
        + " — Sepsis-3 (CMS)",
        (f"Predicted probability for the reference patient ({esc(ref_txt_nonee)}) as NEE varies"
         + (", one panel per time since NE start. " if _has_time
            else ". Hours since norepinephrine start is not a covariate of the model, so the curve does not depend on it. ")
         + "One curved line per site, from that site&#8217;s own model and its own NEE spline knots, so the "
         "curves differ in shape and not only by a vertical shift. The DerSimonian-Laird pooled estimate is "
         "reported in the reference-patient table below rather than drawn here, because reading a pooled curve "
         "off differently shaped site curves depends on which NEE it is read at. "
         + esc(ref_basis) + " " + esc(pool_note)),
        abbrevs=_ABBREVS_VARIATION,
    ))
    if _has_time:
        parts.append(figure_block(
            img_tag(_time_fig, "P(vasopressin) vs time"),
            "Hourly Probability of Starting Vasopressin Over Time, at Previous-Hour NEE 0.163 µg/kg/min — Sepsis-3 (CMS)",
            ("Predicted probability for the same reference patient at NEE 0.163 µg/kg/min as time since NE start increases; "
             "faint vertical lines mark 0, 3, 4, 5, 6, and 12 h."),
            abbrevs=_ABBREVS_VARIATION,
        ))
    parts.append(table_block(_p_reference_table(),
                             "Hourly Probability of Starting Vasopressin for the Reference Patient at Previous-Hour NEE 0.163 µg/kg/min, by Site"
                             + (" and Time" if _has_time else "") + " — Sepsis-3 (CMS)",
                             abbrevs=_ABBREVS_VARIATION,
                             extra_note="Site columns show the model estimate with 95% CI; the pooled patient-level mixed model has no CI shown."))
    parts.append(figure_block(
        img_tag(_fig(f"p_vaso_by_icu_{COHORT}{SUFFIX}"), "P(vasopressin) by ICU type"),
        "Hourly Probability of Starting Vasopressin vs. Previous-Hour NEE by ICU Type, at 5 Hours — Sepsis-3 (CMS)",
        ("One panel per site; each line is an ICU type. ICU-type effects are additive on the complementary log-log "
         "scale in the site model, so curves differ by a constant shift there (not on the probability scale)."),
        abbrevs=_ABBREVS_VARIATION,
    ))

    parts.append('<h3>5D — Coefficients across models</h3>')
    parts.append(table_block(
        _coefficient_table(),
        "Hazard Ratios for Vasopressin Use by Covariate: Site-Specific, DL-Pooled, and Pooled Patient-Level Models — Sepsis-3 (CMS)",
        abbrevs=_ABBREVS_VARIATION,
        extra_note=("Hazard ratios (95% CI) in clinical units — exp(&#946;) from the complementary log-log model, i.e. the "
                    "multiplicative change in the hourly hazard of starting vasopressin. Site models standardize covariates with "
                    "their own means and SDs, so coefficients are converted to raw units before pooling; spline terms are "
                    "site-specific and are not pooled. The pooled patient-level mixed model has health-system fixed effects and random intercepts for hospital and ICU unit."),
    ))
    parts.append(figure_block(
        img_tag(_fig(f"coefficients_forest_{COHORT}"), "Coefficient forest"),
        "Hazard Ratios by Model — Sepsis-3 (CMS)",
        "Pooled estimates from the DL meta-analysis of site models and from the pooled patient-level mixed model.",
        abbrevs=_ABBREVS_VARIATION,
    ))
    parts.append(figure_block(
        img_tag(_fig(f"love_plot_{COHORT}"), "Love plot"),
        "Covariate Balance Across Sites With Patient-Level Data — Sepsis-3 (CMS)",
        ("Standardized mean difference of each model covariate for each site relative to the pooled data. "
         "Shaded band = |SMD| ≤ 0.1; dashed lines = ±0.2."),
        abbrevs=_ABBREVS_VARIATION + [("SMD", "standardized mean difference")],
    ))

    parts.append('<h3>5E — Where does the first vasopressin start?</h3>')
    parts.append(figure_block(
        # CLIF-only figure: MIMIC is excluded from this heatmap, so there is no _with_mimic variant
        img_tag(_fig(f"location_profile_heatmap_{COHORT}"), "Location profile heatmap"),
        "Patient Characteristics in the Hour Before Vasopressin Initiation by ICU Type at NE Start — Sepsis-3 (CMS)",
        ("Columns are the ICU types where patients were located when norepinephrine started (ICU types with "
         "fewer than 30 vasopressin initiators are omitted). Rows are MAP, BUN, creatinine, GCS and SOFA in the "
         "hour before vasopressin started, age, heart rate and temperature in that hour, and hours from the time "
         "septic shock criteria were met to NE start and to vasopressin start. Each cell is the pooled mean across contributing "
         "sites; cell colour is the row z-score of that mean across the ICU types shown (blue = lower, "
         "red = higher). Stars mark an ICU type whose value differs from all the other ICU types shown "
         "(Welch z-test on each site&#8217;s aggregate n, mean and SD, inverse-variance combined across sites so "
         "that site mix does not create an ICU-type effect; Benjamini-Hochberg false-discovery-rate correction "
         "over all cells; * q&lt;0.05, ** q&lt;0.01, *** q&lt;0.001). Means are compared, so skewed variables "
         "such as time from shock onset are sensitive to a few long stays. Patients with vasopressin before NE "
         "are excluded. CLIF sites only — MIMIC is not included in this figure."),
        abbrevs=_ABBREVS_VARIATION + [("MAP", "mean arterial pressure"), ("BUN", "blood urea nitrogen"),
                                      ("SOFA", "Sequential Organ Failure Assessment")],
    ))
    # Fig 17: location × hours × NE dose scatter
    loc_hrs = _plot_location_hours_dose_scatter()
    parts.append(
        figure_block(
            img_tag(loc_hrs, "Geometric mean hours vs mean NE dose by ICU/ward type at NE initiation"),
            "Location at NE Start: Time to Vasopressin vs. NE Dose in the Hour Before Initiation, "
            "by ICU/Ward Type — Sepsis-3 (CMS)",
            (
                "Each point represents one ICU/ward type at one contributing site. "
                "The x-axis shows the geometric mean number of hours from NE start to vasopressin "
                "initiation (the back-transformed mean of log(1 + hours)); the y-axis shows the mean "
                "NE dose (μg/kg/min) at the moment of vasopressin initiation. The interval is "
                "strongly right-skewed, and the arithmetic mean and the median each mis-rank the "
                "locations: the arithmetic mean is set by the handful of initiations beyond 24 h, and "
                "how many of those a group can have depends on how long it stays in the risk set "
                "(ED-initiated patients are followed a median 72–91 h against 112–120 h for "
                "ICU-initiated ones), so it ranks locations by their follow-up; the median lands on "
                "integer hours with heavy ties, because half of every location initiates within 2–3 h, "
                "so it barely separates them. The geometric mean weights the central mass of the "
                "distribution, where the difference between locations actually lies. "
                "Color encodes site; shape encodes ICU/ward type; marker size is "
                "proportional to the square root of the number of patients in that group. "
                "Groups that appear in the lower-left received vasopressin earlier and at "
                "lower NE doses, suggesting lower thresholds for vasopressin augmentation."
            ),
            abbrevs=_ABBREVS_VARIATION,
        )
    )

    # Fig 17b: aggregated scatter (not site-specific, one point per ICU type)
    loc_agg = _plot_location_scatter_aggregated()
    parts.append(
        figure_block(
            img_tag(loc_agg, "Geometric mean hours vs mean NE dose by ICU/ward type (aggregated across sites)"),
            "Location at NE Initiation: Timing vs. NE Dose — Aggregated Across Sites",
            (
                "Same axes as the previous figure but aggregated to one point per ICU/ward type "
                "(n-weighted across all contributing sites). The horizontal aggregate is an "
                "n-weighted average of the per-site geometric means rather than a pooled geometric "
                "mean, because the per-site aggregates are what each site shares; pooling properly "
                "would require patient-level values to leave the sites. "
                "Color and shape encode ICU/ward type; marker size is proportional to the "
                "square-root of the total patient count across sites. "
                "This removes site-to-site variation to show the overall ICU-type pattern."
            ),
            abbrevs=_ABBREVS_VARIATION,
        )
    )

    # Fig 17b-unit: one point per individual unit (location_name), coloured by ICU/ward type
    loc_unit = _plot_location_name_scatter()
    parts.append(
        figure_block(
            img_tag(loc_unit, "Timing vs NE dose by individual unit"),
            "Location at NE Initiation: Timing vs. NE Dose at Vasopressin Start, by Individual Unit",
            (
                "Same axes as Fig 17, but each point is one individual unit rather than an "
                "ICU/ward type at one site — two medical ICU pods charted as separate units "
                "appear as two points sharing a colour. Colour encodes the unit's ICU/ward "
                "type, with ED / Emergency in blue, CT ICU in red and every other type in grey; "
                "contributing site is deliberately not encoded, so the spread within a "
                "colour shows unit-to-unit variation in when vasopressin is added. Marker size "
                "is proportional to the square root of the number of initiators in that unit. "
                f"Units with fewer than {MIN_UNIT_N} initiators are omitted and are withheld at "
                "the contributing site rather than shared."
            ),
            abbrevs=_ABBREVS_VARIATION,
        )
    )

    # Tables behind the unit scatter: the marker coordinates, then the ED contrast.
    parts.append(
        table_block(
            build_location_type_contrast_table_html(),
            "Timing and Norepinephrine Dose at Vasopressin Initiation, by ICU/Ward Type",
            abbrevs=_ABBREVS_VARIATION,
            extra_note=(
                "Collapses the preceding figure to ICU/ward type. Averages are weighted by the "
                "number of initiators, so each figure is an average over patients rather than "
                "over units; the ranges are across the units of that type and show how much of "
                "the type-level contrast is a consistent pattern rather than one outlying unit. "
                "The geometric mean is used for hours because the distribution is strongly "
                "right-skewed and its arithmetic mean is pulled by a thin tail of multi-day "
                "intervals; it is computed as expm1(mean(log1p(hours))), so hour-zero "
                "initiations are retained rather than dropped. Patients already receiving "
                "vasopressin when norepinephrine started are counted here at hour zero."
            ),
        )
    )
    parts.append(
        table_block(
            build_location_name_scatter_table_html(),
            "Timing and Norepinephrine Dose at Vasopressin Initiation, by Individual Unit",
            abbrevs=_ABBREVS_VARIATION,
            extra_note=(
                "The values plotted in the preceding figure: the geometric mean hours column is "
                "the x coordinate of each marker and the mean NEE column is its y coordinate. "
                "Median hours with the interquartile range and the share of initiations within "
                "two hours are given alongside, because a geometric mean alone does not show "
                "whether a unit is uniformly prompt or splits into prompt and delayed groups. "
                f"Units with fewer than {MIN_UNIT_N} initiators are withheld at the contributing "
                "site and appear in neither the figure nor this table."
            ),
        )
    )

    # Fig 17c: ED / Emergency and CT ICU highlighted together, one plot
    # The key (shape / colour / size) is written to its own PNG rather than drawn on the
    # plot, so the scatter can be placed at figure width with nothing covering the data.
    loc_hl = _plot_location_scatter_highlight(
        highlight_groups=["ED / Emergency", "CT ICU"],
        out_name="fig_location_hours_dose_scatter_ed_ct_highlight.png",
        highlight_label="ED / Emergency and CT ICU",
        legend_out="fig_location_hours_dose_scatter_ed_ct_highlight_legend.png",
    )
    parts.append(
        figure_block(
            img_tag(loc_hl, "ED/Emergency and CT ICU types highlighted"),
            "Location at NE Initiation: ED / Emergency and CT ICU Highlighted",
            (
                "Same scatter as Fig 17 (one point per site × ICU/ward type), with the two "
                "ICU/ward types at opposite ends of the escalation pattern shown together. "
                "Colour encodes the contributing site and shape encodes the ICU/ward type "
                "(diamonds for ED / Emergency, triangles for CT ICU); all other ICU/ward types "
                "are rendered in light grey. The two sit at opposite corners. ED patients receive "
                "vasopressin at the highest NE doses of any location and the latest after NE start: "
                "on the geometric mean the ED is the slowest or near-slowest group at every site "
                "(UCMC 4.27 h, 7th of 8; NU 3.16 h, 7th of 10; Rush 4.43 h, slowest of 6), and only "
                "39.1%, 46.2% and 35.0% of ED-initiated patients receive vasopressin within 2 h of "
                "NE start — the lowest share at each site. CT ICU patients receive it earliest "
                "(2.81 h at UCMC, 1.71 h at NU) at the lowest NE doses, with 56.3% and 65.6% within "
                "2 h, consistent with post-surgical vasoplegia where vasopressin is a first-line "
                "adjunct rather than an escalation. The comparison rests on counting patients who "
                "start both drugs together as an immediate vasopressin decision, which they are "
                "(median 0.1&#8211;0.3 h apart, 84&#8211;92% within an hour); excluding them removes the "
                "fastest real decisions and does so unevenly, since they are 7% of NE starts in "
                "Rush&#8217;s ED but 47% in NU&#8217;s CT ICU, which reverses the ordering. The key to shape, "
                "colour and marker size is "
                "a separate panel, <code>fig_location_hours_dose_scatter_ed_ct_highlight_legend.png</code>."
            ),
            abbrevs=_ABBREVS_VARIATION,
        )
    )


    parts.append("</div>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# ── Section 6 — secular trend (supplement) ───────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def section6_html() -> str:
    """The all-years secular-trend supplement (figure from 10_supplement_year_trends.py).

    Everything else in this report is restricted to the main-analysis year window; this section
    is the one place the excluded years are shown, so the reader can judge the window rather
    than take it on trust. Returns "" when 10 has not been run.
    """
    fig = _fig(f"supplement_year_trends_{COHORT}{SUFFIX}")
    if not fig.exists():
        print(f"  Section 6: {fig.name} not found - run 10_supplement_year_trends.py; section omitted")
        return ""

    window = _yw.window_label(YEAR_MIN, YEAR_MAX)

    parts = [
        '<div class="section" id="section-6">',
        '<div class="question-box"><h4>Research question</h4>'
        '<p>Does restricting the main analysis to ' + esc(window) + ' change the picture? '
        'Every other figure and table in this report covers those years only; this one covers '
        'every year in the data.</p></div>',
    ]
    parts.append(figure_block(
        img_tag(fig, "Secular trend in vasopressin use, NEE before initiation, and time to initiation"),
        f"Vasopressin Use, Norepinephrine-Equivalent Dose Before Initiation, and Time to Initiation by Year — All Available Years — Sepsis-3 (CMS)",
        ("The three quantities the paper&#8217;s conclusions rest on, by calendar year of norepinephrine "
         f"start, across every year each site contributed. Shaded years and open markers fall outside the "
         f"main-analysis window ({esc(window)}) and are excluded from every other figure and table here; "
         "filled markers are inside it. "
         "<b>Left:</b> the share of norepinephrine-start patients who ever receive vasopressin, with Wilson "
         "95% confidence bounds; the denominator is the cohort after excluding patients already on "
         "vasopressin at norepinephrine start, matching the population the hazard model is fit on. "
         "<b>Centre:</b> norepinephrine-equivalent dose in the hour before vasopressin starts, median with "
         "the interquartile range. <b>Right:</b> hours from norepinephrine start to vasopressin start, "
         "median with the interquartile range; both are among vasopressin initiators and both use the same "
         "hour-before snapshot as Table 3. Years in which fewer than 11 patients contribute a statistic are "
         "suppressed at the contributing site and so are absent rather than plotted. "
         "The extract keeps every year, so the window is applied downstream and can be changed without "
         "re-extracting: these points are computed from the unrestricted data at each site."),
        abbrevs=[("NEE", "norepinephrine-equivalent dose"), ("NE", "norepinephrine"),
                 ("IQR", "interquartile range"), ("CI", "confidence interval")],
    ))
    parts.append("</div>")
    return "\n".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# ── Assemble HTML ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
print("Building Section 1: Cohort Assembly...")
s1 = section1_html()
print("Building Section 2: Baseline Characteristics...")
s2 = section2_html()
print("Building Section 3: Who Gets Vasopressin...")
s3 = section3_html()
print("Building Section 4: Pressor Strategy (generating new figures)...")
s4 = section4_html()
print("Building Section 5: Sources of Variation...")
s5 = section5_html()
print("Building Section 6: Secular trend (supplement)...")
s6 = section6_html()

nav = f"""
<nav class="toc">
  <a href="#section-1">1. Cohort Assembly</a>
  <a href="#section-2">2. Baseline Characteristics</a>
  <a href="#section-3">3. Who Gets Vasopressin?</a>
  <a href="#section-4">4. Who Gets Another Pressor Before Vaso?</a>
  <a href="#section-5">5. Sources of Variation</a>
  {'<a href="#section-6">6. Secular Trend (supplement)</a>' if s6 else ''}
</nav>
"""

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
site_list = ", ".join(SITES)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paper Figure Candidates — Vasopressin Epidemiology (Sepsis-3){' — with MIMIC' if VERSION != 'clif' else ''}</title>
<style>{CSS}</style>
</head>
<body>

<h1>Paper Figure Candidates — Vasopressor Epidemiology in Septic Shock</h1>
<p class="subtitle">
  Sepsis-3 (CMS) cohort only &nbsp;·&nbsp;
  {'CLIF sites only' if VERSION == 'clif' else 'CLIF sites + MIMIC-all and MIMIC-anchoryears (supplement; MIMIC-all shown, not pooled)'} &nbsp;·&nbsp;
  Sites: {esc(site_list)} &nbsp;·&nbsp;
  Generated: {esc(timestamp)}
</p>
<p class="note" style="margin-bottom:16px;">
  This report compiles candidate figures and tables for manuscript preparation.
  Pressor-strategy and location figures are generated here; all others are embedded from
  the outputs of 07, 08 and 09 (run those first).
</p>

{nav}

<h2 id="section-1-hdr">Section 1 — How Is the Cohort Selected?</h2>
{s1}

<h2 id="section-2-hdr">Section 2 — Who Is in the Cohort?</h2>
{s2}

<h2 id="section-3-hdr">Section 3 — Who Gets Vasopressin?</h2>
{s3}

<h2 id="section-4-hdr">Section 4 — Who Gets Another Pressor Before Vasopressin?</h2>
{s4}

<h2 id="section-5-hdr">Section 5 — What Is the Source of Variation?</h2>
{s5}

{f'<h2 id="section-6-hdr">Section 6 — Secular Trend Across All Years (Supplement)</h2>' if s6 else ''}
{s6}

<hr style="margin-top:3em;">
<p class="note">
  Generated by <code>code/12_paper_figures_report.py</code> &nbsp;·&nbsp;
  {'Fully self-contained (images embedded as base64).' if args.embed else 'Images referenced by relative path from output/.'}
</p>

</body>
</html>"""

OUT_FILE.write_text(html, encoding="utf-8")
print(f"\n✓ Wrote {OUT_FILE}")
print(f"  {_fig_n[0]} figures, {_tbl_n[0]} tables")
