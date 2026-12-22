#!/usr/bin/env python3
"""
run_coordinating_pipeline.py

Runs the coordinating-site scripts (07, 08, 14, 09, 10, 12, 11, tables) in series to
generate the multisite/cross-site analyses and the paper HTML, after all sites'
per-site pipelines (see run_pipeline.py: 01 -> 02 -> 04 -> 05) have written
their output/upload_to_box_<SITE>/ folders.

None of these scripts need config/config.py's SITE_NAME or CLIF_DIR to be
any particular site's value (OUTPUT_ROOT is site-independent), so unlike
run_pipeline.py this script does not edit config.py at all.

Steps:
  07  multisite_epi_plots.py             multi-site epi figures, CLIF and with-MIMIC versions (--cohort)
  08  cross_site_variation_analysis.py   federated GLM + DL site effects, pooled GLM, Love plot,
                                         variance attribution, P(vaso) plots, coefficient table (--cohort)
  14  caterpillar_variation.py           Seymour-style caterpillar plots of risk-adjusted initiation at three
                                         nesting levels (ICU unit / hospital / health system). Reads the same
                                         per-site packets as 08 and refits nothing, so it needs no site output
                                         that 08 does not already need                                (--cohort)
  09  cohort_descriptives.py             patient flow diagram, vasopressor combination / timing tables, location profile heatmap (--cohort)
  10  supplement_year_trends.py          SUPPLEMENT: vasopressin use, NEE before initiation and time to
                                         initiation by year, over ALL years — including the years the main
                                         analysis excludes (config ANALYSIS_YEAR_MIN/MAX)        (--cohort)
  12  paper_figures_report.py            paper_figures_report.html                          (--embed)
  11  manuscript_plots.py                500-DPI transparent export of the paper's figures; re-runs the plotting of
                                         07/08/09/12/13 (Sepsis-3 by default, one cohort at a time)  (--cohort)
  13  table2_visualization.py            Table 2 as figures. Optional step: needs patient-level data (UCMC / NU /
                                         RUSH) and 11 already runs it, so it is not in the default steps
  tbl export_tables_as_png.py            PNGs of the report's tables, both versions (Chrome/Edge headless)

Usage:
    uv run python code/run_coordinating_pipeline.py
    uv run python code/run_coordinating_pipeline.py --cohort sepsis3
    uv run python code/run_coordinating_pipeline.py --steps 07 08 09
    uv run python code/run_coordinating_pipeline.py --keep-going       # run every step even if one fails
    uv run python code/run_coordinating_pipeline.py --embed
    uv run python code/run_coordinating_pipeline.py --dry-run
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
CODE_DIR = ROOT / "code"

# step -> (script, uses_cohort, uses_embed, uses_window, uses_model)
#
# uses_window  the step reads or writes a cohort tree, so it needs to know which one.
#              10 is the exception: it plots EVERY year by design (that is the whole point
#              of the supplement) and draws the main window as boundary lines, so it is the
#              same figure under either window and takes no --window.
# uses_model   the step touches the hazard models. Only 08 builds them and only 12 reports
#              them; 11 re-runs both, so it needs the arm as well. 14 re-reads the same
#              per-site packets 08 does (it imports 08 for the loader, the reference patient
#              and the DL pooling), so it is per-arm too.
STEPS = {
    "07": ("07_multisite_epi_plots.py", True, False, True, False),
    "08": ("08_cross_site_variation_analysis.py", True, False, True, True),
    "14": ("14_caterpillar_variation.py", True, False, True, True),
    "09": ("09_cohort_descriptives.py", True, False, True, False),
    "10": ("10_supplement_year_trends.py", True, False, False, False),
    "12": ("12_paper_figures_report.py", False, True, True, True),
    "13": ("13_table2_visualization.py", False, False, True, False),  # optional: Table 2 figures; needs patient-level data (UCMC/NU/RUSH)
    "11": ("11_manuscript_plots.py", True, False, True, True),        # re-runs 07/08/09/12/13 plotting under an export hook
    "tbl": ("export_tables_as_png.py", False, False, True, True),     # PNGs of 12's tables (needs Chrome/Edge); run for both versions
}
DEFAULT_STEPS = ["07", "08", "14", "09", "10", "12", "11", "tbl"]


def log(msg: str) -> None:
    print(f"[run_coordinating_pipeline] {msg}", flush=True)


FAILED: list[str] = []


def run(cmd: list[str], dry_run: bool, keep_going: bool = False) -> None:
    log("$ " + " ".join(cmd))
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        msg = f"Command failed (exit {result.returncode}): {' '.join(cmd)}"
        if not keep_going:
            raise SystemExit(f"[run_coordinating_pipeline] {msg}")
        FAILED.append(msg)
        log("!! " + msg + "  (continuing: --keep-going)")


def preflight(windows: list, models: list) -> None:
    """Show which sites have usable per-site outputs, so a missing site is visible before anything runs."""
    out = ROOT / "output"
    rows = []
    for window in windows:
        cdir = "sepsis3" if window == "main" else "sepsis3_allyears"
        log(f"Preflight - sites under output/ (Sepsis-3, window={window}, dir={cdir}/):")
        found_any = False
        for d in sorted(out.glob("upload_to_box_*")):
            site = d.name[len("upload_to_box_"):]
            coh = d / cdir
            if not coh.is_dir():
                continue
            found_any = True
            tables = (coh / "cohort_tables.json").exists()
            # The packet now lives per model arm, so report each arm separately: a run that
            # has only one of them must be visible before 08 pools a single-arm site set.
            arm_state = {}
            for arm in models:
                pkt = coh / "models" / arm / f"site_variation_packet_sepsis3_{site}.json"
                ok = False
                if pkt.exists():
                    try:
                        ok = "cov" in (json.loads(pkt.read_text(encoding="utf-8")).get("per_site_model") or {})
                    except Exception:
                        pass
                arm_state[arm] = ok
            prof = (coh / "initiation_profile_by_icu.csv").exists()
            pl = (out / f"patient_level_data_{site}" / "cohort_sepsis3.parquet").exists()
            complete = tables and prof and all(arm_state.values())
            rows.append((window, site, complete))
            pkt_txt = " ".join(f"{a}={'Y' if v else '-'}" for a, v in arm_state.items())
            flag = "" if complete else "   <-- incomplete: re-run run_pipeline.py for this site/window"
            log(f"  {site:<20} tables={'Y' if tables else '-'}  packet[{pkt_txt}]  "
                f"location_profile={'Y' if prof else '-'}  patient_level={'Y' if pl else '-'}{flag}")
        if not found_any:
            log(f"  no {cdir}/ folders found - run run_pipeline.py --windows {window} first")
    if not rows:
        log("  no usable upload_to_box_* folders found - run run_pipeline.py first")
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=DEFAULT_STEPS, choices=list(STEPS),
                     help="Which steps to run (default: 07 08 14 09 10 12 11 tbl; 13 is optional)")
    ap.add_argument("--cohort", default="both",
                     choices=["sepsis3", "rhee", "rhee_clifpy", "both"],
                     help="Cohort passed to steps 07/08/14/09/10/11")
    ap.add_argument("--keep-going", action="store_true",
                     help="Continue with the remaining steps if one fails (a summary is printed at the end)")
    ap.add_argument("--windows", nargs="+", default=["main"], choices=["main", "all"],
                     help="Year windows to build. main = the config window (2019-2025); "
                          "all = the parallel <cohort>_allyears tree. Pass both for the "
                          "windowed-vs-all-years comparison (each step runs once per window).")
    ap.add_argument("--models", nargs="+", default=["base", "lactate"],
                     choices=["base", "lactate"],
                     help="Hazard-model arms to build (steps 08/14/12/11/tbl only): base = no "
                          "lactate covariate, lactate = with serum lactate (default: both)")
    ap.add_argument("--embed", action="store_true", help="Embed images as base64 in the HTML report (12)")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = ap.parse_args()

    if not args.dry_run:
        preflight(args.windows, args.models)
    # 11 follows the figure scripts (07, 08, 09, 12, 13), whose plotting it re-runs.
    # 10 must be in this list even though nothing depends on its position: it is in
    # DEFAULT_STEPS, and a step missing here makes order.index raise on a default run.
    # 14 sits straight after 08: it reads the same packets and nothing downstream reads
    # its output yet, so the position only groups the two packet-based variation analyses
    # together and leaves room for 12 to pick up the caterpillar figures later.
    order = ["07", "08", "14", "09", "10", "12", "13", "11", "tbl"]
    missing = [s for s in args.steps if s not in order]
    if missing:
        raise SystemExit(f"[run_coordinating_pipeline] steps missing from the run order: {missing}")
    ordered_steps = sorted(args.steps, key=order.index)

    # Window is the OUTER loop so each window's tree is finished before the next begins:
    # 12 reads what 07/08/09 wrote for the SAME window, and interleaving would let it read
    # a half-built tree. Within a window, arm-independent steps run once and arm-dependent
    # ones run once per arm.
    for wi, window in enumerate(args.windows):
        if len(args.windows) > 1:
            log(f"========== WINDOW: {window} ==========")
        for step in ordered_steps:
            script, uses_cohort, uses_embed, uses_window, uses_model = STEPS[step]
            # A window-independent step (10) produces the same output whichever window is
            # being built, so run it once rather than once per window.
            if not uses_window and wi > 0:
                log(f"skipping {step}: window-independent, already run")
                continue
            base = ["uv", "run", "python", str(CODE_DIR / script)]
            if uses_window:
                base += ["--window", window]
            if uses_cohort:
                cohort = "sepsis3" if (step == "11" and args.cohort == "both") else args.cohort
                base += ["--cohort", cohort]
            if uses_embed and args.embed:
                base += ["--embed"]

            arms = args.models if uses_model else [None]
            for model in arms:
                cmd = list(base) + (["--model", model] if model else [])
                if step == "tbl":
                    for version in ("clif", "with_mimic"):
                        run(cmd + ["--version", version], args.dry_run, args.keep_going)
                else:
                    run(cmd, args.dry_run, args.keep_going)

    if FAILED:
        log(f"Finished with {len(FAILED)} failed step(s):")
        for m in FAILED:
            log("  - " + m)
        raise SystemExit(1)
    log("Coordinating-site pipeline complete.")


if __name__ == "__main__":
    main()
