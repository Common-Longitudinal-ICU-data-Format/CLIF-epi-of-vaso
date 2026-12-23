#!/usr/bin/env python3
"""
run_pipeline.py

Runs the per-site pipeline (01 extract -> 02 -> 04 -> 05) in
series for one or more sites, using config/config.py for site paths.

Because 01_clif_extract.py has no CLI override for SITE_NAME / CLIF_DIR,
this script rewrites config/config.py in place for each site immediately
before running it, then restores the file's original contents when the whole
run finishes (config/config.py is gitignored, so this is a local-only,
reversible edit).

Steps 02-05 accept --site on the command line and don't need
CLIF_DIR at all, so they're just invoked directly per site/(cohort).

Year window: 01 extracts EVERY year; 02/04/05 restrict the main analysis to
config.py's ANALYSIS_YEAR_MIN..ANALYSIS_YEAR_MAX (see code/year_window.py). So changing
the window only needs `--steps 02 04 05`, never a re-extract. 02 also writes
secular_trend_by_year.csv from the unwindowed data, which step 10 of the coordinating
pipeline plots as the all-years supplement.

New sites: the default is the SITE_NAME already in config/config.py, so
`uv run python code/run_pipeline.py` runs the whole per-site pipeline for your site with no
edits to this file. CLIF_SITE_PATHS below is only a convenience for the multi-site machines
that hold several sites' data at once; a site not listed there simply uses the CLIF_DIR in
config/config.py, which is never rewritten.

Usage:
    uv run python code/run_pipeline.py                      # the site in config/config.py
    uv run python code/run_pipeline.py --sites UCMC NU      # several sites on one machine
    uv run python code/run_pipeline.py --sites UCMC --cohorts sepsis3
    uv run python code/run_pipeline.py --skip-extract           # 02-05 only
    uv run python code/run_pipeline.py --steps 02 04 05          # only these steps
    uv run python code/run_pipeline.py --dry-run
"""

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
CODE_DIR = ROOT / "code"
CONFIG_PATH = ROOT / "config" / "config.py"


def config_site_name() -> str | None:
    """SITE_NAME as config/config.py has it, read textually (no import, no clifpy)."""
    if not CONFIG_PATH.exists():
        return None
    m = re.search(r'^SITE_NAME\s*=\s*["\']([^"\']+)["\']',
                  CONFIG_PATH.read_text(encoding="utf-8"), flags=re.M)
    return m.group(1) if m else None

# Known CLIF_DIR paths per site.
CLIF_SITE_PATHS = {
    "UCMC": r"C:\Users\hhieromnimon\Box\03-CLIF-2.1\2.1.0",
    # Box\NU_CLIF_2_1 no longer exists; NU's data was reorganised under Box\CLIF-NU with one
    # folder per CLIF version. CLIF_3_0 is also present but is a different schema generation,
    # so this pipeline stays on the 2.1 line.
    "NU":   r"C:\Users\hhieromnimon\Box\CLIF-NU\CLIF_2_1_1",
    "RUSH": r"C:\Users\hhieromnimon\Box\CLIF-RUSH\2.1_clif_rush_deid",
}

SITE_EXTRACT_SCRIPT = {
    "UCMC":  "01_clif_extract.py",
    "NU":    "01_clif_extract.py",
    "RUSH":  "01_clif_extract.py",
    # 01b extracts all MIMIC years once and writes BOTH sites; hardcoded paths, no config.py rewrite
    "MIMIC-all":         "01b_mimic_extract.py",
    "MIMIC-anchoryears": "01b_mimic_extract.py",
}

# Cohorts supported per site (MIMIC extract produces only sepsis3 + rhee, not rhee_clifpy)
SITE_COHORTS: dict[str, list[str]] = {
    "MIMIC-all":         ["sepsis3", "rhee"],
    "MIMIC-anchoryears": ["sepsis3", "rhee"],
}

# scripts run once per cohort (accept --site / --cohort CLI args)
PER_COHORT_SCRIPTS = [
    "02_site_summary.py",
    "04_epi_analysis.py",
]
# script run once per site with --cohort both
VARIATION_SCRIPT = "05_site_variation_analysis.py"
ALL_STEPS = ["01", "02", "04", "05"]


def log(msg: str) -> None:
    print(f"[run_pipeline] {msg}", flush=True)


def set_config_site(site: str, dry_run: bool) -> None:
    """Rewrite config/config.py's SITE_NAME (and CLIF_DIR) in place."""
    text = CONFIG_PATH.read_text(encoding="utf-8")
    text = re.sub(r'^SITE_NAME\s*=.*$', f'SITE_NAME = "{site}"', text, count=1, flags=re.M)

    if site in CLIF_SITE_PATHS:
        block_lines = []
        for s, path in CLIF_SITE_PATHS.items():
            prefix = "" if s == site else "#"
            block_lines.append(f'{prefix}CLIF_DIR = Path(r"{path}") #{s}')
        block = "\n".join(block_lines)
        new_text, n = re.subn(
            r'(?:^#?[ \t]*CLIF_DIR[ \t]*=[ \t]*Path\(.*\).*$\n?)+',
            lambda _m: block + "\n", text, count=1, flags=re.M,
        )
        if n == 0:
            raise RuntimeError("Could not find a CLIF_DIR line in config/config.py to update.")
        text = new_text

    log(f"config/config.py -> SITE_NAME={site}" +
        (f", CLIF_DIR={CLIF_SITE_PATHS[site]}" if site in CLIF_SITE_PATHS else ""))
    if dry_run:
        return
    CONFIG_PATH.write_text(text, encoding="utf-8")


def run(cmd: list[str], dry_run: bool, failures: list[str] | None = None) -> None:
    """Run one step. With `failures`, a failed step is recorded there and the run goes on."""
    log("$ " + " ".join(cmd))
    if dry_run:
        return
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        msg = f"Command failed (exit {result.returncode}): {' '.join(cmd)}"
        if failures is None:
            raise SystemExit(f"[run_pipeline] {msg}")
        log(msg)
        failures.append(" ".join([Path(cmd[3]).name] + cmd[4:]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # No `choices=`: a new site's name is not in this file, and rejecting it would make the
    # orchestrator unusable anywhere but the machine it was written on.
    _default_site = config_site_name()
    ap.add_argument("--sites", nargs="+", default=[_default_site] if _default_site else None,
                     help="Sites to run, in order (default: SITE_NAME from config/config.py). "
                          "A site with no entry in CLIF_SITE_PATHS uses config.py's CLIF_DIR "
                          "as-is and is extracted with 01_clif_extract.py.")
    ap.add_argument("--cohorts", nargs="+", default=["sepsis3", "rhee", "rhee_clifpy"],
                     choices=["sepsis3", "rhee", "rhee_clifpy"],
                     help="Cohorts to run through 02/04")
    ap.add_argument("--steps", nargs="+", default=ALL_STEPS, choices=ALL_STEPS,
                     help="Which numbered steps to run (default: all)")
    ap.add_argument("--windows", nargs="+", default=["main"], choices=["main", "all"],
                     help="Year windows to produce. main = the config window (2019-2025); "
                          "all = every year in the extract, into a parallel <cohort>_allyears "
                          "tree. Pass both to build the comparison (02/04/05 run twice).")
    ap.add_argument("--models", nargs="+", default=["base", "lactate"],
                     choices=["base", "lactate"],
                     help="Hazard-model arms for step 05: base = no lactate covariate, "
                          "lactate = with serum lactate (default: both, into models/<arm>/)")
    ap.add_argument("--skip-extract", action="store_true", help="Shorthand for --steps 02 04 05")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without running them")
    args = ap.parse_args()

    steps = set(args.steps)
    if args.skip_extract:
        steps.discard("01")

    if not args.sites:
        raise SystemExit(
            "ERROR: no sites to run. Set SITE_NAME in config/config.py (copy "
            "config/config.example.py first), or pass --sites explicitly."
        )
    # A site that is neither the configured one nor in CLIF_SITE_PATHS would read whatever
    # CLIF_DIR config.py happens to hold -- i.e. extract another site's data under this
    # site's name. Refuse rather than produce a mislabelled extract.
    _cfg_site = config_site_name()
    _unknown = [s for s in args.sites if s != _cfg_site and s not in SITE_EXTRACT_SCRIPT]
    if _unknown and "01" in steps:
        raise SystemExit(
            f"ERROR: no CLIF_DIR is known for {', '.join(_unknown)}, and config/config.py is "
            f"set to SITE_NAME={_cfg_site!r}. Either run just that site, or add an entry to "
            f"CLIF_SITE_PATHS in this file, or pass --skip-extract to run 02-05 only."
        )

    original_config_text = CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else None
    if original_config_text is None:
        raise SystemExit("ERROR: config/config.py not found. Copy config/config.example.py first.")

    extracted: set[str] = set()
    # 02/04/05 for one cohort/arm do not depend on each other, so one failing must not stop the
    # rest; 01 still stops the run, since everything after it reads its output.
    failures: list[str] = []
    try:
        for site in args.sites:
            log(f"===== SITE: {site} =====")

            # CLIF sites (UCMC/NU) need config.py rewritten; MIMIC has hardcoded paths.
            needs_config = site in CLIF_SITE_PATHS
            if needs_config and "01" in steps:
                set_config_site(site, args.dry_run)
            if "01" in steps:
                # Any site not named here is a plain CLIF site using 01.
                script = SITE_EXTRACT_SCRIPT.get(site, "01_clif_extract.py")
                # CLIF sites each need their own run; 01b writes BOTH MIMIC sites in one run
                key = site if site in CLIF_SITE_PATHS else script
                if key not in extracted:
                    run(["uv", "run", "python", str(CODE_DIR / script)], args.dry_run)
                    extracted.add(key)

            site_cohorts = SITE_COHORTS.get(site, args.cohorts)
            cohorts_to_run = [c for c in args.cohorts if c in site_cohorts]

            # 01 is window- and arm-independent: the extract deliberately keeps every year
            # and knows nothing about the model, so it runs once above and both windows read
            # the same parquet files. Only 02/04/05 repeat per window.
            for window in args.windows:
                if len(args.windows) > 1:
                    log(f"----- window: {window} -----")
                for script in PER_COHORT_SCRIPTS:
                    step_num = script[:2]
                    if step_num not in steps:
                        continue
                    for cohort in cohorts_to_run:
                        run(["uv", "run", "python", str(CODE_DIR / script),
                             "--site", site, "--cohort", cohort,
                             "--window", window], args.dry_run, failures)

                if "05" in steps:
                    # One call per arm. 05 can loop the arms itself (--model both), but each
                    # (arm, cohort) re-reads the parquet either way, so running them as
                    # separate processes costs nothing and keeps one arm's failure contained.
                    for model in args.models:
                        run(["uv", "run", "python", str(CODE_DIR / VARIATION_SCRIPT),
                             "--site", site, "--cohort", "both",
                             "--window", window, "--model", model], args.dry_run, failures)

        if failures:
            log(f"{len(failures)} step(s) FAILED:\n  " + "\n  ".join(failures))
            raise SystemExit(1)
        log("All sites complete.")
    finally:
        clif_sites_ran = any(s in CLIF_SITE_PATHS for s in args.sites)
        if not args.dry_run and clif_sites_ran:
            CONFIG_PATH.write_text(original_config_text, encoding="utf-8")
            log("config/config.py restored to its original contents.")


if __name__ == "__main__":
    main()
