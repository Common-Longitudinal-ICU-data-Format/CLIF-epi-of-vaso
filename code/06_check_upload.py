#!/usr/bin/env python3
"""
06_check_upload.py  [PER-SITE — run last, before uploading output/upload_to_box_<SITE>/]

Checks each cohort folder of the upload and fails (exit 1), naming the reason, on:
  missing_files  a file the coordinating scripts 07-14 read (EXPECTED below; issue #23)
  model_packet   05's site_variation_packet missing, or without a fitted model, for a model arm
  year_window    no year window in 05's packets, or the packets disagree on it
  zero_feature   a feature that is all zero or all blank (see zero_features())
  small_cells    a count cell from 1 to 10 in an uploaded CSV / JSON (see COUNT_COL)
and prints cohort N (flow table, split_counts) next to model N (05's packet, per arm).

Writes upload_check.log (this console output) and upload_manifest.json (site, git commit,
run date, year window, failed checks) into the upload folder.

Usage:
    uv run python code/06_check_upload.py                           # SITE_NAME from config/config.py
    uv run python code/06_check_upload.py --site UCMC --cohort sepsis3
    uv run python code/06_check_upload.py --upload-dir output/upload_to_box_UCMC   # received files
"""

import argparse
import datetime
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analysis_variants as _av                # noqa: E402  (model-arm layout, packet names)
import year_window as _yw                      # noqa: E402

ROOT = Path(__file__).parent.parent
K = 11  # small-cell floor, the SUPPRESS_K of 02/04/05

# Every file 07-14 read from a cohort folder (grep of their load() / _read_*() calls; issue #23),
# relative to upload_to_box_<SITE>/<cohort>/. With one packet per model arm (checked in
# check_cohort) that is 44 files. PNGs are not read by 07-14 and are not required.
# Not required yet: models/<arm>/missingness_before_drop_<cohort>_<SITE>.csv (05, issue #18).
EXPECTED = [
    "definitions.json",                                                          # 07
    "cohort_filter_counts_{cohort}.csv", "initiation_profile_by_icu.csv",       # 09
    "secular_trend_by_year.csv",                                                 # 10
    "cohort_tables.json", "baseline_table1.csv", "split_counts.csv",             # 12
    "feature_at_initiation_by_icu.csv", "feature_at_initiation_by_location_name.csv",
] + [f"epi_analysis/{f}.csv" for f in (
    # 07
    "km_cif_by_nee_bin", "km_survival_by_nee_bin", "km_survival_ever_never_vaso",
    "nee_proportion_on_vaso", "nee_vaso_state_hours", "feature_dist_nee_vaso",
    "time_to_vaso_hist", "timing_infection_hist", "wait_time_histograms",
    "tod_init_features_binned", "tod_init_features_lowess", "init_features_by_quartile",
    "init_features_by_nee_bin", "log_nee_at_init_lm", "log_nee_at_init_lm_std",
    "dose_contribution_by_hour", "dose_contribution_by_nee_bin", "pressor_counts_full_traj",
    # 09
    "vaso_timing_summary", "vasopressor_combinations",
    # 12
    "never_vaso_mortality", "pressor_combo_breakdown", "pressor_count_distribution",
    "pressor_count_summary", "pressor_dose_distribution", "pressor_enrichment_by_hospital_type",
    "pressor_enrichment_by_icu_type", "pressor_mortality_comparison",
    "pressor_strategy_mortality_logreg", "pressor_strategy_outcome_crosstab",
    "pressor_strategy_outcome_crosstab_nee015", "pressor_strategy_psm_outcomes",
    "pressor_strategy_survival",
)]
assert len(EXPECTED) + len(_av.MODEL_ARMS) == 44

# Count cells are CSV columns / JSON keys named n, count, pos (02's binary positives), n1 / n2
# (02's Mann-Whitney group sizes), n_*, *_n or *_n_missing, plus "(n=5)" inside a CSV header.
# Patient-hour counts are included: a few hours can be one patient. Not counts: percentages,
# n_pressors (a number of drugs, the row label), n_levels* / n_clusters (ICU units), n_iter,
# n_suppressed (a 0/1 flag), and every other column (means, coefficients, years, hours).
# A "<11" string is already suppressed and passes.
COUNT_COL = re.compile(r"^(n|count|pos|n\d)$|^n_|_n$|_n_missing$")
NOT_COUNT = re.compile(r"pct|^n_pressors$|^n_levels|^n_clusters$|^n_iter$|^n_suppressed$")
HEADER_N = re.compile(r"\(n=(\d+)\)")

LOG: list[str] = []
FAILS: list[tuple[str, str]] = []


def say(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


def fail(check: str, msg: str) -> None:
    FAILS.append((check, msg))
    say(f"  FAIL [{check}] {msg}")


def is_count(name) -> bool:
    return bool(COUNT_COL.search(str(name))) and not NOT_COUNT.search(str(name))


def fmt_n(n) -> str:
    """An N for the log, which is uploaded too: 1-10 shown as <11, "<11" kept as is."""
    v = pd.to_numeric(n, errors="coerce")
    return "-" if n is None else str(n) if pd.isna(v) else f"<{K}" if 1 <= v < K else str(int(v))


def json_small(o):
    """Yield the key of every count value from 1 to 10 anywhere in a JSON tree."""
    items = o.items() if isinstance(o, dict) else enumerate(o) if isinstance(o, list) else ()
    for k, v in items:
        if isinstance(v, (dict, list)):
            yield from json_small(v)
        elif is_count(k) and isinstance(v, (int, float)) and not isinstance(v, bool) and 1 <= v < K:
            yield k


def small_cells(cdir: Path, up: Path) -> list[str]:
    out = []
    for p in sorted(cdir.rglob("*")):
        if p.suffix == ".json":
            hits = Counter(json_small(json.loads(p.read_text(encoding="utf-8"))))
        elif p.suffix == ".csv":
            try:
                df = pd.read_csv(p, dtype=str)
            except pd.errors.EmptyDataError:
                continue
            v = {c: pd.to_numeric(df[c], errors="coerce") for c in df.columns if is_count(c)}
            hits = Counter({c: int(((x >= 1) & (x < K)).sum()) for c, x in v.items()})
            hits["(n=...) header"] = sum(1 <= int(m) < K for c in df.columns for m in HEADER_N.findall(c))
        else:
            continue
        hits = +hits                               # drop zero counts
        if hits:
            out.append(f"{p.relative_to(up)}: {sum(hits.values())} cell(s) in {', '.join(sorted(hits))}")
    return out


def zero_features(cdir: Path) -> list[str]:
    """Features that are all zero or all blank, defined narrowly so a plausible result passes.

    Only 02's at-initiation summary (feature_at_initiation.csv: the features 05 and 12 use,
    fluids and norepinephrine / NEE among them) and baseline Table 1 (cohort_tables.json).
    All zero: >= 11 observed values and max (or, for a 0/1 feature, pos) is 0; fewer is
    suppressed anyway and could be chance. All blank: n_missing equals the number of initiators,
    i.e. no initiator has a value. Per-drug, per-ICU or per-year rows are left alone: a drug a
    site never uses, or one small ICU, can be truly zero.
    """
    bad = []
    p = cdir / "feature_at_initiation.csv"
    if p.exists():
        fa = pd.read_csv(p, dtype=str)
        n, miss, mx = (pd.to_numeric(fa[c], errors="coerce") for c in ("n", "n_missing", "max"))
        total = (n + miss).max()                   # initiators, from any unsuppressed row
        bad += [f"{f} all zero at initiation" for f in fa["feature"][(n >= K) & (mx == 0)]]
        bad += [f"{f} all blank at initiation" for f in fa["feature"][(miss == total) & (total >= K)]]
    p = cdir / "cohort_tables.json"
    if p.exists():
        t1 = json.loads(p.read_text(encoding="utf-8")).get("table1") or {}
        bad += [f"{v} all zero at baseline (Table 1)" for v, s in t1.items()
                if isinstance(s, dict) and pd.to_numeric(s.get("n"), errors="coerce") >= K
                and s.get("max", s.get("pos")) == 0]
    return bad


def check_cohort(cohort: str, up: Path, site: str, windows: set) -> None:
    cdir = up / cohort
    say(f"\n== {cohort}")
    if not cdir.is_dir():
        fail("missing_files", f"{cohort}/ folder is missing")
        return
    for f in (f.format(cohort=cohort) for f in EXPECTED):
        if not (cdir / f).exists():
            fail("missing_files", f"missing {cohort}/{f}")

    model_n = {}
    for arm in _av.MODEL_ARMS:
        p = _av.model_dir(cdir, arm) / _av.packet_name(cohort, site)
        pkt = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        m = pkt.get("per_site_model") or {}
        if "cov" not in m:                         # same test as run_coordinating_pipeline's preflight
            fail("model_packet", f"{'no fitted model in' if pkt else 'missing'} {p.relative_to(up)}")
        if pkt:
            windows.add((pkt.get("year_min"), pkt.get("year_max")))
        model_n[arm] = m.get("n_patients")

    for msg in zero_features(cdir):
        fail("zero_feature", f"{cohort}: {msg}")
    for msg in small_cells(cdir, up):
        fail("small_cells", msg)

    fc, sc = (cdir / f"cohort_filter_counts_{cohort}.csv", cdir / "split_counts.csv")
    flow = pd.read_csv(fc, dtype=str)["n_hospitalizations"].iloc[-1] if fc.exists() else None
    sc = pd.read_csv(sc, dtype=str).set_index(["split", "outcome_group"]) if sc.exists() else None
    split = sc["n_patients"].get(("all", "total")) if sc is not None else None
    say(f"  cohort N {fmt_n(flow)} (flow table final row), {fmt_n(split)} (split_counts all)  |  model N "
        + ", ".join(f"{a} {fmt_n(n)}" for a, n in model_n.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default=None, help="Override SITE_NAME from config")
    ap.add_argument("--cohort", default="both", choices=["sepsis3", "rhee", "rhee_clifpy", "both"],
                    help="Cohort folder to check; 'both' (default) checks sepsis3, rhee, and rhee_clifpy")
    ap.add_argument("--upload-dir", default=None,
                    help="Check this folder instead (e.g. files received from a site). Writes nothing, "
                         "so the site's own manifest and log are kept.")
    args = ap.parse_args()

    if args.upload_dir:
        up = Path(args.upload_dir).resolve()
        site = args.site or up.name.removeprefix("upload_to_box_")
    else:
        cfg_path = ROOT / "config" / "config.py"
        if not cfg_path.exists():
            raise SystemExit("ERROR: config/config.py not found. Copy config/config.example.py first.")
        spec = importlib.util.spec_from_file_location("clif_site_config", cfg_path)
        cfg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cfg)
        site = args.site or cfg.SITE_NAME
        up = Path(getattr(cfg, "OUTPUT_ROOT", ROOT)) / "output" / f"upload_to_box_{site}"
    if not up.is_dir():
        raise SystemExit(f"ERROR: {up} not found. Run 02-05 first.")
    cohorts = ["sepsis3", "rhee", "rhee_clifpy"] if args.cohort == "both" else [args.cohort]

    say(f"06_check_upload.py - {site} - {up.name}/ - cohorts {', '.join(cohorts)}")
    windows: set = set()
    for cohort in cohorts:
        check_cohort(cohort, up, site, windows)

    say("")
    if len(windows) > 1:
        fail("year_window", f"model packets disagree on the year window: {sorted(map(str, windows))}")
    elif not windows or windows == {(None, None)}:
        fail("year_window", "no year window recorded in 05's model packets "
                            "(set ANALYSIS_YEAR_MIN / MAX in config/config.py, re-run 02-05)")
    ymin, ymax = next(iter(windows)) if len(windows) == 1 else (None, None)
    label = _yw.window_label(ymin, ymax) if len(windows) == 1 else "inconsistent" if windows else "not recorded"
    say(f"Year window: {label}")
    failed = sorted({c for c, _ in FAILS})
    say(f"RESULT: {'FAIL - ' + ', '.join(failed) if failed else 'PASS'}  ({len(FAILS)} problem(s))")

    if not args.upload_dir:
        try:
            commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                                    capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = None
        manifest = {
            "site": site, "cohorts": cohorts, "git_commit": commit,
            "run_date": datetime.datetime.now().isoformat(timespec="seconds"),
            "year_window": {"year_min": ymin, "year_max": ymax, "label": label},
            "failed_checks": failed, "problems": [f"[{c}] {m}" for c, m in FAILS],
        }
        (up / "upload_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (up / "upload_check.log").write_text("\n".join(LOG) + "\n", encoding="utf-8")
        print(f"Wrote {up / 'upload_manifest.json'} and upload_check.log")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
