#!/usr/bin/env python3
"""
glmm_cloglog.py — cloglog GLMM with ICU-unit and hospital random intercepts, via R/lme4.

Used by 05_site_variation_analysis.py as an ADDITIONAL analysis alongside the site GLM. It
answers: is there any between-ICU-unit or between-hospital variation in the hourly hazard of
starting vasopressin, once case mix and ICU type are already in the model?

    cloglog(P(vaso_start)) ~ <the same fixed effects as the site GLM>
                             + (1 | location_name) + (1 | hospital_id)

The fixed effects are not re-specified here. The design matrix comes from
_build_design_matrix() in 05, so the GLMM cannot drift from the GLM (same z-scoring, same
spline basis, same dummy coding and reference levels, same ICU-type absorption). R contributes
only the random-effects machinery.

WHY R.  statsmodels has no usable binomial GLMM for this model:
  * BinomialBayesMixedGLM.fit_vb  — hardcodes logit (its ELBO is -log(1 + exp(eta))), so the
    cloglog link and the hazard-ratio interpretation are unavailable, and it returns a
    diagonal-only covariance (mean-field), which cannot support the delta-method standard
    errors that 08 computes from the full fixed-effect covariance.
  * BinomialBayesMixedGLM.fit_map — keeps any link (its logposterior and logposterior_grad are
    generic over self.family) and returns a full covariance, but it maximises the JOINT
    posterior over (fixed effects, variance components, random effects) without integrating
    the random effects out. That is degenerate for variance components: the objective gains
    k_vc * v - 0.5 * v^2 / vcp_p^2 as log(sd) -> -v, so the optimum sits at v = (number of
    levels) and tau^2 collapses to 0 from every starting value. Observed exactly: log_sd
    = -32.000 at UCMC (32 units) and -13.000 at MIMIC-anchoryears (13 units).
lme4 maximises the marginal likelihood, so the variance components are identified.

Degrades gracefully and never blocks the pipeline: if R or lme4 is missing, or no grouping
factor has enough levels, fit_site_glmm() returns None and 05 simply reports the GLM.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# A grouping factor needs this many observed levels before its variance is identifiable.
# A single-hospital site has no between-hospital variance to estimate.
MIN_RE_LEVELS = 5

# nAGQ=1 is the Laplace approximation and nAGQ=0 the faster penalized-IRLS approximation,
# which can understate variance components. lme4 cannot do nAGQ>1 with more than one grouping
# factor, so 1 is the most accurate option available here.
#
# The default is 0 purely for tractability: nAGQ=1 took 306 s on MIMIC-anchoryears (38k rows,
# 13 units) and did not finish within 25 min on NU (195k rows, 89 units + 9 hospitals), which
# is unworkable across 5 sites x 3 cohorts. Pass nagq=1 for a publication-grade fit at a
# single site and compare before reporting a variance component.
DEFAULT_NAGQ = 0

RE_COLS = ["location_name", "hospital_id"]

# Horizon for the per-level CRUDE initiation count, in hours since NE start. 4 matches the
# "started within 4 h" outcome the caterpillar plots report, so each level ships the
# unadjusted rate alongside its adjusted one. Seymour's headline range ("ICU admission rates
# ranged from 3% to 55%") is the UNADJUSTED one; without these counts a federated site can
# report only the adjusted figure and the crude comparison is impossible to reconstruct.
CRUDE_HORIZON_HOURS = 4

# Probe that prints a sentinel only when lme4 is present in that R library.
_LME4_PROBE = "suppressMessages(library(lme4)); cat(\"HAVE_LME4\")"

# Holds the resolved Rscript, or a single None once the search has failed, so a machine
# without R probes the candidate list once per process rather than once per (arm, cohort) --
# `05 --cohort both --model both` calls fit_site_glmm six times.
_R_CACHE: list = []

# Where to look for Rscript when it is NOT on PATH, per sys.platform. Installing R without
# putting it on PATH is the norm, not an edge case: the CRAN macOS installer only populates
# /Library/Frameworks, Posit's Linux builds install under /opt/R/<version>, and Homebrew's
# bin is routinely missing from a non-login shell's PATH. Globs are expanded newest-first.
# Any platform not listed here (freebsd, etc.) uses the Linux list.
_RSCRIPT_GLOBS = {
    "win32": [
        "C:/Program Files/R/R-*/bin/x64/Rscript.exe",
        "C:/Program Files/R/R-*/bin/Rscript.exe",
        "C:/Program Files/R/R-*/bin/i386/Rscript.exe",
    ],
    "darwin": [
        "/Library/Frameworks/R.framework/Resources/bin/Rscript",
        "/Library/Frameworks/R.framework/Versions/*/Resources/bin/Rscript",
        "/opt/homebrew/bin/Rscript",          # Homebrew, Apple silicon
        "/usr/local/bin/Rscript",             # Homebrew, Intel
        "/opt/local/bin/Rscript",             # MacPorts
    ],
    "linux": [
        "/usr/lib/R/bin/Rscript",             # Debian/Ubuntu r-base
        "/usr/local/lib/R/bin/Rscript",       # source build
        "/opt/R/*/bin/Rscript",               # Posit / RStudio official builds
        "/usr/local/bin/Rscript",
        "/usr/bin/Rscript",
    ],
}


def _rscript_candidates() -> list:
    """Every plausible Rscript path on this machine, best guess first."""
    import glob as _glob
    import os
    import shutil
    import sys

    cands: list = []

    def _add(p) -> None:
        p = Path(p)
        if p not in cands:
            cands.append(p)

    # 1. Explicit override. The one thing a site can always do when the search fails, and the
    #    only mechanism that works identically on all three platforms.
    if os.environ.get("RSCRIPT_PATH"):
        _add(os.environ["RSCRIPT_PATH"])
    # 2. PATH (the only branch that used to work off Windows).
    which = shutil.which("Rscript")
    if which:
        _add(which)
    # 3. R_HOME, set by RStudio and by `module load R` on HPC.
    if os.environ.get("R_HOME"):
        _exe = "Rscript.exe" if sys.platform == "win32" else "Rscript"
        _add(Path(os.environ["R_HOME"]) / "bin" / _exe)
    # 4. Windows registry.
    if sys.platform == "win32":
        try:
            out = subprocess.run(
                ["reg", "query", r"HKLM\SOFTWARE\R-core\R", "/v", "InstallPath"],
                capture_output=True, text=True, timeout=15)
            for ln in out.stdout.splitlines():
                if "InstallPath" in ln:
                    root = Path(ln.split("REG_SZ")[-1].strip())
                    _add(root / "bin" / "x64" / "Rscript.exe")
                    _add(root / "bin" / "Rscript.exe")
        except Exception:
            pass
    # 5. Platform install roots.
    for pattern in _RSCRIPT_GLOBS.get(sys.platform, _RSCRIPT_GLOBS["linux"]):
        for hit in sorted(_glob.glob(pattern), reverse=True):
            _add(hit)
    return cands


def find_rscript():
    """Locate an Rscript whose library has lme4: override, PATH, R_HOME, then install roots.

    Prefers an R whose library actually has lme4. A machine can carry several R versions with
    the package installed for only some of them, so picking the newest would silently fail.
    Returns None if no candidate has lme4; set RSCRIPT_PATH to point at one explicitly.
    """
    if _R_CACHE:
        return _R_CACHE[0]

    tried = []
    for c in _rscript_candidates():
        if not c.exists():
            continue
        try:
            r = subprocess.run([str(c), "-e", _LME4_PROBE],
                               capture_output=True, text=True, timeout=120)
            if "HAVE_LME4" in r.stdout:
                _R_CACHE.append(c)
                return c
            tried.append(f"{c} (no lme4)")
        except Exception as exc:
            tried.append(f"{c} ({type(exc).__name__})")
    # Say which R installations were found and rejected. "no R with lme4" on a machine that
    # plainly has R is otherwise impossible to act on.
    if tried:
        print("  [glmm] R found but unusable: " + "; ".join(tried))
    _R_CACHE.append(None)
    return None


def _as_list(x):
    """Coerce a JSON field to a list. A length-1 R vector can serialise as a bare scalar,
    and zipping over a bare string iterates its characters instead of yielding one name."""
    if x is None:
        return []
    if isinstance(x, (str, bytes)) or not isinstance(x, (list, tuple)):
        return [x]
    return list(x)


def _parse_random_effects(raw, ph: pd.DataFrame) -> dict:
    """{group: [{level, b, se, n_obs, n_patients, icu_type}]} from fit_glmer.R's ranef block.

    `b` is the level's SHRUNKEN deviation from the fixed-effect intercept on the cloglog
    scale and `se` its conditional SD -- the dot and the whisker of a caterpillar plot.
    Levels are returned sorted by b, which is the rank order a caterpillar is drawn in.

    n_patients and icu_type are counted here rather than in R, which is handed only the
    design matrix and the grouping columns and never sees stay_id. icu_type is the modal
    ICU type among the level's rows, so a downstream reader can evaluate a unit against its
    OWN ICU type's fixed effect instead of the site-wide ICU mix.

    Returns {} when the R side reported no ranef block (older result file, or condVar
    failed), so every caller degrades to the variance components alone.
    """
    if not isinstance(raw, dict):
        return {}
    out = {}
    for g, blk in raw.items():
        if not isinstance(blk, dict):
            continue
        levels = [str(x) for x in _as_list(blk.get("levels"))]
        bs = [float(x) for x in _as_list(blk.get("b"))]
        ses = _as_list(blk.get("se"))
        nobs = _as_list(blk.get("n_obs"))
        if not levels or len(bs) != len(levels):
            continue
        npat, icu, ninit, ninit_h = {}, {}, {}, {}
        if g in ph.columns:
            _key = ph[g].astype("object").astype(str)
            if "stay_id" in ph.columns:
                npat = ph.groupby(_key)["stay_id"].nunique().to_dict()
                # CRUDE (unadjusted) initiation counts per level. vaso_on is the outcome
                # column of the at-risk person-hours, so a stay_id with vaso_on == 1 is an
                # initiator and its hour is when initiation happened.
                if "vaso_on" in ph.columns:
                    _ev = ph[ph["vaso_on"] == 1]
                    ninit = _ev.groupby(_key.loc[_ev.index])["stay_id"].nunique().to_dict()
                    if "time_hour" in ph.columns:
                        _evh = _ev[_ev["time_hour"] < CRUDE_HORIZON_HOURS]
                        ninit_h = (_evh.groupby(_key.loc[_evh.index])["stay_id"]
                                   .nunique().to_dict())
            if "icu_type" in ph.columns:
                icu = (ph.assign(_k=_key).groupby("_k")["icu_type"]
                       .agg(lambda v: v.mode().iat[0] if not v.mode().empty else None)
                       .to_dict())
        rows = []
        for i, lv in enumerate(levels):
            _se = ses[i] if i < len(ses) else None
            _no = nobs[i] if i < len(nobs) else None
            rows.append({
                "level": lv,
                "b": bs[i],
                "se": float(_se) if _se is not None else float("nan"),
                "n_obs": int(_no) if _no is not None else 0,
                "n_patients": int(npat.get(lv, 0)),
                # Unadjusted counts, so downstream can form the crude rate and the
                # Seymour-style unadjusted range without any patient-level data.
                "n_initiators": int(ninit.get(lv, 0)),
                f"n_initiators_le{CRUDE_HORIZON_HOURS}h": int(ninit_h.get(lv, 0)),
                "crude_horizon_hours": CRUDE_HORIZON_HOURS,
                "icu_type": icu.get(lv),
            })
        out[g] = sorted(rows, key=lambda r: r["b"])
    return out


def _available_re(ph: pd.DataFrame) -> dict:
    return {g: int(ph[g].dropna().nunique()) for g in RE_COLS if g in ph.columns}


def fit_site_glmm(ph: pd.DataFrame, X: np.ndarray, col_names: list, site: str,
                  work_dir: Path, nagq: int = DEFAULT_NAGQ, cohort: str = ""):
    """Fit the cloglog GLMM and return a result dict, or None if it cannot be fit.

    ph must carry the grouping columns and be row-aligned with X (same order, same length).
    """
    if len(ph) != X.shape[0]:
        print(f"  [glmm] ph ({len(ph)}) and X ({X.shape[0]}) are not row-aligned — skipped")
        return None

    levels = _available_re(ph)
    usable = {g: n for g, n in levels.items() if n >= MIN_RE_LEVELS}
    if not usable:
        lv_desc = str(levels) if levels else "no grouping columns present"
        print(f"  [glmm] no grouping factor with >= {MIN_RE_LEVELS} levels "
              f"({lv_desc}) — GLMM not identifiable, skipped")
        return None

    rs = find_rscript()
    if rs is None:
        print("  [glmm] *** no R installation with lme4 found — GLMM SKIPPED, this site will "
              "fall back to the fixed-effects GLM and cannot contribute to the variance "
              "decomposition. Install R and run install.packages(\"lme4\"); if R is installed "
              "somewhere unusual, set RSCRIPT_PATH to its Rscript. ***")
        return None

    work_dir.mkdir(parents=True, exist_ok=True)
    # Tag the handoff files with the cohort: otherwise successive cohorts at one site
    # overwrite the same glmer_result_<site>.json and the leftovers are misleading.
    tag = f"{site}__{cohort}" if cohort else site
    safe = [f"v{i}" for i in range(len(col_names))]
    d = pd.DataFrame(X, columns=safe)
    d["y"] = ph["vaso_on"].values.astype(int)
    for g in RE_COLS:
        if g in ph.columns:
            d[g] = ph[g].astype("object").where(ph[g].notna(), None).values
    d.to_csv(work_dir / f"glmer_data_{tag}.csv", index=False)
    pd.DataFrame({"safe": safe, "term": col_names}).to_csv(
        work_dir / f"glmer_terms_{tag}.csv", index=False)

    script = Path(__file__).parent / "fit_glmer.R"
    usable_desc = ", ".join([f"{g}={n}" for g, n in usable.items()])
    print(f"  [glmm] lme4: {usable_desc}, nAGQ={nagq}")
    try:
        proc = subprocess.run([str(rs), str(script), tag, str(work_dir), str(nagq)],
                              capture_output=True, text=True, timeout=3600)
    except subprocess.TimeoutExpired:
        print("  [glmm] glmer timed out after 1h — skipped")
        return None
    for ln in proc.stdout.splitlines():
        if ln.strip():
            print(ln.rstrip())
    # The R script writes its JSON before printing its console summary, so a crash in the
    # summary leaves a perfectly good result behind and used to pass unnoticed. Say so.
    if proc.returncode != 0:
        print(f"  [glmm] NOTE: Rscript exited {proc.returncode}; "
              f"stderr: {(proc.stderr or '').strip()[:200]}")
    res_path = work_dir / f"glmer_result_{tag}.json"
    if not res_path.exists():
        print(f"  [glmm] no result written; R stderr: {proc.stderr.strip()[:300]}")
        return None
    res = json.loads(res_path.read_text())
    if not res.get("ok"):
        print(f"  [glmm] {res.get('error')}")
        return None

    terms = [str(t) for t in _as_list(res["terms"])]
    beta = np.atleast_1d(np.asarray(_as_list(res["beta"]), float))
    se = np.atleast_1d(np.asarray(_as_list(res["se"]), float))
    k = len(terms)
    cov = np.asarray(res["cov"], float).reshape(k, k) if res.get("cov") else np.diag(se ** 2)

    # RESID_VAR also lives in 05; recomputed here so this module has no import cycle.
    resid_var = float(np.pi ** 2 / 6)
    vcs = []
    for g, t2, sd, nl in zip(_as_list(res["vc_groups"]), _as_list(res["vc_tau2"]),
                             _as_list(res["vc_sd"]), _as_list(res["vc_nlevels"])):
        t2 = float(t2)
        vcs.append({
            "group": str(g), "n_levels": int(nl), "tau2": t2, "sd": float(sd),
            "icc": t2 / (t2 + resid_var) if (t2 + resid_var) > 0 else float("nan"),
            # cloglog scale, so the between-group spread is a median HAZARD ratio
            "mhr": float(np.exp(np.sqrt(2 * max(t2, 0.0)) * 0.6744897501960817)),
            "boundary": bool(t2 <= 1e-10),
            "structural_zero": False,
        })

    # A grouping factor observed at exactly one level contributes zero between-group variance by
    # construction -- a single-hospital health system has no between-hospital variation to find.
    # That is a real 0, not a missing value, so it is recorded as a variance component; without it
    # a patient-weighted pooled average silently uses only the sites that have more than one level.
    # A factor whose column is absent (n_levels = -1) is unmeasured and is deliberately left out.
    for g, nl in zip(_as_list(res.get("skipped_groups") or []),
                     _as_list(res.get("skipped_nlevels") or [])):
        nl = int(nl)
        if nl == 1:
            vcs.append({
                "group": str(g), "n_levels": 1, "tau2": 0.0, "sd": 0.0, "icc": 0.0, "mhr": 1.0,
                "boundary": True, "structural_zero": True,
            })

    return {
        "model": "Site cloglog GLMM, random intercepts for ICU unit and hospital (lme4::glmer)",
        "link": res["link"], "resid_var": resid_var, "nAGQ": int(res["nAGQ"]),
        "site": site, "n_obs": int(res["n_obs"]), "n_rows_dropped": int(res["n_rows_dropped"]),
        "singular": bool(res["singular"]), "convergence_messages": res["convergence_messages"],
        "aic": float(res["aic"]), "loglik": float(res["loglik"]),
        "fit_seconds": float(res["fit_seconds"]),
        # _as_list, not list(): a length-1 R character vector serialises as a bare JSON string,
        # and list("icu_Other ICU") iterates its characters instead of yielding one term name.
        "dropped_terms": [str(t) for t in _as_list(res.get("dropped_terms") or [])],
        "col_names": terms,
        "coefficients": {t: {"beta": float(b), "se": float(s), "hr": float(np.exp(b))}
                         for t, b, s in zip(terms, beta, se)},
        "cov": cov.tolist(),
        "variance_components": vcs,
        # Per-level conditional modes for the caterpillar plots. {} when the R side could
        # not produce them, which leaves everything else in this dict unchanged.
        "random_effects": _parse_random_effects(res.get("random_effects"), ph),
    }


def variance_components_frame(glmm: dict, cohort: str, site: str) -> pd.DataFrame:
    """Tidy one site variance-component set for the aggregate (PHI-free) CSV."""
    rows = []
    for v in glmm.get("variance_components", []):
        rows.append({"site": site, "cohort": cohort, "group": v["group"],
                     "n_levels": v["n_levels"], "tau2": v["tau2"], "sd": v["sd"],
                     "icc": v["icc"], "mhr": v["mhr"], "boundary": v["boundary"],
                     "link": glmm["link"], "nAGQ": glmm["nAGQ"],
                     "singular": glmm["singular"], "n_obs": glmm["n_obs"],
                     "n_rows_dropped": glmm["n_rows_dropped"],
                     "convergence_messages": glmm["convergence_messages"]})
    return pd.DataFrame(rows)


def random_effects_frame(glmm: dict, cohort: str, site: str,
                         min_n_patients: int = 0) -> pd.DataFrame:
    """Tidy per-level conditional modes for the aggregate (PHI-free) CSV and the site packet.

    Levels with fewer than `min_n_patients` patients are DROPPED. Two reasons: a shrunken
    estimate built on a handful of patients carries almost no information (it is pulled
    nearly all the way to the site mean anyway), and a per-ICU-unit row is the finest
    granularity this pipeline has ever exported, so the disclosure floor belongs here --
    at the point the numbers are written into the shared folder -- rather than at plot time.
    n_levels_suppressed records how many went, so a reader of the CSV can see the omission.

    Returns an empty frame when the GLMM produced no ranef block; callers skip the CSV.
    """
    rows = []
    for g, levels in (glmm.get("random_effects") or {}).items():
        kept = [r for r in levels if r["n_patients"] >= min_n_patients]
        for r in kept:
            rows.append({
                "site": site, "cohort": cohort, "group": g, **r,
                "n_levels_total": len(levels),
                "n_levels_suppressed": len(levels) - len(kept),
                "min_n_patients": min_n_patients,
                "link": glmm["link"], "nAGQ": glmm["nAGQ"],
                "singular": glmm["singular"],
            })
    return pd.DataFrame(rows)
