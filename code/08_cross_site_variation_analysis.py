#!/usr/bin/env python3
"""
08_cross_site_variation_analysis.py  [COORDINATING SITE ONLY]

Cross-site analysis of vasopressin use. Everything is built from the SAME site-specific
GLM that 05_site_variation_analysis.py fits at each site (this script imports 05's model
code, so the specification cannot drift):

  vaso_start ~ intercept + age_c + p_f_ratio_c + device_category (IMV ref)
          + creatinine_c + rrt + platelet_c + bilirubin_c + gcs_c + ICU type
          + rcs(NEE, 4) + rcs(time, 4)

  OUTCOME: the discrete-time hazard of INITIATING vasopressin. Rows are the hours from NE start up to and
  including the first vasopressin hour (hours before vasopressin starts); vaso_start = 1 only in that first
  vasopressin hour. Hours after vasopressin has started are not in the risk set.
  NEE is the PREVIOUS hour's NEE (0 at the first hour): the dose the clinician was looking at before acting.
  This also keeps the vasopressin contribution out of NEE, because the hour before the first vasopressin hour
  contains none. Other covariates are last-observed values at the current hour. `time` is the hour (from NE start) being modelled.

  LINK: complementary log-log (not logit), so the fit is the grouped-time analogue of a Cox model and
  exp(beta) is a HAZARD ratio. Latent-scale quantities use the cloglog residual variance pi^2/6
  (standard Gumbel); between-group spread is a median HAZARD ratio (MHR). The link itself lives in
  05_site_variation_analysis.py (m05.new_family / m05.inv_link / m05.RESID_VAR) so it cannot drift.

A. FEDERATED (all contributing sites; reads only each site's aggregate packet)
   * Site effect = complementary log-log hourly hazard of starting vasopressin for the reference patient (below), ICU type averaged
     over the site's own ICU mix; SE by the delta method from the packet's covariance matrix.
   * DerSimonian-Laird random-effects pooling of the site effects -> pooled effect, tau^2,
     I^2, ICC, MHR.  Two versions:  (clif) CLIF sites only;  (with_mimic) CLIF sites + BOTH MIMIC sites
     shown. MIMIC-anchoryears is a subset of MIMIC-all, so only MIMIC-anchoryears enters the pooled
     (DL, variance-attribution, pooled-curve) estimates; MIMIC-all is displayed but never pooled.
   * Covariate coefficients are converted to raw clinical units (each site z-scores with its own
     mean/SD) and DL-pooled.  Spline terms are site-specific (own knots) and are not pooled.
   * Variance attribution: covariate groups (from each site's fit), ICU type (within-site DL
     tau^2 across ICU types), site (DL tau^2 across sites), residual (pi^2/6).
   * P(vasopressin) for the reference patient vs NEE at t = 0, 3, 4, 5, 6, 12 h and vs time at
     NEE = 0.3, per site and DL-pooled.

B. POOLED PATIENT-LEVEL GLMM (sites whose patient-level data is available locally:
   UCMC, NU, RUSH) — the same specification as the per-site models: identical fixed effects
   plus health-system fixed effects, with random intercepts for hospital and ICU unit.
   Health system stays fixed because three levels cannot identify a variance component; the
   random effects sit where pooling helps, estimating hospital variance from all 12 hospitals
   at once rather than within each site, where the two single-hospital sites can only return
   a boundary zero. Gives site effects, a Love plot of covariate balance, and coefficients for
   the single all-models coefficient table.

Reference patient (the initiator-weighted cross-site median at the vasopressin initiation
hour): age 65, P/F 205 mmHg, IMV, creatinine 1.75 mg/dL, no RRT, platelets 173 x10^3/uL,
bilirubin 0.9 mg/dL, GCS 7, lactate 3.7 mmol/L (lactate arm), NEE 0.163 mcg/kg/min, t = 5 h.

Reads:   output/upload_to_box_<SITE>/<cohort>[_allyears]/models/<arm>/site_variation_packet_<cohort>_<SITE>.json
         output/patient_level_data_<SITE>/{cohort_<cohort>,features}.parquet   (pooled GLMM only)
Writes:  output/cross_site_results/<cohort>/   tables (CSV / JSON)
         output/cross_site_plots/<cohort>/     figures (shared with 07's plots)

Usage:
    uv run python code/08_cross_site_variation_analysis.py                 # all three cohorts
    uv run python code/08_cross_site_variation_analysis.py --cohort sepsis3
"""

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).parent.parent

sys.path.insert(0, str(Path(__file__).parent))
import analysis_variants as _av                  # noqa: E402  (needs the path insert above)

_ap = argparse.ArgumentParser()
_ap.add_argument("--cohort", default="both", choices=["sepsis3", "rhee", "rhee_clifpy", "both"])
_av.add_window_arg(_ap)
_av.add_model_arg(_ap, allow_both=True)
_args = _ap.parse_args()

WINDOW = _args.window

# ── single source of truth for the model: reuse 05's code ─────────────────────
_spec = importlib.util.spec_from_file_location("site05", BASE_DIR / "code" / "05_site_variation_analysis.py")
m05 = importlib.util.module_from_spec(_spec)
_argv, sys.argv = sys.argv, [sys.argv[0], "--window", WINDOW]
try:
    _spec.loader.exec_module(m05)
finally:
    sys.argv = _argv

# m05 is imported with only 08's --window, so an `--window all` run never reads the config's
# main bounds (year_window stops when they are missing). The pooled patient-level arm (B)
# below filters through m05.YEAR_MIN / YEAR_MAX, so those bounds have to match the window 08
# was asked for or arm B would be fit on a different set of patients than the packets in
# arm A describe.
m05.WINDOW = WINDOW
m05.YEAR_MIN, m05.YEAR_MAX = _av.window_bounds(WINDOW, m05._cfg)

OUTPUT_ROOT = m05.OUTPUT_ROOT
LOGO_PAL    = {k.upper(): v for k, v in m05.LOGO_PAL.items()}
DATA_ROOT   = OUTPUT_ROOT / "output"
MIMIC_SITES = {"MIMIC", "MIMIC-all", "MIMIC-anchoryears"}
NOT_POOLED  = {"MIMIC-all"}       # shown, never pooled: it contains every MIMIC-anchoryears patient


def pool_sites(sites: list) -> list:
    return [s for s in sites if s not in NOT_POOLED]
POOLED_GLM_SITES = ["UCMC", "NU", "RUSH"]       # patient-level data available to the coordinating site
POOLED_REF_SITE  = "UCMC"
_COHORT_LABELS = m05._COHORT_LABELS
_FALLBACK = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#b07aa1", "#76b7b2", "#edc948", "#ff9da7"]

# Reference patient (the paper's definition). Median covariates at the vasopressin
# initiation hour among initiators, pooled over CLIF sites and weighted by initiator
# count. Must stay in step with the REF_* constants in 05 -- see the note there.
REF = {"age": 65.0, "p_f_ratio": 205.0, "creatinine": 1.75, "platelet": 173.0,
       "bilirubin": 0.9, "gcs": 7.0, "rrt": 0.0,
       # Taken from 05 rather than restated, so the two cannot drift. Only read in the
       # lactate arm; carries 05's caveat that it is a UCMC-only median, not the
       # initiator-weighted cross-site one. Without it build_X leaves lactate_c at 0.0 --
       # the z-scored *mean* lactate -- and silently draws the wrong reference patient.
       "lactate": m05.REF_LACTATE}
REF_DEVICE = "IMV"
REF_NEE    = 0.163
REF_T      = 5.0
# Panel grid / reference table over hours since NE start. With the time spline out of the
# model (m05.INCLUDE_TIME_SPLINE) every t gives the same prediction, so one point is enough
# and the vs-time figure is skipped entirely.
HAS_TIME_TERM = bool(getattr(m05, "INCLUDE_TIME_SPLINE", True))
T_POINTS   = [0, 3, 4, 5, 6, 12] if HAS_TIME_TERM else [REF_T]
# Hours plotted as individual single-panel figures, zoomed for the region where the
# hourly initiation hazard actually lives.
# With no time term these would all be the same curve as the single-panel p_vaso_vs_nee
# figure, so none are written.
T_POINTS_SINGLE = [3, 4, 5, 8, 12] if HAS_TIME_TERM else []
NEE_XLIM_ZOOM = (0.0, 1.0)
P_YLIM_ZOOM   = (0.0, 0.3)

# Coefficient units for the readable table (per this many raw units)
UNIT = {"age": 10, "p_f_ratio": 100, "creatinine": 1, "platelet": 100, "bilirubin": 1, "gcs": 1,
        "lactate": 1}
TERM_LABEL = {"age": "Age (per 10 y)", "p_f_ratio": "P/F ratio (per 100 mmHg)",
              "creatinine": "Creatinine (per 1 mg/dL)", "platelet": "Platelets (per 100 x10^3/uL)",
              "bilirubin": "Bilirubin (per 1 mg/dL)", "gcs": "GCS (per 1 point)", "rrt": "RRT",
              "lactate": "Lactate (per 1 mmol/L)"}

_RESID = m05.RESID_VAR          # pi^2/6: the cloglog latent residual variance


def site_color(site: str, i: int = 0) -> str:
    return LOGO_PAL.get(site.upper(), LOGO_PAL.get(site.split("-")[0].upper(), _FALLBACK[i % len(_FALLBACK)]))


def _label(site: str) -> str:
    return site


# ══════════════════════════════════════════════════════════════════════════════
# Linear-predictor machinery (works for per-site models and the pooled GLM)
# ══════════════════════════════════════════════════════════════════════════════
def design_rows(model: dict, nee, t, icu_w: dict | None = None, site: str | None = None,
                device: str = REF_DEVICE, icu_single: str | None = None) -> np.ndarray:
    """Rows of the design vector at the reference patient for arrays of NEE and time.

    icu_w:       {icu_type: weight} — ICU-type dummies take these weights (averages over ICU mix).
    icu_single:  put the whole weight on one ICU type instead (reference type -> all dummies 0).
    site:        activates the matching site_<S> dummy (pooled GLMM only).
    """
    nee = np.atleast_1d(np.asarray(nee, float))
    t   = np.atleast_1d(np.asarray(t, float))
    n   = max(len(nee), len(t))
    nee, t = np.broadcast_to(nee, (n,)).copy(), np.broadcast_to(t, (n,)).copy()
    names = model["col_names"]
    nee_b = m05._rcs_basis(nee, np.array(model["nee_knots"]))
    # A model fit without the hours-since-initiation spline has no rcs_time_* columns; the
    # knots are still in the packet, but the basis is never needed (and `t` is then ignored).
    _has_time = any(nm.startswith("rcs_time_") for nm in names)
    time_b = m05._rcs_basis(t, np.array(model["time_knots"])) if _has_time else None
    means, sds = model["means"], model["sds"]
    X = np.zeros((n, len(names)))
    for j, nm in enumerate(names):
        if nm == "intercept":
            X[:, j] = 1.0
        elif nm.endswith("_c") and nm[:-2] in REF:
            c = nm[:-2]
            X[:, j] = (REF[c] - means[c]) / sds[c]
        elif nm == "rrt":
            X[:, j] = REF["rrt"]
        elif nm.startswith("device_"):
            X[:, j] = float(nm[len("device_"):] == device)
        elif nm.startswith("icu_"):
            k = nm[len("icu_"):]
            if icu_single is not None:
                X[:, j] = float(k == icu_single)
            else:
                X[:, j] = (icu_w or {}).get(k, 0.0)
        elif nm.startswith("rcs_nee_"):
            X[:, j] = nee_b[:, int(nm.rsplit("_", 1)[1])]
        elif nm.startswith("rcs_time_"):
            X[:, j] = time_b[:, int(nm.rsplit("_", 1)[1])]
        elif nm.startswith("site_"):
            X[:, j] = float(site is not None and nm[len("site_"):] == site)
    return X


def lp_and_se(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta = np.array([model["coefficients"][nm]["beta"] for nm in model["col_names"]])
    cov = np.asarray(model["cov"])
    lp = X @ beta
    se = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", X, cov, X)))
    return lp, se


# cloglog inverse link, shared with 05 (h = 1 - exp(-exp(eta)))
inv_link = m05.inv_link


def dl_pool(b, se, max_se: float = 10.0) -> dict:
    """DerSimonian-Laird random-effects pooling; also ICC / MHR / I^2 for between-site variance.

    Estimates pooled here are cloglog-scale, so the median ratio is a median HAZARD ratio."""
    b, se = np.asarray(b, float), np.asarray(se, float)
    ok = np.isfinite(b) & np.isfinite(se) & (se > 0) & (se < max_se)
    b, v = b[ok], se[ok] ** 2
    k = len(b)
    if k == 0:
        return {"k": 0}
    w = 1 / v
    fe = float((w * b).sum() / w.sum())
    Q = float((w * (b - fe) ** 2).sum())
    C = float(w.sum() - (w ** 2).sum() / w.sum())
    tau2 = max(0.0, (Q - (k - 1)) / C) if (k > 1 and C > 0) else 0.0
    wr = 1 / (v + tau2)
    mu = float((wr * b).sum() / wr.sum())
    se_mu = float(np.sqrt(1 / wr.sum()))
    return {"k": k, "mu": mu, "se": se_mu, "ci_lo": mu - 1.96 * se_mu, "ci_hi": mu + 1.96 * se_mu,
            "tau2": tau2, "Q": Q, "I2": (max(0.0, (Q - (k - 1)) / Q) if Q > 0 and k > 1 else 0.0),
            "icc": tau2 / (tau2 + _RESID), "mhr": float(np.exp(np.sqrt(2 * tau2) * 0.6745)) if tau2 > 0 else 1.0,
            "used": ok}


# ══════════════════════════════════════════════════════════════════════════════
# Loading federated packets
# ══════════════════════════════════════════════════════════════════════════════
# What a packet's `reference_patient` stamp must equal to be poolable here. Built from this
# script's own REF constants so the two can never drift apart silently.
def _ref_patient_expected() -> dict:
    """What a packet's `reference_patient` stamp must equal to be poolable here.

    Built from this script's own REF constants so the two cannot drift apart silently, and
    recomputed per call because it depends on the model arm: 05 stamps a lactate value only
    in the lactate arm, so a fixed dict rejected either every base packet or every lactate
    one depending on which way it was written.
    """
    exp = {
        "age": REF["age"], "p_f_ratio": REF["p_f_ratio"], "creatinine": REF["creatinine"],
        "rrt": REF["rrt"], "platelet": REF["platelet"], "bilirubin": REF["bilirubin"],
        "gcs": REF["gcs"], "device_category": REF_DEVICE, "nee": REF_NEE, "time": REF_T,
    }
    if m05.INCLUDE_LACTATE:
        exp["lactate"] = REF["lactate"]
    return exp


def load_packets(cohort: str, model: str) -> dict:
    """{site: packet} for every usable packet in this (window, model arm) variant.

    Path: upload_to_box_<SITE>/<cohort dir>/models/<arm>/site_variation_packet_<cohort>_<SITE>.json
    """
    # The reference-patient and covariate checks below read m05's arm-dependent globals, so
    # the arm must match the packets being asked for. Set it here rather than trusting the
    # caller: a mismatch rejects every packet and shows up only as an empty results folder.
    if m05.MODEL_ARM != model:
        m05._set_model_arm(model)
    out = {}
    cohort_dir = _av.cohort_dir_name(cohort, WINDOW)
    for d in sorted(DATA_ROOT.glob("upload_to_box_*")):
        site = d.name[len("upload_to_box_"):]
        if site == "MIMIC":                      # retired pre-split folder
            continue
        p = _av.model_dir(d / cohort_dir, model) / _av.packet_name(cohort, site)
        if not p.exists():
            continue
        try:
            pkt = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"  {site}: unreadable packet ({exc})")
            continue
        m = pkt.get("per_site_model") or {}
        if m.get("outcome") != "vaso_start_hazard":
            print(f"  {site}: packet is from the earlier 'vasopressin currently on' model - not comparable with the "
                  "initiation-hazard site models; re-run 05 there.")
            continue
        if "cov" not in m or "col_names" not in m:
            print(f"  {site}: packet predates the single-site GLM format (no covariance) — re-run 05 there.")
            continue
        # The reference patient defines what every intercept, P_ref and reference-patient curve
        # in this script MEANS, so packets anchored on different reference patients cannot be
        # compared or pooled. A packet with no stamp predates the re-anchoring to at-initiation
        # medians and is likewise not comparable.
        _rp = m.get("reference_patient")
        if _rp is None:
            print(f"  {site}: packet predates the reference-patient stamp, so it is anchored on the old "
                  "reference patient (age 60, P/F 300, room air, GCS 15, NEE 0.3) - not comparable with "
                  "the re-anchored sites; re-run 05 there.")
            continue
        _expected = _ref_patient_expected()
        if _rp != _expected:
            _diff = {k: (v, _expected.get(k)) for k, v in _rp.items()
                     if _expected.get(k) != v}
            _diff.update({k: (None, v) for k, v in _expected.items() if k not in _rp})
            print(f"  {site}: packet was fit at a different reference patient {_diff} "
                  "(packet value, expected) - re-run 05 there.")
            continue
        # A packet carries the arm and window it was fit under. Pooling a no-lactate site
        # with a with-lactate one would silently average two different specifications, and
        # pooling a 2019-2025 site with an all-years one would average two different cohorts.
        # Both are read from the packet rather than inferred from the path, so a packet
        # copied into the wrong folder is caught instead of trusted.
        _arm = pkt.get("model_arm")
        if _arm is None:
            print(f"  {site}: packet predates the model-arm stamp, so which specification it was "
                  f"fit under is unknown - re-run 05 there.")
            continue
        if _arm != model:
            print(f"  {site}: packet is from the {_arm!r} arm but this run is {model!r} "
                  f"- excluded (check how it was collected).")
            continue
        _win = pkt.get("window", "main")
        if _win != WINDOW:
            print(f"  {site}: packet is from the {_win!r} window but this run is {WINDOW!r} "
                  f"- excluded (check how it was collected).")
            continue
        if m.get("link") != m05.LINK_NAME:
            print(f"  {site}: packet was fit with link {m.get('link') or 'logit (pre-cloglog)'}, not "
                  f"{m05.LINK_NAME} — not comparable with the other sites; re-run 05 there.")
            continue
        if m.get("diagnostics", {}).get("converged") is False:
            # A diverged cloglog fit returns |beta| ~ 1e14, which would swamp the DL pooling
            # and the variance attribution, so the site is excluded rather than silently mixed in.
            print(f"  {site}: the site GLM did not converge — excluded from pooling. Re-run 05 there "
                  "and check the separation warning it prints.")
            continue
        out[site] = pkt
    return out


def icu_weights(pkt: dict, site: str) -> dict:
    """Patient share per ICU type, from the site's own effective-intercept table (reference type
    gets whatever the dummies leave over)."""
    ei = (pkt.get("structural_models", {}).get(site) or {}).get("ward_effective_intercepts") or {}
    tot = sum(v.get("n_patients", 0) for v in ei.values())
    if not tot:
        return {}
    return {k: v["n_patients"] / tot for k, v in ei.items() if not v.get("is_reference")}


def site_sets(packets: dict) -> dict:
    clif = [s for s in packets if s not in MIMIC_SITES]
    versions = {"clif": clif}
    mimic = [m for m in ("MIMIC-all", "MIMIC-anchoryears") if m in packets]
    if mimic:
        versions["with_mimic"] = clif + mimic
    return versions


# ══════════════════════════════════════════════════════════════════════════════
# A1. Site effects at the reference patient + DL pooling
# ══════════════════════════════════════════════════════════════════════════════
def site_effects(packets: dict, sites: list) -> pd.DataFrame:
    """Federated site effect = the site GLM's own intercept, with its model SE.

    This is deliberately NOT a prediction at the reference patient. Each site fits its own
    NEE spline with its own knots (and its own time spline, when that term is in the model),
    so the per-site curves differ in SHAPE, not just by a vertical shift; reading them off at
    a single point makes the "site effect" depend on which point is chosen. Evaluated at NEE 0.3 / t = 5 h the three CLIF curves
    happen to cross, so the spread collapses to 0.13 and DL floors tau^2 to zero, while at
    NEE 0.1 the same sites spread by 0.88 and tau^2 = 0.092. The intercept is the model's
    own site-level parameter and does not move with an arbitrary reference point.

    p_ref is still reported for interpretation (hourly hazard for the reference patient,
    ICU type averaged over the site's own mix), but nothing downstream pools it.
    """
    rows = []
    for s in sites:
        m = packets[s]["per_site_model"]
        a = m["coefficients"]["intercept"]
        X = design_rows(m, REF_NEE, REF_T, icu_w=icu_weights(packets[s], s))
        lp, _ = lp_and_se(m, X)
        rows.append({"site": s, "n_patients": m["n_patients"],
                     "cloglog": float(a["beta"]), "se": float(a["se"]),
                     "p_ref": float(inv_link(lp[0])), "icu_ref": m.get("icu_ref"),
                     "device_ref": m.get("device_ref"), "pooled": s not in NOT_POOLED})
    return pd.DataFrame(rows)


def plot_site_effects(eff: pd.DataFrame, dl: dict, glm_eff: dict | None, cohort: str, path: Path, title_extra: str):
    sites = list(eff["site"])
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.55 * (len(sites) + 3))))
    ys = np.arange(len(sites))
    for i, r in eff.reset_index(drop=True).iterrows():
        c = site_color(r["site"], i)
        ax.errorbar(r["cloglog"], i, xerr=1.96 * r["se"], fmt="o", color=c, capsize=3, markersize=7, zorder=3)
        if glm_eff and r["site"] in glm_eff:
            g = glm_eff[r["site"]]
            # intercept + site FE, so it is on the same baseline scale as the federated
            # intercepts rather than being a contrast against the reference site
            ax.errorbar(g["baseline"], i + 0.22, xerr=1.96 * g["baseline_se"], fmt="^", color=c, mfc="white",
                        capsize=2, markersize=6, alpha=0.9, zorder=2)
    if dl.get("k", 0) >= 1:
        y = len(sites) + 0.3
        ax.fill([dl["ci_lo"], dl["mu"], dl["ci_hi"], dl["mu"]], [y, y - 0.28, y, y + 0.28], color="black", zorder=3)
        ax.axvline(dl["mu"], color="grey", linestyle=":", linewidth=0.9)
    ax.set_yticks(list(ys) + ([len(sites) + 0.3] if dl.get("k", 0) >= 1 else []))
    ax.set_yticklabels([f"{r.site}  (n={r.n_patients:,}{'' if r.pooled else '; not pooled'})" for r in eff.itertuples()]
                       + ([f"DL pooled  (τ²={dl['tau2']:.3f}, I²={dl['I2']:.0%})"] if dl.get("k", 0) >= 1 else []), fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Site effect: site GLM intercept, complementary log-log scale (95% CI)")
    sub = "  ○ federated GLM   △ pooled patient-level GLM (site FE)" if glm_eff else ""
    ax.set_title(f"Site effects — {_COHORT_LABELS.get(cohort, cohort)}  {title_extra}\n"
                 f"ref: age 60, P/F 300, room air, Cr 0.8, no RRT, plt 200, bili 0.7, GCS 15, NEE 0.3, t=5 h{sub}",
                 fontsize=9, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# A2. Coefficients in raw units
# ══════════════════════════════════════════════════════════════════════════════
def raw_coefficients(model: dict) -> dict:
    """{term: (beta, se)} in raw clinical units (per UNIT) for poolable terms."""
    co, means, sds = model["coefficients"], model["means"], model["sds"]
    out = {}
    for c in m05._CONT_COLS:
        k = f"{c}_c"
        if k in co:
            f = UNIT[c] / sds[c]
            out[c] = (co[k]["beta"] * f, co[k]["se"] * f)
    if "rrt" in co:
        out["rrt"] = (co["rrt"]["beta"], co["rrt"]["se"])
    for k, v in co.items():
        if k.startswith("device_"):
            out[k] = (v["beta"], v["se"])
        if k.startswith("icu_") and model.get("icu_ref") == m05._ICU_TYPE_REF:
            out[k] = (v["beta"], v["se"])
    return out


def coefficient_rows(packets: dict, versions: dict, glm: dict | None) -> list:
    rows = []

    def add(model, site, term, b, se, k=None):
        rows.append({"model": model, "site": site, "term": term,
                     "label": TERM_LABEL.get(term, term.replace("device_", "Device: ").replace("icu_", "ICU: ")),
                     "beta": b, "se": se, "hr": float(np.exp(b)),
                     "hr_ci_lo": float(np.exp(b - 1.96 * se)), "hr_ci_hi": float(np.exp(b + 1.96 * se)), "k_sites": k})

    per_site = {s: raw_coefficients(p["per_site_model"]) for s, p in packets.items()}
    for s, d in per_site.items():
        for term, (b, se) in d.items():
            add("Federated per-site GLM", s, term, b, se)
    for vname, sites in versions.items():
        sites = pool_sites(sites)
        terms = sorted({t for s in sites for t in per_site[s]})
        for term in terms:
            pooled = dl_pool([per_site[s][term][0] for s in sites if term in per_site[s]],
                             [per_site[s][term][1] for s in sites if term in per_site[s]])
            if pooled.get("k", 0) >= 1:
                add(f"DL pooled ({vname})", "pooled", term, pooled["mu"], pooled["se"], pooled["k"])
    if glm and "error" not in glm:
        for term, (b, se) in raw_coefficients(glm).items():
            add(f"Pooled GLM ({'+'.join(glm['sites'])}, site FE)", "pooled", term, b, se, len(glm["sites"]))
    return rows


def plot_coefficient_forest(rows: list, cohort: str, path: Path):
    df = pd.DataFrame(rows)
    df = df[df["site"] == "pooled"]
    if df.empty:
        return
    terms = [t for t in list(UNIT) + ["rrt"] if t in set(df["term"])]
    models = list(dict.fromkeys(df["model"]))
    cols = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b"]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(terms) * max(1, len(models)) + 2))
    for mi, mname in enumerate(models):
        for ti, t in enumerate(terms):
            r = df[(df["model"] == mname) & (df["term"] == t)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = ti + (mi - (len(models) - 1) / 2) * 0.22
            ax.errorbar(r["hr"], y, xerr=[[r["hr"] - r["hr_ci_lo"]], [r["hr_ci_hi"] - r["hr"]]], fmt="o",
                        color=cols[mi % 4], capsize=2, markersize=5, label=mname if ti == 0 else None)
    ax.axvline(1, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([TERM_LABEL.get(t, t) for t in terms], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Hazard ratio for starting vasopressin in the hour (95% CI)")
    ax.set_title(f"Coefficients by model — {_COHORT_LABELS.get(cohort, cohort)}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# A3. Variance attribution
# ══════════════════════════════════════════════════════════════════════════════
# Draw order is this dict's order. "ICU unit" and "Hospital" are the GLMM random-intercept
# variances, so they sit next to the ICU-type fixed effects and before the between-site term:
# the bar then reads patient case mix -> unit -> hospital -> health system -> unexplained.
_GROUP_COLORS = {"Age": "#a6cee3", "P/F ratio": "#1f78b4", "Creatinine": "#b2df8a", "Platelets": "#33a02c",
                 "Bilirubin": "#fb9a99", "GCS": "#e31a1c", "Lactate": "#9e3d22", "RRT": "#fdbf6f",
                 "Device category": "#ff7f00",
                 "NEE dose": "#cab2d6", "Time on NE": "#6a3d9a", "ICU type": "#ffff99",
                 "ICU unit": "#8c6d31", "Hospital": "#d9a441", "Site": "#b15928",
                 "Unexplained": "#cccccc"}


def _icu_variance_fallback(pkt: dict, site: str) -> float:
    """Only for packets made before ICU type joined the covariate groups (e.g. a site that has not rerun 05):
    variance of the ICU-type fixed effects, weighted by patients per ICU type instead of patient-hours."""
    ei = (pkt.get("structural_models", {}).get(site) or {}).get("ward_effective_intercepts") or {}
    n = np.array([v.get("n_patients", 0) for v in ei.values()], float)
    ref = next((v["alpha"] for v in ei.values() if v.get("is_reference")), None)
    if ref is None or n.sum() == 0:
        return 0.0
    eff = np.array([v["alpha"] - ref for v in ei.values()], float)       # = beta_j (reference = 0)
    w = n / n.sum()
    return float((w * (eff - (w * eff).sum()) ** 2).sum())


def variance_attribution(packets: dict, sites: list, dl: dict,
                         site_var_pooled: float = None) -> pd.DataFrame:
    """Per site: Var of every covariate group's linear-predictor contribution (ICU type included, from 05),
    the between-site variance, and pi^2/6; each as a % of their sum.

    The "Site" component is the federated DL tau^2 of the per-site GLM intercepts. When the
    pooled patient-level GLM is available, its site fixed-effect variance is carried in the
    extra column `sigma2_site_pooled_glm` / `pct_site_pooled_glm` so both GLM-based estimates
    of the site contribution are reportable side by side; they can differ substantially,
    because the federated DL with few sites is much less able to resolve a site effect.
    """
    tau2_site = float(dl.get("tau2") or 0.0)
    rows = []
    for s in sites:
        cv = (packets[s].get("covariate_variance") or {}).get(s) or {}
        groups = dict(cv.get("group_sigma2") or {})
        if "ICU type" not in groups:
            groups["ICU type"] = _icu_variance_fallback(packets[s], s)
            print(f"  {s}: packet predates the ICU-type covariate group - ICU variance approximated "
                  "(patient-weighted); rerun 05 at that site")
        # GLMM random-intercept variances (ICU unit, hospital). Empty for a site whose
        # primary model is the plain GLM, which simply omits those bars for that site.
        re_groups = dict(cv.get("re_sigma2") or {})
        comp = {**groups, **re_groups, "Site": tau2_site, "Unexplained": _RESID}
        tot = sum(comp.values())
        # The same decomposition with the pooled-GLM site variance substituted for the
        # federated tau^2, so the two site estimates can be compared on one scale.
        sv = tau2_site if site_var_pooled is None else float(site_var_pooled)
        tot_p = sum({**groups, **re_groups, "Site": sv, "Unexplained": _RESID}.values())
        for k, v in comp.items():
            v_p = sv if k == "Site" else v
            rows.append({"site": s, "component": k, "sigma2": v, "pct": 100 * v / tot if tot else np.nan,
                         "n_sites": 1, "n_sites_pooled": np.nan,
                         "sigma2_site_pooled_glm": sv if k == "Site" else np.nan,
                         "pct_pooled_glm_sitevar": 100 * v_p / tot_p if tot_p else np.nan,
                         "n_patients": packets[s]["per_site_model"]["n_patients"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        dfp = df[df["site"].isin(pool_sites(sites))]
        w = dfp.groupby("component").apply(lambda g: np.average(g["pct"], weights=g["n_patients"]))
        # How many of the pooled sites actually contributed each component. The covariate groups
        # and Unexplained come from every site, but ICU unit and Hospital exist only where the
        # GLMM could estimate them, so their pooled percentage is an average over a SUBSET. Record
        # the count rather than letting the pooled bar imply all sites.
        n_sites_pooled = len(dfp.drop_duplicates("site"))
        n_by_comp = dfp.groupby("component")["site"].nunique().to_dict()
        # The same patient-weighted average for the pooled-GLM site-variance version, so the
        # pooled row is not left blank for that column (summing a NaN sigma2 column to build
        # a denominator silently yields 0 and a meaningless percentage).
        wp = dfp.groupby("component").apply(
            lambda g: np.average(g["pct_pooled_glm_sitevar"], weights=g["n_patients"])
            if g["pct_pooled_glm_sitevar"].notna().all() else np.nan)
        allrows = [{"site": "All pooled sites (patient-weighted)", "component": k, "sigma2": np.nan, "pct": v,
                    "n_sites": int(n_by_comp.get(k, 0)), "n_sites_pooled": n_sites_pooled,
                    "sigma2_site_pooled_glm": float(dfp.loc[dfp["component"] == "Site", "sigma2_site_pooled_glm"].iloc[0])
                                              if k == "Site" and (dfp["component"] == "Site").any() else np.nan,
                    "pct_pooled_glm_sitevar": float(wp.get(k, np.nan)),
                    "n_patients": int(dfp.drop_duplicates("site")["n_patients"].sum())} for k, v in w.items()]
        df = pd.concat([df, pd.DataFrame(allrows)], ignore_index=True)
    return df


# Manuscript size: 200 mm wide, 500 DPI, all text >= 7 pt. The height keeps the aspect ratio the figure had
# before (1633 px wide; height 302 + 83.5 px per row), i.e. 2.57:1 with 4 rows and 2.03:1 with 6 rows.
VA_W_MM, VA_DPI, VA_FS = 200.0, 500, 7


def _partial_component_note(df: pd.DataFrame) -> str:
    """Name the components the pooled bar could not average over every site.

    ICU unit and Hospital exist only where the GLMM could estimate them: a site with no ICU unit
    recorded contributes neither, and a single-hospital site contributes no between-hospital
    variance. Their pooled percentage is therefore an average over a subset of sites, and a bar
    chart cannot show that on its own.
    """
    if "n_sites" not in df.columns or "n_sites_pooled" not in df.columns:
        return ""
    pooled = df[df["n_sites_pooled"].notna()]
    if pooled.empty:
        return ""
    k = int(pooled["n_sites_pooled"].iloc[0])
    short = pooled[pooled["n_sites"] < k]
    if short.empty:
        return ""
    bits = [f"{r.component} ({int(r.n_sites)} of {k})" for r in short.itertuples()]
    return ("Pooled bar averages over all " + str(k) + " sites except: " + ", ".join(bits)
            + " - estimable only where the model could identify that grouping factor.")


def plot_variance_attribution(df: pd.DataFrame, cohort: str, path: Path, title_extra: str,
                              value_col: str = "pct", site_note: str = ""):
    """Stacked variance decomposition, one bar per site plus the pooled bar.

    value_col selects which site-variance version to draw: "pct" uses the federated DL tau^2
    of the per-site GLM intercepts, "pct_pooled_glm_sitevar" uses the pooled patient-level
    GLM's site fixed-effect variance. The two can differ a lot -- with few sites the
    federated DL often cannot resolve a site effect and returns tau^2 = 0 -- so the figure
    names the one it is showing rather than leaving it implicit.
    """
    if df.empty:
        return
    if value_col not in df.columns or df[value_col].isna().all():
        value_col = "pct"
    import textwrap
    order = [c for c in _GROUP_COLORS if c in set(df["component"])]
    rows = list(dict.fromkeys(df["site"]))
    n = len(rows)
    W = VA_W_MM / 25.4
    H = W * (302 + 83.5 * n) / 1633.0
    fs = VA_FS
    left, right, top, bottom = 1.22, 0.12, 0.30, 0.86            # inches around the axes
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]}):
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([left / W, bottom / H, (W - left - right) / W, (H - top - bottom) / H])
        for yi, site in enumerate(rows):
            x0 = 0.0
            sub = df[df["site"] == site].set_index("component")[value_col]
            for c in order:
                v = float(sub.get(c, 0.0) or 0.0)
                if v <= 0 and c != "Site":
                    continue
                ax.barh(yi, max(v, 0.0), left=x0, color=_GROUP_COLORS[c], edgecolor="white", height=0.66,
                        label=c if yi == 0 else None)
                if v >= 4:
                    ax.text(x0 + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=fs, color="#0b0b0b")
                x0 += v
        ax.set_yticks(range(n))
        ax.set_yticklabels(["\n".join(textwrap.wrap(r, 18)) for r in rows], fontsize=fs, color="#0b0b0b",
                           linespacing=1.05)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.tick_params(axis="x", labelsize=fs, length=2)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("% of total latent-scale variance (Nakagawa & Schielzeth)", fontsize=fs, color="#52514e")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        fig.text(0.008, 1 - 0.05 / H, f"Variance attribution - {_COHORT_LABELS.get(cohort, cohort)}  {title_extra}",
                 fontsize=fs + 1, fontweight="bold", ha="left", va="top")
        _pn = _partial_component_note(df)
        # site_note is a parenthesised clause with no terminator, so joining on a bare space runs
        # the two sentences together ("...(sigma2 = 0.1168) Pooled bar averages over...").
        _bits = [x.rstrip() for x in (site_note, _pn) if x]
        _note = "  ".join(b if b.endswith((".", "!", "?")) else b + "." for b in _bits)
        if _note:
            fig.text(0.008, 1 - 0.19 / H, "\n".join(textwrap.wrap(_note, 150)), fontsize=fs,
                     color="#52514e", ha="left", va="top", linespacing=1.3)
        h, l = ax.get_legend_handles_labels()
        fig.legend(h, l, ncol=7, fontsize=fs, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=False,
                   columnspacing=1.2, handlelength=1.2, handletextpad=0.5)
        fig.savefig(path, dpi=VA_DPI, facecolor="white")            # fixed canvas: exactly 200 mm wide
        plt.close(fig)
    print(f"  Saved: {path.name}   ({VA_W_MM:.0f} mm wide, {VA_DPI} dpi)")


# ══════════════════════════════════════════════════════════════════════════════
# A4. P(vasopressin | reference patient) vs NEE (several t) and vs time
# ══════════════════════════════════════════════════════════════════════════════
def _curves(packets: dict, sites: list, nee, t, glm: dict | None):
    """Per-site and DL-pooled linear predictors on a grid; returns dict name -> (lp, se)."""
    out, lps, ses = {}, [], []
    for s in sites:
        m = packets[s]["per_site_model"]
        lp, se = lp_and_se(m, design_rows(m, nee, t, icu_w=icu_weights(packets[s], s)))
        out[s] = (lp, se)
        if s not in NOT_POOLED:
            lps.append(lp)
            ses.append(se)
    if lps:
        L, S = np.array(lps), np.array(ses)
        mu, lo, hi = [], [], []
        for j in range(L.shape[1]):
            d = dl_pool(L[:, j], S[:, j])
            mu.append(d.get("mu", np.nan))
            lo.append(d.get("ci_lo", np.nan))
            hi.append(d.get("ci_hi", np.nan))
        out["__pooled__"] = (np.array(mu), (np.array(hi) - np.array(lo)) / (2 * 1.96), np.array(lo), np.array(hi))
    return out


def _glm_curve(glm: dict, nee, t):
    """Pooled patient-level GLM at the reference patient, averaged over the pooled ICU mix and sites."""
    if not glm or "error" in glm:
        return None
    lps = []
    for s in glm["sites"]:
        w = glm["icu_weights"].get(s, {})
        lp, _ = lp_and_se(glm, design_rows(glm, nee, t, icu_w=w, site=s))
        lps.append(lp)
    return np.mean(lps, axis=0)


def plot_p_vs_nee(packets, sites, glm, cohort, path, title_extra):
    nee = np.linspace(NEE_XLIM_ZOOM[0], NEE_XLIM_ZOOM[1], 160)
    # One panel per time point; a single panel when time is not in the model.
    nrow, ncol = (2, 3) if len(T_POINTS) > 1 else (1, 1)
    figsize = (15, 8) if nrow > 1 else (7.5, 4.6)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, sharey=True, squeeze=False)
    for ax, tt in zip(axes.ravel(), T_POINTS):
        cur = _curves(packets, sites, nee, tt, glm)
        # One curve per site and nothing else: no DL-pooled black line, no CI fill, no
        # dashed pooled-GLM curve, no reference-NEE rule. The pooled estimates are still
        # computed and reported in p_vaso_reference_<cohort>.csv.
        for i, s in enumerate(sites):
            ax.plot(nee, inv_link(cur[s][0]), color=site_color(s, i), linewidth=1.8, label=s)
        ax.set_title(f"t = {tt} h" if HAS_TIME_TERM else "", fontsize=10)
        ax.set_xlim(*NEE_XLIM_ZOOM)
        ax.set_ylim(*P_YLIM_ZOOM)
        ax.set_xlabel("NEE of the previous hour (mcg/kg/min)")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(vasopressin starts in the hour)")
    fig.suptitle(f"P(vasopressin) vs NEE for the reference patient — {_COHORT_LABELS.get(cohort, cohort)}  {title_extra}",
                 fontsize=11, fontweight="bold")
    # Lay the panels out first, reserving a strip at the bottom, then drop the legend into that
    # strip. A figure legend placed before tight_layout is positioned in figure coordinates that
    # tight_layout then ignores, which pushed it on top of the right-hand panels and off the canvas.
    h, l = axes[0, 0].get_legend_handles_labels()
    # The reserved strip is a fraction of figure height, so a short single-panel figure needs a
    # proportionally taller one or the legend title lands on top of the x-axis label.
    fig.tight_layout(rect=(0, 0.06 if nrow > 1 else 0.14, 1, 0.96))
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=min(len(l), 7),
               fontsize=9, frameon=False, title="Site", title_fontsize=9,
               columnspacing=1.8, handlelength=1.6, handletextpad=0.6)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_p_vs_nee_single(packets, sites, glm, cohort, t, path, title_extra):
    """P(vasopressin starts in the hour) vs previous-hour NEE at one time point.

    One curve per site, no pooled/CI/reference overlays, zoomed to NEE_XLIM_ZOOM x
    P_YLIM_ZOOM so the curves are readable rather than squeezed into the bottom of a
    0-1 axis.
    """
    nee = np.linspace(NEE_XLIM_ZOOM[0], NEE_XLIM_ZOOM[1], 160)
    cur = _curves(packets, sites, nee, t, glm)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for i, s in enumerate(sites):
        ax.plot(nee, inv_link(cur[s][0]), color=site_color(s, i), linewidth=2.0, label=s)
    ax.set_xlabel("NEE of the previous hour (mcg/kg/min)", fontsize=11)
    ax.set_ylabel("P(vasopressin starts in the hour)", fontsize=11)
    ax.set_xlim(*NEE_XLIM_ZOOM)
    ax.set_ylim(*P_YLIM_ZOOM)
    ax.set_title(f"P(vasopressin) vs NEE at t = {t} h, reference patient" + chr(10)
                 + f"{_COHORT_LABELS.get(cohort, cohort)}  {title_extra}",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.8)
    ax.legend(fontsize=9, frameon=False, title="Site", title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def plot_p_vs_time(packets, sites, glm, cohort, path, title_extra):
    tg = np.linspace(0, 48, 200)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    cur = _curves(packets, sites, REF_NEE, tg, glm)
    # Site curves only -- see the note in plot_p_vs_nee.
    for i, s in enumerate(sites):
        ax.plot(tg, inv_link(cur[s][0]), color=site_color(s, i), linewidth=1.8, label=s)
    ax.set_xlabel("Hours from NE start")
    ax.set_ylabel("P(vasopressin starts in the hour)")
    ax.set_xlim(0, 48)
    ax.set_ylim(*P_YLIM_ZOOM)
    ax.set_title(f"P(vasopressin) vs time, reference patient at NEE = {REF_NEE} — "
                 f"{_COHORT_LABELS.get(cohort, cohort)}  {title_extra}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9, frameon=False, title="Site", title_fontsize=9,
              loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def p_reference_table(packets, sites, glm) -> pd.DataFrame:
    rows = []
    for tt in T_POINTS:
        cur = _curves(packets, sites, REF_NEE, tt, glm)
        for s in sites:
            lp, se = cur[s]
            rows.append({"who": s, "t_hours": tt, "nee": REF_NEE, "p": float(inv_link(lp[0])),
                         "p_lo": float(inv_link(lp[0] - 1.96 * se[0])), "p_hi": float(inv_link(lp[0] + 1.96 * se[0]))})
        if "__pooled__" in cur:
            mu, _, lo, hi = cur["__pooled__"]
            rows.append({"who": "DL pooled", "t_hours": tt, "nee": REF_NEE, "p": float(inv_link(mu[0])),
                         "p_lo": float(inv_link(lo[0])), "p_hi": float(inv_link(hi[0]))})
        g = _glm_curve(glm, REF_NEE, tt)
        if g is not None:
            rows.append({"who": "Pooled patient-level GLM", "t_hours": tt, "nee": REF_NEE,
                         "p": float(inv_link(g[0])), "p_lo": np.nan, "p_hi": np.nan})
    return pd.DataFrame(rows)


def plot_p_by_icu(packets, sites, cohort, path, title_extra):
    """P(vasopressin) vs NEE at t = 5 h by ICU type — one panel per site (ICU-type effects are
    additive on the complementary log-log scale in the single site GLM)."""
    nee = np.linspace(0, 1.5, 100)
    n = len(sites)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.6 * nrow), sharey=True, squeeze=False)
    cmap = plt.cm.tab10
    for ax, s in zip(axes.ravel(), sites):
        m = packets[s]["per_site_model"]
        types = [m["icu_ref"]] + list(m["icu_categories"]) if m.get("icu_ref") else []
        for i, k in enumerate(types):
            lp, _ = lp_and_se(m, design_rows(m, nee, REF_T, icu_single=k))
            ax.plot(nee, inv_link(lp), color=m05._GROUP_TYPE_COLOR_MAP.get(k, cmap(i % 10)), linewidth=1.6, label=k)
        ax.set_title(s, fontsize=10, color=site_color(s))
        ax.set_xlabel("NEE of the previous hour (mcg/kg/min)")
        ax.set_ylim(*P_YLIM_ZOOM)
        ax.legend(fontsize=6, loc="upper left")
    for ax in axes[:, 0]:
        ax.set_ylabel("P(vasopressin starts in the hour), t = 5 h")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"P(vasopressin) by ICU type — {_COHORT_LABELS.get(cohort, cohort)}  {title_extra}",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# B. Pooled patient-level GLM (UCMC / NU / RUSH) with site fixed effects
# ══════════════════════════════════════════════════════════════════════════════
def load_pooled_data(cohort: str) -> dict:
    frames = {}
    for site in POOLED_GLM_SITES:
        d = DATA_ROOT / f"patient_level_data_{site}"
        cp, fp = d / f"cohort_{cohort}.parquet", d / "features.parquet"
        if not (cp.exists() and fp.exists()):
            print(f"  pooled GLMM: no patient-level data for {site} ({d}) — skipped")
            continue
        try:
            coh, feat = pd.read_parquet(cp), pd.read_parquet(fp)
            feat = feat[feat["stay_id"].isin(set(coh["stay_id"]))].copy()
            # Same main-analysis year window the per-site models used, so the pooled model is
            # fit on exactly the patients the per-site packets describe (m05 re-exports the
            # bounds it read from config/config.py).
            coh, feat, _, _ = m05._yw.filter_cohort_and_features(
                coh, feat, m05.YEAR_MIN, m05.YEAR_MAX, site=f"pooled/{site}"
            )
            if coh.empty:
                print(f"  pooled GLMM: {site}: no patients inside the analysis year window - skipped")
                continue
            ph = m05._prep_person_hours(coh, feat)
        except Exception as exc:       # e.g. a corrupt / half-written parquet: skip the site, keep the rest
            print(f"  pooled GLMM: {site}: patient-level data unreadable ({str(exc)[:90]}) - site skipped; re-run its pipeline")
            continue
        ph["site"] = site
        ph["stay_id"] = site + "_" + ph["stay_id"].astype(str)      # unique across sites
        # Random-effect grouping columns live on the cohort, not the hourly features. Map them
        # on by stay_id and prefix with the site: unit and hospital labels are only unique
        # within a site, so without this two sites' "MICU" would collapse into one level and
        # their between-unit variance would be read as within-unit noise.
        _idx = coh.drop_duplicates("stay_id").set_index("stay_id")
        for _g in m05._glmm_mod.RE_COLS:
            if _g in _idx.columns:
                _v = ph["stay_id"].str.slice(len(site) + 1).map(_idx[_g])
                ph[_g] = np.where(_v.notna(), site + "_" + _v.astype(str), None)
        frames[site] = ph
        print(f"  pooled GLMM: {site}: {ph['stay_id'].nunique():,} patients, {len(ph):,} person-hours")
    return frames


def fit_pooled_glmm(frames: dict, cohort: str, work_dir: Path) -> tuple | None:
    """Pooled cloglog GLMM: health-system fixed effects, random intercepts for hospital and ICU unit.

    There is deliberately no fixed-effects fallback. A GLM here would not be the same model as
    the per-site fits, and silently substituting one would put two different specifications in
    the same table; if glmer cannot fit this, the pooled analysis is skipped and says so.
    """
    if len(frames) < 2:
        print("  pooled GLMM needs >=2 sites with patient-level data — skipped")
        return None
    df = pd.concat(frames.values(), ignore_index=True)
    _re_cols = [g for g in m05._glmm_mod.RE_COLS if g in df.columns]
    df = df[["stay_id", "site", "time_hour", "vaso_on", "nee", "rrt", "device_category", "icu_type"]
            + m05._CONT_COLS + _re_cols].dropna(
            subset=["nee", "rrt", "device_category"] + m05._CONT_COLS).copy()

    df, device_ref, device_merged, dev_cats_fit = m05.stabilize_devices(df)
    n_by = df.groupby("icu_type")["stay_id"].nunique().sort_values(ascending=False)
    eligible = [g for g, n in n_by.items() if n >= m05.MIN_ICU_N_PATIENTS]
    icu_ref = m05._ICU_TYPE_REF if m05._ICU_TYPE_REF in eligible else eligible[0]
    icu_cats = [g for g in eligible if g != icu_ref]

    X, names, means, sds, nee_k, time_k, dev_cats, _, icu_cats = m05._build_design_matrix(
        df, candidate_bin_cols=[], icu_categories=icu_cats, device_categories=dev_cats_fit)
    site_cats = [s for s in frames if s != POOLED_REF_SITE]
    X = np.column_stack([X] + [(df["site"].values == s).astype(float) for s in site_cats])
    names = names + [f"site_{s}" for s in site_cats]
    Y = df["vaso_on"].values.astype(float)
    print(f"  pooled GLMM: {df['stay_id'].nunique():,} patients, {len(df):,} person-hours, {int(Y.sum()):,} vaso-on")
    glmm = m05._glmm_mod.fit_site_glmm(df, X, names, "pooled", work_dir, cohort=cohort)
    if glmm is None:
        print("  pooled GLMM could not be fit — pooled analyses skipped for this cohort/arm. "
              "(No fixed-effects fallback: it would not be the same model as the per-site fits.)")
        return None
    coefs = glmm["coefficients"]
    names = glmm["col_names"]
    for _vc in glmm["variance_components"]:
        print(f"    pooled RE  {_vc['group']:<14} k={_vc['n_levels']:>4}  tau2={_vc['tau2']:.5f}  "
              f"ICC={_vc['icc']:.4f}  MHR={_vc['mhr']:.3f}"
              + ("  [boundary: tau2 at 0]" if _vc.get("boundary") else ""))
    icu_w = {}
    pat = df.drop_duplicates("stay_id")
    for s in frames:
        sub = pat[pat["site"] == s]
        icu_w[s] = {k: float((sub["icu_type"] == k).mean()) for k in icu_cats}
    return {"model": ("Pooled patient-level complementary log-log GLMM, health-system fixed effects, "
                      "random intercepts for hospital and ICU unit (lme4::glmer)"),
            "model_type": "glmm", "cohort": cohort,
            "variance_components": glmm["variance_components"], "glmm_nAGQ": glmm["nAGQ"],
            "glmm_singular": glmm["singular"], "glmm_dropped_terms": glmm["dropped_terms"],
            "glmm_n_rows_dropped": glmm["n_rows_dropped"],
            "link": m05.LINK_NAME, "resid_var": m05.RESID_VAR,
            "sites": list(frames), "ref_site": POOLED_REF_SITE, "n_patients": int(df["stay_id"].nunique()),
            "n_ph_rows": int(len(df)), "n_vaso_on": int(Y.sum()), "means": means, "sds": sds,
            "nee_knots": nee_k.tolist(), "time_knots": time_k.tolist(), "device_categories": dev_cats, "device_ref": device_ref, "device_merged": device_merged,
            "icu_ref": icu_ref, "icu_categories": icu_cats, "icu_weights": icu_w,
            "col_names": names, "coefficients": coefs, "cov": glmm["cov"],
            "converged": True,
            "aic": float(glmm["aic"])}, df


def pooled_site_effects(glm: dict) -> dict:
    """Pooled-GLM site effect = the site fixed-effect coefficients themselves.

    One shared spline and one shared covariate structure are estimated from all the pooled
    person-hours, so each site_<S> coefficient is an average shift relative to the reference
    site over the whole data distribution. That is the quantity to compare across sites, and
    unlike a reference-patient prediction it is not sensitive to where on the NEE / time
    curve it is read. The reference site is 0 by construction.
    """
    ref = glm.get("ref_site")
    names = glm["col_names"]
    beta = np.array([glm["coefficients"][n]["beta"] for n in names], float)
    cov = np.asarray(glm["cov"], float)

    def baseline(site):
        """intercept + site_<S>: that site's baseline on the pooled model's own scale, which
        is what can be shown alongside the federated per-site intercepts."""
        v = np.zeros(len(names))
        v[names.index("intercept")] = 1.0
        key = f"site_{site}"
        if key in names:
            v[names.index(key)] = 1.0
        return float(v @ beta), float(np.sqrt(max(0.0, v @ cov @ v)))

    out = {}
    for s in glm["sites"]:
        c = glm["coefficients"].get(f"site_{s}")
        fe, fe_se = (0.0, 0.0) if c is None else (float(c["beta"]), float(c["se"]))
        b, b_se = baseline(s)
        out[s] = {"cloglog": fe, "se": fe_se, "is_reference": s == ref,
                  "baseline": b, "baseline_se": b_se}
    return out


def pooled_site_variance(glm: dict, glm_eff: dict, n_by_site: dict) -> dict:
    """Between-site variance of the pooled GLM's site fixed effects.

    Reported patient-weighted (the share of the modelled person-hours each site contributes)
    and unweighted, plus the DL tau^2 of the same coefficients. The site FE standard errors
    are far smaller than the federated per-site intercept SEs, because the contrast shares
    one estimated baseline instead of each site carrying the uncertainty of its own nuisance
    parameters -- which is why this estimate resolves a site effect that the federated DL
    cannot.
    """
    sites = [x for x in glm_eff]
    b = np.array([glm_eff[x]["cloglog"] for x in sites], float)
    se = np.array([glm_eff[x]["se"] for x in sites], float)
    w = np.array([float(n_by_site.get(x, 0)) for x in sites], float)
    w = w / w.sum() if w.sum() else np.full(len(b), 1 / max(len(b), 1))
    var_w = float((w * (b - (w * b).sum()) ** 2).sum())
    var_u = float(np.var(b, ddof=1)) if len(b) > 1 else 0.0
    dl = dl_pool(b, np.where(se > 0, se, 1e-6)) if len(b) > 1 else {}
    return {"sites": sites, "site_fe": {x: glm_eff[x]["cloglog"] for x in sites},
            "var_patient_weighted": var_w, "var_unweighted": var_u,
            "dl_tau2": float(dl.get("tau2", 0.0)), "dl_I2": float(dl.get("I2", 0.0)),
            "icc_patient_weighted": var_w / (var_w + _RESID),
            "mhr_patient_weighted": float(np.exp(np.sqrt(2 * var_w) * 0.6745)) if var_w > 0 else 1.0,
            "ref_site": glm.get("ref_site")}


def love_plot(df: pd.DataFrame, cohort: str, path: Path):
    """Standardized mean difference of every model covariate, each site vs the pooled data
    (patient level for static covariates, person-hour level for RRT / device)."""
    sites = list(dict.fromkeys(df["site"]))
    pat = df.groupby("stay_id").first().reset_index()
    rows = []
    labels = {"age": "Age", "p_f_ratio": "P/F ratio", "creatinine": "Creatinine",
              "platelet": "Platelets", "bilirubin": "Bilirubin", "gcs": "GCS",
              "lactate": "Lactate"}
    # Only the covariates this model arm actually fits: the base arm has no lactate column,
    # so asking for one is a KeyError, and plotting a balance bar for a term the model does
    # not contain would be misleading. Anything else missing is a data problem, not an arm
    # difference, so say so rather than dropping it quietly.
    wanted = [c for c in m05._CONT_COLS if c in labels]
    missing = [c for c in wanted if c not in pat.columns]
    if missing:
        print(f"  WARNING: love plot - covariate(s) {missing} are in the {m05.MODEL_ARM} arm's "
              f"model but absent from the pooled frame; omitted from the balance plot.")
    for c in wanted:
        if c not in pat.columns:
            continue
        lab = labels[c]
        pm, ps = pat[c].mean(), pat[c].std() or 1.0
        for s in sites:
            rows.append((lab, s, (pat.loc[pat["site"] == s, c].mean() - pm) / ps))

    def prop_smd(series_all, series_site, lab, s):
        p = float(series_all.mean())
        d = np.sqrt(p * (1 - p)) if 0 < p < 1 else 1.0
        rows.append((lab, s, (float(series_site.mean()) - p) / d))

    for s in sites:
        prop_smd(df["rrt"], df.loc[df["site"] == s, "rrt"], "RRT", s)
    for dev in sorted(df["device_category"].dropna().unique()):
        for s in sites:
            prop_smd(df["device_category"] == dev, df.loc[df["site"] == s, "device_category"] == dev, f"Device: {dev}", s)
    for k in sorted(pat["icu_type"].dropna().unique()):
        for s in sites:
            prop_smd(pat["icu_type"] == k, pat.loc[pat["site"] == s, "icu_type"] == k, f"ICU: {k}", s)
    pl = pd.DataFrame(rows, columns=["covariate", "site", "smd"])
    order = list(dict.fromkeys(pl["covariate"]))
    fig, ax = plt.subplots(figsize=(8, max(5, 0.33 * len(order) + 2)))
    ax.axvspan(-0.1, 0.1, color="#dddddd", alpha=0.4, zorder=0)
    ax.axvline(0, color="black", linewidth=0.9)
    for v in (-0.2, 0.2):
        ax.axvline(v, color="#aaaaaa", linewidth=0.7, linestyle="--")
    for i, s in enumerate(sites):
        sub = pl[pl["site"] == s]
        ax.scatter(sub["smd"], [order.index(c) for c in sub["covariate"]], color=site_color(s, i), s=55,
                   edgecolors="white", linewidths=0.6, label=s, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized mean difference (site vs pooled)")
    ax.set_title(f"Covariate balance across sites — {_COHORT_LABELS.get(cohort, cohort)}", fontsize=10, fontweight="bold")
    ax.legend(title="Site", fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pl.to_csv(path.with_suffix(".csv").with_name(path.stem.replace("love_plot", "love_plot_smd") + ".csv"), index=False)
    print(f"  Saved: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Driver
# ══════════════════════════════════════════════════════════════════════════════
def glmm_variance_table(packets: dict, cohort: str) -> pd.DataFrame:
    """One row per site x grouping factor from the per-site cloglog GLMM in 05.

    The GLMM is the primary model: 05 promotes its fixed effects into `per_site_model`, so the
    curves, intercepts and covariate variance shares elsewhere in this script already come from
    it. These rows are the random-intercept variances themselves, which the fixed-effect
    decomposition cannot express. They measure what between-ICU-unit and between-hospital
    variation is left once case mix and ICU type are in the model, so they sit alongside the
    ICU-type fixed effects rather than replacing them. Sites without the grouping column, or
    with too few levels for the variance to be identifiable, do not appear -- RUSH records no
    location_name, and every site except NU has a single hospital_id, which is why RUSH falls
    back to the fixed-effects GLM (see the model_type line printed by run_cohort).
    """
    rows = []
    for s in sorted(packets):
        g = packets[s].get("per_site_glmm")
        if not g:
            continue
        for v in g.get("variance_components", []):
            rows.append({
                "site": s, "cohort": cohort, "group": v["group"], "n_levels": v["n_levels"],
                "tau2": v["tau2"], "sd": v["sd"], "icc": v["icc"], "mhr": v["mhr"],
                "boundary": v["boundary"], "link": g.get("link"), "nAGQ": g.get("nAGQ"),
                "singular": g.get("singular"), "n_obs": g.get("n_obs"),
                "n_rows_dropped": g.get("n_rows_dropped"),
                "convergence_messages": g.get("convergence_messages"),
            })
    return pd.DataFrame(rows)



def run_cohort(cohort: str, model: str) -> None:
    print("\n" + "=" * 70
          + f"\n08 cross-site analysis - {cohort}  [{_av.describe(WINDOW, model)}]\n"
          + "=" * 70)
    # Variant folders, mirroring the per-site layout: the window tags the cohort directory,
    # the model arm nests under models/<arm>. Filenames inside are unchanged, so the two
    # arms produce directly diffable trees.
    res_dir = _av.model_dir(_av.cross_site_dir(DATA_ROOT, "results", cohort, WINDOW), model)
    plot_dir = _av.model_dir(_av.cross_site_dir(DATA_ROOT, "plots", cohort, WINDOW), model)
    res_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    packets = load_packets(cohort, model)
    print(f"  Federated packets: {sorted(packets)}")

    # Which model each site contributed. 05 promotes the GLMM where both grouping factors are
    # identifiable and falls back to the fixed-effects GLM where they are not, so a run can mix
    # the two; say so out loud rather than letting the figures imply one spec everywhere.
    _mt = {s: (packets[s].get("per_site_model") or {}).get("model_type", "glm (pre-promotion packet)")
           for s in sorted(packets)}
    print("  Primary model per site: " + ", ".join(f"{s}={t}" for s, t in _mt.items()))
    if len(set(_mt.values())) > 1:
        print("    NOTE: sites do not all use the same model -- GLMM sites carry random intercepts "
              "for ICU unit and hospital, GLM sites do not.")

    # Per-site GLMM variance components (ICU unit / hospital random intercepts), if 05 fit them
    gvt = glmm_variance_table(packets, cohort)
    if not gvt.empty:
        gvt.to_csv(res_dir / f"glmm_variance_components_{cohort}.csv", index=False)
        print(f"  Saved: glmm_variance_components_{cohort}.csv")
        for r in gvt.itertuples():
            flag = "  [boundary: tau2 at 0]" if r.boundary else ""
            print(f"    {r.site:18s} {r.group:14s} k={r.n_levels:3d}  tau2={r.tau2:.5f}  "
                  f"ICC={r.icc:.4f}  MHR={r.mhr:.3f}{flag}")
    else:
        print("  No per-site GLMM variance components in these packets "
              "(rerun 05 with R + lme4 available to add them)")
    versions = site_sets(packets) if packets else {}

    # pooled patient-level GLMM (B)
    frames = load_pooled_data(cohort)
    fitted = fit_pooled_glmm(frames, cohort,
                             DATA_ROOT / "glmm_work_pooled" / WINDOW / model)
    glm, pooled_df, glm_eff = None, None, None
    if fitted:
        glm, pooled_df = fitted
        glm_eff = pooled_site_effects(glm)
        (res_dir / f"pooled_glmm_{cohort}.json").write_text(json.dumps(glm, indent=2), encoding="utf-8")
        love_plot(pooled_df, cohort, plot_dir / f"love_plot_{cohort}.png")

    if not versions:
        print("  No federated packets available — federated analyses skipped.")
        return

    for vname, sites in versions.items():
        if not sites:
            print(f"--- version: {vname}: no sites available - skipped")
            continue
        suffix = "" if vname == "clif" else f"_{vname}"
        tag = {"clif": "(CLIF sites)"}.get(vname, "(CLIF + MIMIC-all and MIMIC-anchoryears; MIMIC-all not pooled)")
        print(f"\n--- version: {vname}  sites={sites}")
        eff = site_effects(packets, sites)
        pe = eff[eff["pooled"]]
        dl = dl_pool(pe["cloglog"], pe["se"])
        eff["included_in_dl"] = False
        if dl.get("k"):
            eff.loc[pe.index, "included_in_dl"] = np.asarray(dl["used"], bool)
        eff.to_csv(res_dir / f"site_effects_{cohort}{suffix}.csv", index=False)
        summary = {k: v for k, v in dl.items() if k != "used"}
        (res_dir / f"site_effects_dl_{cohort}{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if dl.get("k"):
            print(f"  Site effect (1) FEDERATED, DL of per-site GLM intercepts: k={dl['k']}  "
                  f"pooled={dl['mu']:.3f}  tau2={dl['tau2']:.4f}  I2={dl['I2']:.0%}  "
                  f"ICC={dl['icc']:.3f}  MHR={dl['mhr']:.2f}  Q={dl['Q']:.2f}")
        plot_site_effects(eff, dl, glm_eff, cohort, plot_dir / f"site_effects_forest_{cohort}{suffix}.png", tag)

        # (2) the pooled patient-level GLM's own site fixed effects, where available
        site_var_pooled = None
        if glm and glm_eff:
            _n = {x: int(packets[x]["per_site_model"]["n_patients"]) for x in glm_eff if x in packets}
            svp = pooled_site_variance(glm, glm_eff, _n)
            site_var_pooled = svp["var_patient_weighted"]
            (res_dir / f"site_variance_pooled_glm_{cohort}{suffix}.json").write_text(
                json.dumps(svp, indent=2), encoding="utf-8")
            print(f"  Site effect (2) POOLED GLM, site fixed effects (ref={svp['ref_site']}): "
                  f"var_patient_weighted={svp['var_patient_weighted']:.4f}  "
                  f"var_unweighted={svp['var_unweighted']:.4f}  DL_tau2={svp['dl_tau2']:.4f}  "
                  f"ICC={svp['icc_patient_weighted']:.3f}  MHR={svp['mhr_patient_weighted']:.2f}")
            print(f"       site FE: " + ", ".join(f"{k}={v:+.3f}" for k, v in svp["site_fe"].items()))

        va = variance_attribution(packets, sites, dl, site_var_pooled=site_var_pooled)
        va.to_csv(res_dir / f"variance_attribution_{cohort}{suffix}.csv", index=False)
        # Main figure: the site term from the pooled patient-level GLM when it is available,
        # since the federated DL cannot resolve a site effect from this few sites.
        if site_var_pooled is not None:
            plot_variance_attribution(
                va, cohort, plot_dir / f"variance_attribution_{cohort}{suffix}.png", tag,
                value_col="pct_pooled_glm_sitevar",
                site_note=f"Site component: pooled patient-level GLM site fixed effects "
                          f"(sigma2 = {site_var_pooled:.4f})")
            # Companion figure using the federated estimate, so both are on record.
            plot_variance_attribution(
                va, cohort, plot_dir / f"variance_attribution_federated_{cohort}{suffix}.png", tag,
                value_col="pct",
                site_note=f"Site component: federated DerSimonian-Laird tau2 of the per-site GLM "
                          f"intercepts (tau2 = {float(dl.get('tau2') or 0.0):.4f})")
        else:
            plot_variance_attribution(
                va, cohort, plot_dir / f"variance_attribution_{cohort}{suffix}.png", tag,
                value_col="pct",
                site_note=f"Site component: federated DerSimonian-Laird tau2 "
                          f"(tau2 = {float(dl.get('tau2') or 0.0):.4f})")

        plot_p_vs_nee(packets, sites, glm, cohort, plot_dir / f"p_vaso_vs_nee_{cohort}{suffix}.png", tag)
        for _t in T_POINTS_SINGLE:
            plot_p_vs_nee_single(packets, sites, glm, cohort, _t,
                                 plot_dir / f"p_vaso_vs_nee_t{_t}_{cohort}{suffix}.png", tag)
        if HAS_TIME_TERM:
            plot_p_vs_time(packets, sites, glm, cohort, plot_dir / f"p_vaso_vs_time_{cohort}{suffix}.png", tag)
        else:
            print("  Skipped: p_vaso_vs_time (hours since NE initiation is not in the model)")
        p_reference_table(packets, sites, glm).to_csv(res_dir / f"p_vaso_reference_{cohort}{suffix}.csv", index=False)
        plot_p_by_icu(packets, sites, cohort, plot_dir / f"p_vaso_by_icu_{cohort}{suffix}.png", tag)

    # one coefficient table across all models (per-site, DL pooled for each version, pooled GLM)
    rows = coefficient_rows(packets, versions, glm)
    if rows:
        ct = pd.DataFrame(rows)
        ct.to_csv(res_dir / f"coefficient_table_all_models_{cohort}.csv", index=False)
        ct["hr_ci"] = ct.apply(lambda r: f"{r['hr']:.2f} ({r['hr_ci_lo']:.2f}, {r['hr_ci_hi']:.2f})", axis=1)
        ct["col"] = np.where(ct["site"] == "pooled", ct["model"], ct["site"])
        wide = ct.pivot_table(index=["term", "label"], columns="col", values="hr_ci", aggfunc="first").reset_index()
        wide.to_csv(res_dir / f"coefficient_table_all_models_{cohort}_wide.csv", index=False)
        print(f"  Saved: coefficient_table_all_models_{cohort}.csv (+ _wide)")
        plot_coefficient_forest(rows, cohort, plot_dir / f"coefficients_forest_{cohort}.png")


def main():
    cohorts = ["sepsis3", "rhee", "rhee_clifpy"] if _args.cohort == "both" else [_args.cohort]
    arms = _av.resolve_model_arms(_args.model)
    failed = []
    for model in arms:
        # Arm A only reads packets, but arm B refits on patient-level data through m05's own
        # design code, so m05 has to be switched to the same specification the packets were
        # fit under -- otherwise the pooled GLM would carry a lactate term the federated
        # sites do not, and the shared coefficient table would compare unlike models.
        m05._set_model_arm(model)
        print("\n" + "#" * 70)
        print(f"# MODEL ARM: {model} ({_av.MODEL_LABEL[model]}) - {_av.MODEL_DESCRIPTION[model]}")
        print(f"# WINDOW:    {WINDOW} ({_av.window_label(WINDOW, m05._cfg)})")
        print("#" * 70)
        for c in cohorts:
            try:
                run_cohort(c, model)
            except Exception:
                import traceback
                print(f"ERROR running {c} [{model}]:")
                traceback.print_exc()
                failed.append(f"{c}/{model}")
    if failed:
        sys.exit(f"08: failed for cohort/arm(s): {failed}")   # non-zero exit so run_coordinating_pipeline notices


if __name__ == "__main__":
    main()
