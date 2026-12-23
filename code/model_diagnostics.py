"""
model_diagnostics.py

Importable diagnostics module for the mixed-effects / binomial-GLM models
used in this project (the site model uses a complementary log-log link; pass its
latent residual variance via resid_var so ICC / MHR are on the right scale).  Call run_model_diagnostics() on any fitted
statsmodels GLM / BinomialBayesMixedGLM result, together with the design
matrix X and response y, to get a full diagnostics bundle written to disk.

Also exposes:
  covariate_balance_smd(df, group_col, cont_cols, bin_cols)
  love_plot(smd_series, ax, threshold)
  compute_vif(X_df)
  leave_one_cluster_out(fit_fn, df, cluster_col, target_coef)
  random_effects_summary(tau2_dict, resid_var)
  missing_data_summary(df, covariate_cols)
  write_diagnostics_markdown(results_dict, out_path)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Covariate balance
# ─────────────────────────────────────────────────────────────────────────────

def covariate_balance_smd(
    df: pd.DataFrame,
    group_col: str,
    cont_cols: list[str],
    bin_cols: list[str],
    group_labels: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """
    Compute standardised mean differences (SMD) for each covariate between
    two groups.  Returns a DataFrame with columns:
      variable, mean_g0, mean_g1, sd_pooled, smd, imbalanced
    where |SMD| > 0.1 flags imbalance.
    """
    groups = df[group_col].dropna().unique()
    if len(groups) != 2:
        raise ValueError(f"covariate_balance_smd requires exactly 2 groups; got {groups}")
    g0, g1 = groups[0], groups[1]
    if group_labels:
        g0_lbl, g1_lbl = group_labels
    else:
        g0_lbl, g1_lbl = str(g0), str(g1)

    rows = []
    for col in cont_cols:
        if col not in df.columns:
            continue
        a = df.loc[df[group_col] == g0, col].dropna()
        b = df.loc[df[group_col] == g1, col].dropna()
        pooled_sd = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
        smd = (a.mean() - b.mean()) / pooled_sd if pooled_sd > 0 else np.nan
        rows.append({
            "variable": col, "type": "continuous",
            f"mean_{g0_lbl}": a.mean(), f"mean_{g1_lbl}": b.mean(),
            "sd_pooled": pooled_sd, "smd": smd,
            "imbalanced": abs(smd) > 0.1 if not np.isnan(smd) else False,
        })
    for col in bin_cols:
        if col not in df.columns:
            continue
        p0 = df.loc[df[group_col] == g0, col].mean()
        p1 = df.loc[df[group_col] == g1, col].mean()
        denom = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / 2)
        smd = (p0 - p1) / denom if denom > 0 else np.nan
        rows.append({
            "variable": col, "type": "binary",
            f"mean_{g0_lbl}": p0, f"mean_{g1_lbl}": p1,
            "sd_pooled": denom, "smd": smd,
            "imbalanced": abs(smd) > 0.1 if not np.isnan(smd) else False,
        })
    return pd.DataFrame(rows)


def love_plot(
    smd_df: pd.DataFrame,
    ax: plt.Axes | None = None,
    threshold: float = 0.1,
    title: str = "Covariate Balance (Love Plot)",
) -> plt.Figure:
    """
    Draw a love plot from a DataFrame with 'variable' and 'smd' columns.
    Returns the Figure.
    """
    df = smd_df.dropna(subset=["smd"]).copy()
    df = df.sort_values("smd", key=abs, ascending=True)

    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, max(4, len(df) * 0.35)))

    colors = ["#d62728" if abs(s) > threshold else "#1f77b4"
              for s in df["smd"]]
    ax.barh(df["variable"], df["smd"], color=colors, edgecolor="none", height=0.6)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.axvline( threshold, color="grey", linewidth=0.8, linestyle="--", label=f"|SMD|={threshold}")
    ax.axvline(-threshold, color="grey", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Standardised Mean Difference (SMD)", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return fig or ax.get_figure()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  VIF (collinearity)
# ─────────────────────────────────────────────────────────────────────────────

def compute_vif(X_df: pd.DataFrame) -> pd.DataFrame:
    """
    Variance inflation factors for fixed-effect columns.
    Requires statsmodels. Drops constant column if present.
    Returns DataFrame with columns: variable, vif.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X = X_df.copy()
    # Drop constant column (all identical values)
    const_cols = [c for c in X.columns if X[c].nunique() <= 1]
    X = X.drop(columns=const_cols)

    rows = []
    for i, col in enumerate(X.columns):
        try:
            vif = variance_inflation_factor(X.values.astype(float), i)
        except Exception:
            vif = np.nan
        rows.append({"variable": col, "vif": vif})
    return pd.DataFrame(rows).sort_values("vif", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Residual diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def residual_plots(
    fitted_values: np.ndarray,
    residuals: np.ndarray,
    title_prefix: str = "Model",
    out_path: Path | None = None,
) -> plt.Figure:
    """
    Residuals vs. fitted + Q-Q plot for the Pearson residuals.
    Returns the Figure; saves to out_path if given.
    """
    fig = plt.figure(figsize=(11, 4.5))
    gs = gridspec.GridSpec(1, 2, figure=fig)

    # Residuals vs fitted
    ax1 = fig.add_subplot(gs[0])
    ax1.scatter(fitted_values, residuals, alpha=0.25, s=8, color="#4e79a7", rasterized=True)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xlabel("Fitted values (predicted probability)", fontsize=10)
    ax1.set_ylabel("Pearson residual", fontsize=10)
    ax1.set_title(f"{title_prefix}: Residuals vs Fitted", fontsize=11)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Q-Q plot of residuals
    ax2 = fig.add_subplot(gs[1])
    scipy_stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.set_title(f"{title_prefix}: Q-Q Plot (Pearson Residuals)", fontsize=11)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Leave-one-cluster-out sensitivity
# ─────────────────────────────────────────────────────────────────────────────

def leave_one_cluster_out(
    fit_fn: Callable[[pd.DataFrame], dict],
    df: pd.DataFrame,
    cluster_col: str,
    target_coef: str,
) -> pd.DataFrame:
    """
    Fit the model leaving one cluster (site/ICU/hospital) out at a time.
    fit_fn(df_subset) → dict with at least {target_coef: float, f"{target_coef}_se": float}.
    Returns a DataFrame with cluster, coef, se, coef_lo, coef_hi.
    """
    clusters = sorted(df[cluster_col].dropna().unique())
    if len(clusters) < 2:
        raise ValueError(f"Need at least 2 clusters; got {len(clusters)}")

    rows = []
    for leave_out in clusters:
        sub = df[df[cluster_col] != leave_out].copy()
        try:
            result = fit_fn(sub)
            coef = result.get(target_coef, np.nan)
            se   = result.get(f"{target_coef}_se", np.nan)
        except Exception as exc:
            coef, se = np.nan, np.nan
            print(f"    [LOCO] Leave out {leave_out}: error — {exc}")
        rows.append({
            "left_out_cluster": leave_out,
            "coef": coef,
            "se":   se,
            "coef_lo": coef - 1.96 * se if not np.isnan(se) else np.nan,
            "coef_hi": coef + 1.96 * se if not np.isnan(se) else np.nan,
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Random-effects / variance components summary
# ─────────────────────────────────────────────────────────────────────────────

def random_effects_summary(tau2_dict: dict, resid_var: float | None = None) -> dict:
    """
    Given a dict of variance components {name: tau2_value, ...},
    compute ICC and the median ratio for each, and flag near-zero variances.

    resid_var is the latent-scale residual variance of the link the model was fit
    with: pi^2/6 for complementary log-log (standard Gumbel) — in which case the
    median ratio is a median HAZARD ratio — or pi^2/3 for logit (the default kept
    for backwards compatibility), where it is a median odds ratio.
    Returns a summary dict.
    """
    resid = float(np.pi ** 2 / 3) if resid_var is None else float(resid_var)
    total_structural = sum(v for v in tau2_dict.values() if not np.isnan(v))
    total_variance   = total_structural + resid

    summary = {}
    for name, tau2 in tau2_dict.items():
        if np.isnan(tau2):
            summary[name] = {"tau2": np.nan, "icc": np.nan, "median_ratio": np.nan, "near_zero": False}
            continue
        icc = tau2 / (tau2 + resid)
        median_ratio = float(np.exp(np.sqrt(2 * tau2) * 0.6745))
        near_zero = tau2 < 1e-4
        summary[name] = {
            "tau2": float(tau2), "icc": float(icc), "median_ratio": median_ratio,
            "pct_total_variance": float(100 * tau2 / total_variance) if total_variance > 0 else np.nan,
            "near_zero": near_zero,
        }
    summary["_latent_residual_variance"] = resid
    summary["_total_variance"] = float(total_variance)
    summary["_pct_unexplained"] = float(100 * resid / total_variance) if total_variance > 0 else np.nan
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Missing-data summary
# ─────────────────────────────────────────────────────────────────────────────

def missing_data_summary(df: pd.DataFrame, covariate_cols: list[str]) -> pd.DataFrame:
    """
    For each covariate column, report n_total, n_missing, pct_missing.
    """
    rows = []
    n = len(df)
    for col in covariate_cols:
        if col not in df.columns:
            rows.append({"variable": col, "n_total": n, "n_missing": n, "pct_missing": 100.0,
                         "note": "column absent"})
            continue
        n_miss = df[col].isna().sum()
        rows.append({
            "variable": col, "n_total": n, "n_missing": int(n_miss),
            "pct_missing": float(100 * n_miss / n) if n > 0 else np.nan,
            "note": "",
        })
    return pd.DataFrame(rows).sort_values("pct_missing", ascending=False)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Cluster/level counts
# ─────────────────────────────────────────────────────────────────────────────

def cluster_counts(df: pd.DataFrame, cluster_cols: list[str]) -> pd.DataFrame:
    """
    For each cluster column, report number of clusters and obs per cluster (mean, min, max).
    """
    rows = []
    for col in cluster_cols:
        if col not in df.columns:
            continue
        grp = df.groupby(col).size()
        rows.append({
            "level": col,
            "n_clusters": len(grp),
            "obs_per_cluster_mean": float(grp.mean()),
            "obs_per_cluster_min":  int(grp.min()),
            "obs_per_cluster_max":  int(grp.max()),
            "total_obs": len(df),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Convergence check (statsmodels result)
# ─────────────────────────────────────────────────────────────────────────────

def check_convergence(sm_result) -> dict:
    """
    Extract convergence and singularity information from a statsmodels result.
    Returns dict with: converged, n_iterations, warnings_found, singular.
    """
    converged = getattr(sm_result, "converged", None)
    mle_retvals = getattr(sm_result, "mle_retvals", {}) or {}
    n_iter = mle_retvals.get("iterations", getattr(sm_result, "n_iter", None))
    # Detect convergence warnings in the model
    warnings_found = []
    for attr in ["warnings", "convergence_warnings"]:
        w = getattr(sm_result, attr, None)
        if w:
            warnings_found.extend(w if isinstance(w, list) else [str(w)])
    # Singular covariance: judged on the CORRELATION scale (scale-free). A raw-scale eigenvalue
    # threshold false-alarms on columns like hours^3 whose coefficients are legitimately tiny-variance.
    # Singular = condition number of the coefficient correlation matrix above 1e10 (or any non-PSD
    # eigenvalue), i.e. a genuinely redundant column such as duplicated spline knots. Spline terms are
    # routinely correlated at |r| > 0.99 (condition ~1e8), which is collinearity, not singularity.
    singular = False
    cond = None
    try:
        cov = sm_result.cov_params()
        cov = np.asarray(cov.values if hasattr(cov, "values") else cov, dtype=float)
        sd = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
        corr = cov / np.outer(sd, sd)
        eig = np.linalg.eigvalsh(corr)
        cond = float(eig.max() / eig.min()) if eig.min() > 0 else float("inf")
        singular = bool(eig.min() <= 0 or cond > 1e10)
    except Exception:
        singular = None
    return {
        "converged": converged,
        "n_iterations": n_iter,
        "warnings": warnings_found,
        "singular_covariance": singular,
        "corr_condition_number": cond,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Markdown summary writer
# ─────────────────────────────────────────────────────────────────────────────

def write_diagnostics_markdown(results: dict, out_path: Path) -> None:
    """
    Write a short markdown summary of which diagnostic checks passed or failed.
    results is the dict returned by run_model_diagnostics().
    """
    lines = [
        f"# Model Diagnostics: {results.get('model_name', 'unnamed')}",
        f"**Script**: `{results.get('script', 'unknown')}`",
        f"**Cohort**: {results.get('cohort', '—')}  **Site**: {results.get('site', '—')}",
        f"**N obs**: {results.get('n_obs', '—')}  **N clusters**: {results.get('n_clusters', '—')}",
        "",
        "## Convergence",
    ]
    conv = results.get("convergence", {})
    converged = conv.get("converged")
    status = "✅ PASS" if converged else ("❌ FAIL" if converged is False else "⚠️ UNKNOWN")
    lines.append(f"- Converged: **{converged}** → {status}")
    if conv.get("n_iterations"):
        lines.append(f"- Iterations: {conv['n_iterations']}")
    if conv.get("warnings"):
        for w in conv["warnings"]:
            lines.append(f"- ⚠️ Warning: {w}")
    sing = conv.get("singular_covariance")
    lines.append(f"- Singular covariance matrix: **{sing}**"
                 + (" → ❌ FAIL" if sing else " → ✅ PASS"))

    lines += ["", "## Covariate Balance"]
    smd_df = results.get("covariate_balance")
    if smd_df is not None and not smd_df.empty:
        n_imbal = smd_df["imbalanced"].sum() if "imbalanced" in smd_df.columns else 0
        lines.append(f"- Imbalanced covariates (|SMD| > 0.1): **{n_imbal}**"
                     + (" → ❌ FLAG" if n_imbal > 0 else " → ✅ PASS"))
        if n_imbal > 0:
            bad = smd_df[smd_df["imbalanced"]]["variable"].tolist()
            lines.append(f"  - {', '.join(bad)}")
    else:
        lines.append("- Balance table not available")

    lines += ["", "## Missing Data"]
    miss_df = results.get("missing_data")
    if miss_df is not None and not miss_df.empty:
        n_high = (miss_df["pct_missing"] > 10).sum() if "pct_missing" in miss_df.columns else 0
        lines.append(f"- Covariates with >10% missing: **{n_high}**"
                     + (" → ⚠️ FLAG" if n_high > 0 else " → ✅ PASS"))
        if n_high > 0:
            hi_miss = miss_df[miss_df["pct_missing"] > 10][["variable", "pct_missing"]]
            for _, row in hi_miss.iterrows():
                lines.append(f"  - {row['variable']}: {row['pct_missing']:.1f}% missing")
    else:
        lines.append("- Missing data summary not available")

    lines += ["", "## Collinearity (VIF)"]
    vif_df = results.get("vif")
    if vif_df is not None and not vif_df.empty:
        n_high_vif = (vif_df["vif"] > 10).sum()
        lines.append(f"- Variables with VIF > 10: **{n_high_vif}**"
                     + (" → ⚠️ FLAG" if n_high_vif > 0 else " → ✅ PASS"))
        if n_high_vif > 0:
            bad_vif = vif_df[vif_df["vif"] > 10][["variable", "vif"]]
            for _, r in bad_vif.iterrows():
                lines.append(f"  - {r['variable']}: VIF={r['vif']:.1f}")
    else:
        lines.append("- VIF not computed")

    lines += ["", "## Random-Effects Structure"]
    re = results.get("random_effects")
    if re:
        for name, vals in re.items():
            if name.startswith("_"):
                continue
            if isinstance(vals, dict):
                near = vals.get("near_zero", False)
                flag = " → ⚠️ near-zero variance" if near else ""
                lines.append(
                    f"- **{name}**: τ²={vals.get('tau2', np.nan):.4f}, "
                    f"ICC={vals.get('icc', np.nan):.3f}, "
                    f"median ratio={vals.get('median_ratio', np.nan):.3f}{flag}"
                )
    else:
        lines.append("- Random-effects summary not available")

    lines += ["", "## Leave-One-Cluster-Out Sensitivity"]
    loco = results.get("loco")
    if loco is not None and not loco.empty and "coef" in loco.columns:
        coefs = loco["coef"].dropna()
        if not coefs.empty:
            lines.append(f"- Range of leave-one-out coefficient: "
                         f"{coefs.min():.4f} to {coefs.max():.4f}")
            lines.append(f"- Main estimate: {results.get('main_coef', '—')}")
    else:
        lines.append("- LOCO sensitivity not computed")

    lines += ["", "---", f"*Generated by model_diagnostics.py*"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Diagnostics summary → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 10.  Top-level entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_model_diagnostics(
    sm_result,
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    script: str,
    out_dir: Path,
    cohort: str = "—",
    site: str = "—",
    group_col: str | None = None,
    cont_cols: list[str] | None = None,
    bin_cols: list[str] | None = None,
    cluster_col: str | None = None,
    tau2_dict: dict | None = None,
    resid_var: float | None = None,
    fit_fn: Callable | None = None,
    target_coef: str | None = None,
    main_coef_override: float | None = None,
) -> dict:
    """
    Run all diagnostics on a fitted statsmodels model result.

    Parameters
    ----------
    sm_result   : statsmodels GLM / Logit / GEE result object
    X           : design matrix (pd.DataFrame)
    y           : response vector (pd.Series, 0/1)
    model_name  : short label, e.g. "site_cloglog_vaso_start"
    script      : source script filename
    out_dir     : directory to write diagnostics files
    cohort      : cohort label (sepsis3 / rhee_clifpy)
    site        : site name
    group_col   : column in X+y DataFrame used to split groups for balance
    cont_cols   : list of continuous covariate names for balance
    bin_cols    : list of binary covariate names for balance
    cluster_col : column for leave-one-out clustering
    tau2_dict   : dict of {name: tau2} variance components from DL pooling
    resid_var   : latent residual variance of the fitted link (pi^2/6 cloglog, pi^2/3 logit)
    fit_fn      : callable(df_subset) → dict — for LOCO sensitivity
    target_coef : main coefficient of interest label for LOCO

    Returns dict with all diagnostics results.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{model_name}_{cohort}_{site}"

    results: dict = {
        "model_name": model_name, "script": script,
        "cohort": cohort, "site": site,
        "n_obs": len(y), "n_clusters": None,
    }

    # -- Convergence --
    print(f"  [{model_name}] Checking convergence...")
    results["convergence"] = check_convergence(sm_result)
    if results["convergence"]["converged"] is False:
        print(f"    ❌ Model did NOT converge!")
    elif results["convergence"]["singular_covariance"]:
        print(f"    ⚠️  Singular covariance matrix detected.")

    # -- Residuals --
    print(f"  [{model_name}] Residual diagnostics...")
    try:
        mu = sm_result.fittedvalues
        resid = sm_result.resid_pearson
        fig_resid = residual_plots(
            fitted_values=np.asarray(mu),
            residuals=np.asarray(resid),
            title_prefix=model_name,
            out_path=out_dir / f"residuals_{prefix}.png",
        )
        plt.close(fig_resid)
        results["residual_plot"] = str(out_dir / f"residuals_{prefix}.png")
    except Exception as exc:
        print(f"    [WARN] Residual diagnostics failed: {exc}")
        results["residual_plot"] = None

    # -- Covariate balance --
    results["covariate_balance"] = None
    if group_col and (cont_cols or bin_cols):
        print(f"  [{model_name}] Covariate balance (SMD)...")
        df_bal = X.copy()
        df_bal["_response"] = y.values
        try:
            smd_df = covariate_balance_smd(
                df_bal, group_col,
                cont_cols or [], bin_cols or [],
            )
            smd_df.to_csv(out_dir / f"smd_{prefix}.csv", index=False)
            results["covariate_balance"] = smd_df

            fig_love, ax_love = plt.subplots(figsize=(7, max(4, len(smd_df) * 0.35)))
            love_plot(smd_df, ax=ax_love, title=f"Love Plot — {model_name}")
            fig_love.tight_layout()
            fig_love.savefig(out_dir / f"love_plot_{prefix}.png", dpi=150, bbox_inches="tight")
            plt.close(fig_love)
        except Exception as exc:
            print(f"    [WARN] Balance failed: {exc}")

    # -- VIF --
    print(f"  [{model_name}] VIF (collinearity)...")
    try:
        vif_df = compute_vif(X)
        vif_df.to_csv(out_dir / f"vif_{prefix}.csv", index=False)
        results["vif"] = vif_df
        high_vif = vif_df[vif_df["vif"] > 10]
        if not high_vif.empty:
            print(f"    ⚠️  High VIF (>10): {high_vif['variable'].tolist()}")
    except Exception as exc:
        print(f"    [WARN] VIF failed: {exc}")
        results["vif"] = None

    # -- Missing data --
    print(f"  [{model_name}] Missing data summary...")
    miss_df = missing_data_summary(X, list(X.columns))
    miss_df.to_csv(out_dir / f"missing_{prefix}.csv", index=False)
    results["missing_data"] = miss_df

    # -- Cluster counts --
    if cluster_col and cluster_col in X.columns:
        counts_df = cluster_counts(X, [cluster_col])
        results["n_clusters"] = int(counts_df.iloc[0]["n_clusters"]) if not counts_df.empty else None
        counts_df.to_csv(out_dir / f"cluster_counts_{prefix}.csv", index=False)
        results["cluster_counts"] = counts_df

    # -- Random-effects structure --
    results["random_effects"] = None
    if tau2_dict:
        print(f"  [{model_name}] Random-effects variance components...")
        re_summary = random_effects_summary(tau2_dict, resid_var)
        results["random_effects"] = re_summary
        with open(out_dir / f"random_effects_{prefix}.json", "w") as fh:
            json.dump(re_summary, fh, indent=2, default=str)

    # -- LOCO sensitivity --
    results["loco"] = None
    results["main_coef"] = None
    if fit_fn and cluster_col and target_coef:
        print(f"  [{model_name}] Leave-one-cluster-out sensitivity ('{target_coef}')...")
        df_full = X.copy()
        df_full["_y"] = y.values
        try:
            # Main estimate — use override if provided (avoids re-fitting on transformed X)
            if main_coef_override is not None:
                results["main_coef"] = float(main_coef_override)
            else:
                main_res = fit_fn(df_full)
                results["main_coef"] = main_res.get(target_coef, np.nan)

            loco_df = leave_one_cluster_out(fit_fn, df_full, cluster_col, target_coef)
            loco_df.to_csv(out_dir / f"loco_{prefix}.csv", index=False)
            results["loco"] = loco_df

            # Forest-style LOCO plot
            fig_loco, ax_loco = plt.subplots(figsize=(6, max(3, len(loco_df) * 0.4)))
            coefs = loco_df["coef"].values
            labels = loco_df["left_out_cluster"].astype(str).values
            yerr_lo = (loco_df["coef"] - loco_df["coef_lo"]).values
            yerr_hi = (loco_df["coef_hi"] - loco_df["coef"]).values
            ax_loco.barh(labels, coefs, xerr=[yerr_lo, yerr_hi],
                         color="#4e79a7", alpha=0.7, capsize=3, height=0.5)
            if results["main_coef"] is not None:
                ax_loco.axvline(results["main_coef"], color="red", linewidth=1.5,
                                linestyle="--", label=f"Full model: {results['main_coef']:.3f}")
            ax_loco.axvline(0, color="black", linewidth=0.8)
            ax_loco.set_xlabel(f"Coefficient: {target_coef}", fontsize=10)
            ax_loco.set_title(f"Leave-One-Cluster-Out: {model_name}", fontsize=11)
            ax_loco.legend(fontsize=8)
            ax_loco.spines["top"].set_visible(False)
            ax_loco.spines["right"].set_visible(False)
            fig_loco.tight_layout()
            fig_loco.savefig(out_dir / f"loco_{prefix}.png", dpi=150, bbox_inches="tight")
            plt.close(fig_loco)
        except Exception as exc:
            print(f"    [WARN] LOCO failed: {exc}")

    # -- Markdown summary --
    write_diagnostics_markdown(
        results,
        out_dir / f"diagnostics_summary_{prefix}.md",
    )

    return results
