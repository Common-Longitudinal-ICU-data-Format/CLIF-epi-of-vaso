#!/usr/bin/env Rscript
# fit_glmer.R  [called by code/glmm_cloglog.py -- not run by hand]
#
# Fits the site model as a complementary log-log GLMM with random intercepts for ICU unit
# (location_name) and hospital (hospital_id), using lme4::glmer.
#
# Why R: statsmodels has no usable binomial GLMM for this model. BinomialBayesMixedGLM.fit_vb
# is hardcoded to logit and returns a diagonal-only covariance; .fit_map keeps any link and
# returns a full covariance but maximises the JOINT posterior over (fixed effects, variance
# components, random effects) without integrating the random effects out, which is degenerate
# for variance components -- it drives log(sd) to exactly -(number of levels), the analytic
# maximum of f(v) = k_vc*v - 0.5*v^2/vcp_p^2. lme4 maximises the marginal likelihood, so the
# variance components are identified.
#
# The fixed-effect design matrix is built in Python by _build_design_matrix() and passed in as
# columns v0..vN, so the GLMM cannot drift from the GLM spec (same z-scoring, same spline
# basis, same dummy coding, same reference levels, same ICU-type absorption). R supplies only
# the random-effects machinery.
#
# Usage: Rscript fit_glmer.R <site> <dir> [nAGQ]
#   reads  <dir>/glmer_data_<site>.csv, <dir>/glmer_terms_<site>.csv
#   writes <dir>/glmer_result_<site>.json
# nAGQ = 1 (default) is the Laplace approximation; 0 is the faster penalized-IRLS
# approximation, which understates variance components. lme4 cannot do nAGQ > 1 with more
# than one grouping factor.

suppressMessages({ ok <- requireNamespace("lme4", quietly = TRUE) })
a <- commandArgs(TRUE)
site <- a[1]; dir <- a[2]
nagq <- if (length(a) >= 3) as.integer(a[3]) else 1L
out_path <- file.path(dir, paste0("glmer_result_", site, ".json"))

# Minimal hand-rolled JSON writer, so jsonlite is not a hard requirement.
to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.list(x)) {
    if (!is.null(names(x)) && all(names(x) != "")) {
      parts <- vapply(names(x), function(k) paste0("\"", k, "\": ", to_json(x[[k]])), character(1))
      return(paste0("{", paste(parts, collapse = ", "), "}"))
    }
    return(paste0("[", paste(vapply(x, to_json, character(1)), collapse = ", "), "]"))
  }
  if (is.character(x)) {
    v <- gsub("\\\\", "\\\\\\\\", x); v <- gsub("\"", "\\\\\"", v)
    if (length(x) == 0) return("[]")
    # NOTE: scalars stay scalars here; vector fields are forced to arrays via as.list()
    # at the call site, so a single variance component is not emitted as a bare string.
    if (length(x) == 1) return(paste0("\"", v, "\""))
    return(paste0("[", paste0("\"", v, "\"", collapse = ", "), "]"))
  }
  if (is.logical(x)) {
    v <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
    if (length(x) == 1) return(v)
    return(paste0("[", paste(v, collapse = ", "), "]"))
  }
  if (length(x) == 0) return("[]")
  v <- ifelse(is.finite(x), format(x, digits = 15, scientific = TRUE), "null")
  if (length(x) == 1) return(v)
  paste0("[", paste(v, collapse = ", "), "]")
}
fail <- function(msg) {
  writeLines(to_json(list(ok = FALSE, error = msg, site = site)), out_path)
  cat("  [glmer]", msg, "\n"); quit(status = 0)
}
if (!ok) fail("lme4 not installed in this R library")
suppressMessages(library(lme4))

d <- read.csv(file.path(dir, paste0("glmer_data_", site, ".csv")), stringsAsFactors = FALSE,
              na.strings = c("", "NA", "None"))
tm <- read.csv(file.path(dir, paste0("glmer_terms_", site, ".csv")), stringsAsFactors = FALSE)
fe <- tm$safe

# A grouping factor earns a variance component only with enough observed levels; with fewer
# the variance is not identifiable (a single hospital has no between-hospital variance).
MIN_LEVELS <- 5
re <- c(); re_groups <- c(); re_nlevels <- c()
# Report the factors we skip, with their level counts, so Python can tell the two reasons apart.
# A factor observed at exactly ONE level has no between-group variance BY CONSTRUCTION (a
# single-hospital health system). That is a structural zero and belongs in the variance
# decomposition as 0. A factor whose column is absent is merely unmeasured and must stay out of
# it. Collapsing the two into "no bar" makes a pooled average over the sites that happen to
# record the factor look like an average over all of them.
skip_groups <- c(); skip_nlevels <- c()
for (g in c("location_name", "hospital_id")) {
  if (!(g %in% names(d))) {
    skip_groups <- c(skip_groups, g); skip_nlevels <- c(skip_nlevels, -1L)   # -1 = column absent
    cat(sprintf("  [glmer] %s: column not present -> unmeasured, skipped\n", g))
    next
  }
  d[[g]] <- as.factor(d[[g]])
  k <- nlevels(droplevels(d[[g]][!is.na(d[[g]])]))
  if (k >= MIN_LEVELS) {
    re <- c(re, sprintf("(1|%s)", g)); re_groups <- c(re_groups, g); re_nlevels <- c(re_nlevels, k)
  } else {
    skip_groups <- c(skip_groups, g); skip_nlevels <- c(skip_nlevels, k)
  }
  cat(sprintf("  [glmer] %s: %d levels%s\n", g, k,
              if (k >= MIN_LEVELS) " -> random intercept" else " -> not identifiable, skipped"))
}
if (!length(re)) fail("no grouping factor has enough levels for a variance component")

# Rows missing a modelled grouping level cannot contribute; drop them and say so.
n0 <- nrow(d)
keep <- rep(TRUE, n0)
for (g in re_groups) keep <- keep & !is.na(d[[g]])
d <- d[keep, ]
cat(sprintf("  [glmer] rows: %d of %d used (%d dropped for a missing grouping level)\n",
            nrow(d), n0, n0 - nrow(d)))

# Dropping those rows can leave a dummy constant; lme4 would drop it silently as rank
# deficient, which would make the fixed-effect set differ from the GLM without a record.
# The intercept column is all 1s and so is constant BY DESIGN -- it must never be caught
# by this check, or the random intercepts absorb the whole baseline hazard (observed: tau2
# jumped to 34.2 with MHR 265 at MIMIC-anchoryears before this exemption was added).
icept <- tm$safe[tm$term == "intercept"]
cand <- setdiff(fe, icept)
dead <- cand[vapply(cand, function(c) length(unique(d[[c]])) < 2, logical(1))]
if (length(dead)) {
  cat("  [glmer] constant after row drop, excluded:",
      paste(tm$term[match(dead, tm$safe)], collapse = ", "), "\n")
  fe <- setdiff(fe, dead)
}

form <- as.formula(paste("y ~ 0 +", paste(fe, collapse = " + "), "+", paste(re, collapse = " + ")))
t0 <- Sys.time()
m <- tryCatch(
  glmer(form, data = d, family = binomial(link = "cloglog"), nAGQ = nagq,
        control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))),
  error = function(e) { fail(paste("glmer failed:", conditionMessage(e))) })
secs <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

vc <- as.data.frame(VarCorr(m))
vc <- vc[is.na(vc$var2), ]                       # intercept variances only
cf <- as.data.frame(coef(summary(m)))
terms_out <- tm$term[match(rownames(cf), tm$safe)]
msgs <- m@optinfo$conv$lme4$messages

# ---- Per-level conditional modes (BLUPs), for the caterpillar plots ---------
# ranef() gives each ICU unit's / hospital's SHRUNKEN deviation from the fixed-effect
# intercept, and condVar=TRUE attaches that level's conditional variance. These are what a
# caterpillar plot draws. glmer already computes them while fitting -- without this block
# they are simply discarded when R exits, which is why the pipeline could report tau^2 but
# never each group's own position. For an intercept-only random effect postVar is a 1x1xN
# array per group, so the extra cost is negligible even at 89 units.
#
# Wrapped in tryCatch on purpose: a condVar failure must never throw away an expensive fit.
# On failure random_effects is null and every existing consumer of this JSON is unaffected.
re_out <- tryCatch({
  rf <- ranef(m, condVar = TRUE)
  o <- list()
  for (g in names(rf)) {
    v   <- rf[[g]]
    nm  <- rownames(v)
    pv  <- attr(v, "postVar")
    sdv <- if (is.null(pv)) rep(NA_real_, length(nm)) else sqrt(as.numeric(pv[1, 1, ]))
    cnt <- as.integer(table(d[[g]])[nm]); cnt[is.na(cnt)] <- 0L
    o[[g]] <- list(levels = as.list(as.character(nm)),
                   b      = as.list(as.numeric(v[[1]])),
                   se     = as.list(as.numeric(sdv)),
                   n_obs  = as.list(cnt))
    cat(sprintf("  [glmer]   ranef[%s]: %d levels, b in [%+.3f, %+.3f]
",
                g, length(nm), min(v[[1]]), max(v[[1]])))
  }
  o
}, error = function(e) {
  cat("  [glmer] ranef/condVar failed:", conditionMessage(e),
      "-- variance components still reported
"); NULL
})

res <- list(
  ok = TRUE, site = site, link = "cloglog", nAGQ = nagq, fit_seconds = secs,
  n_obs = nobs(m), n_rows_dropped = n0 - nrow(d),
  singular = isSingular(m),
  convergence_messages = if (is.null(msgs)) "none" else paste(msgs, collapse = " | "),
  aic = as.numeric(AIC(m)), loglik = as.numeric(logLik(m)),
  terms = as.list(terms_out), beta = as.list(cf[, 1]), se = as.list(cf[, 2]),
  dropped_terms = if (length(dead)) tm$term[match(dead, tm$safe)] else character(0),
  vc_groups = as.list(as.character(vc$grp)), vc_tau2 = as.list(as.numeric(vc$vcov)), vc_sd = as.list(as.numeric(vc$sdcor)),
  vc_nlevels = as.list(re_nlevels[match(as.character(vc$grp), re_groups)]),
  skipped_groups = as.list(as.character(skip_groups)),
  skipped_nlevels = as.list(as.integer(skip_nlevels)),
  # full fixed-effect covariance, row-major, so downstream delta-method SEs are possible
  cov = as.numeric(t(as.matrix(vcov(m)))),
  # Per-level BLUPs + conditional SDs, keyed by grouping factor; null if condVar failed.
  random_effects = re_out
)
writeLines(to_json(res), out_path)

RESID <- pi^2 / 6                                 # cloglog latent residual variance
cat(sprintf("  [glmer] fit %.1fs  nAGQ=%d  singular=%s  conv=%s\n",
            secs, nagq, isSingular(m), res$convergence_messages))
for (i in seq_len(nrow(vc))) {
  t2 <- vc$vcov[i]
  cat(sprintf("  [glmer]   tau2[%s]=%.5f  ICC=%.4f  MHR=%.3f  (%d levels)\n",
              vc$grp[i], t2, t2 / (t2 + RESID), exp(sqrt(2 * t2) * qnorm(0.75)),
              # [[ ]] not [ ]: vc_nlevels is built with as.list(), so [i] is a length-1 LIST
              # and sprintf's %d rejects it ("unsupported type"), halting the script after the
              # JSON is written -- which made this summary never print and hid any later error.
              as.integer(res$vc_nlevels[[i]])))
}
