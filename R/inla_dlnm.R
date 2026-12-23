#!/usr/bin/env Rscript
# OPTIONAL Bayesian hierarchical DLNM with R-INLA (skipped cleanly when INLA is unavailable).
# Usage (called by `heatmort dlnm --stage inla`): Rscript R/inla_dlnm.R <workdir>, workdir holding input.csv.gz
# (same columns as dlnm_two_stage.R) and spec.json. Model, all provinces jointly:
#   deaths ~ NegBin(mu);  log mu = a_p + s_p(time) + dow + holiday + sum_k (beta_k + b_pk) * CB_k
#   CB = province-specific cross-basis (percentile knots, as the two-stage model), so beta_k is the pooled
#   curve on the percentile scale and b_pk ~ N(0, tau_k) are province deviations (hierarchical shrinkage,
#   the Bayesian analogue of the BLUPs). s_p(time): province-specific RW2 on weekly index.
# Writes inla_blup.csv (posterior mean of the reduced province coefficients) and inla_meta.json.
args <- commandArgs(trailingOnly = TRUE); wd <- args[1]
if (!requireNamespace("INLA", quietly = TRUE)) { cat("[SKIP] INLA not installed\n"); quit(status = 0) }
suppressPackageStartupMessages({library(INLA); library(dlnm); library(splines); library(jsonlite)})
spec <- fromJSON(file.path(wd, "spec.json"))
dat <- read.csv(gzfile(file.path(wd, "input.csv.gz"))); dat$date <- as.Date(dat$date)
L <- spec$lag_max; lk <- logknots(L, spec$lag_nk)
parts <- list(); cbinfo <- list()
for (p in sort(unique(dat$prov))) {
  g <- dat[dat$prov == p, ]; g <- g[order(g$date), ]
  xr <- g$tmean[g$use == 1 & !is.na(g$deaths)]
  av <- list(fun = "ns", knots = quantile(xr, spec$knots_pct / 100, names = FALSE), Boundary.knots = range(xr))
  cb <- crossbasis(g$tmean, lag = L, argvar = av, arglag = list(knots = lk))
  colnames(cb) <- paste0("cb", seq_len(ncol(cb)))
  g <- cbind(g, as.data.frame(unclass(cb)))
  g$wk <- as.integer((g$time - min(g$time)) %/% 7) + 1
  parts[[as.character(p)]] <- g[g$use == 1 & complete.cases(unclass(cb)) & !is.na(g$deaths), ]
  cbinfo[[as.character(p)]] <- list(cb = cb)
}
d <- do.call(rbind, parts); d$pid <- as.integer(factor(d$prov)); np <- max(d$pid)
K <- sum(grepl("^cb", names(d)))
fx <- paste0("cb", 1:K)
for (k in 1:K) { d[[paste0("r", k)]] <- d$pid }
re <- paste(sprintf('f(r%d, cb%d, model = "iid", hyper = list(prec = list(prior = "pc.prec", param = c(0.5, 0.01))))', 1:K, 1:K), collapse = " + ")
form <- as.formula(paste("deaths ~ -1 + factor(pid) + factor(dow) + holiday +", paste(fx, collapse = " + "), "+", re,
                         '+ f(wk, model = "rw2", replicate = pid, scale.model = TRUE, hyper = list(prec = list(prior = "pc.prec", param = c(1, 0.01))))'))
d$deaths <- round(d$deaths)
fit <- try(inla(form, family = "nbinomial", data = d, control.compute = list(config = FALSE), num.threads = as.character(spec$threads)), silent = TRUE)
if (inherits(fit, "try-error")) { cat("[SKIP] INLA fit failed:", as.character(fit), "\n"); quit(status = 0) }
beta <- fit$summary.fixed[fx, "mean"]
rows <- list()
for (p in names(parts)) {
  i <- which(sort(unique(d$prov)) == as.numeric(p))
  b <- beta + sapply(1:K, function(k) fit$summary.random[[paste0("r", k)]]$mean[i])
  cb <- cbinfo[[p]]$cb
  red <- crossreduce(cb, coef = setNames(b, colnames(cb)), vcov = diag(1e-6, K), model.link = "log", cen = 20)
  rows[[p]] <- data.frame(prov = as.numeric(p), red = paste(coef(red), collapse = ";"))
}
write.csv(do.call(rbind, rows), file.path(wd, "inla_blup.csv"), row.names = FALSE)
write(toJSON(list(engine = "inla", n_prov = np, waic = fit$waic$waic), auto_unbox = TRUE), file.path(wd, "inla_meta.json"))
cat("[R] INLA done\n")
