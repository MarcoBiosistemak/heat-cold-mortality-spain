#!/usr/bin/env Rscript
# Two-stage DLNM — the REFERENCE implementation (dlnm 2.4.7 + mixmeta 1.2.2, R 4.2.1).
# Called by `heatmort dlnm --engine r` with one argument: a working directory containing
#   input.csv.gz  prov,date,deaths,tmean,dow,holiday,time,year,use,covid,share80 (one subgroup)
#   spec.json     model settings (same keys as configs/default.yaml -> dlnm)
# Writes blup.csv, curves.csv, daily.csv.gz, totals.csv, meta.json in the same directory.
# Same specification as heatmort/models/dlnm.py (Python mirror):
#   stage 1: quasipoisson(deaths ~ crossbasis(tmean; ns knots P10/75/90; lag 0-21 ns logknots(21,3))
#            + ns(time, 8 df/yr) + dow + holiday), reduced to the overall cumulative association;
#   stage 2: mixmeta(coef ~ tmean_avg + tmean_iqr, REML) -> BLUPs; MMT in P1-P99;
#   forward attributable deaths (attrdl dir="forw"), Monte Carlo CIs from the BLUP vcov, drawn jointly across
#   provinces through the shared meta-regression coefficients.
suppressPackageStartupMessages({
  library(dlnm); library(mixmeta); library(splines); library(jsonlite); library(MASS)
})
args <- commandArgs(trailingOnly = TRUE)
wd <- args[1]
spec <- fromJSON(file.path(wd, "spec.json"))
set.seed(as.integer(spec$seed) %% 100000)
dat <- read.csv(gzfile(file.path(wd, "input.csv.gz")))
dat$date <- as.Date(dat$date)
L <- as.integer(spec$lag_max)
lagknots <- logknots(L, as.integer(spec$lag_nk))
provs <- sort(unique(dat$prov))
nsim <- as.integer(spec$n_sim)
cat(sprintf("[R] dlnm %s mixmeta %s | subgroup %s | %d provinces\n", packageVersion("dlnm"),
            packageVersion("mixmeta"), spec$subgroup, length(provs)))

complete_days <- function(g) {
  full <- data.frame(date = seq(min(g$date), max(g$date), by = "day"))
  g <- merge(full, g, by = "date", all.x = TRUE)
  g$use[is.na(g$use)] <- 0
  g$prov <- g$prov[!is.na(g$prov)][1]
  g$time <- as.numeric(g$date - as.Date("2015-01-01"))
  g$year <- as.integer(format(g$date, "%Y"))
  g$dow <- (as.POSIXlt(g$date)$wday + 6) %% 7      # Monday = 0, as pandas
  g$holiday[is.na(g$holiday)] <- 0
  g
}

# ------------------------------------------------------------------------------ stage 1
s1 <- list()
for (p in provs) {
  g <- complete_days(dat[dat$prov == p, ])
  rows <- g$use == 1 & !is.na(g$deaths)
  xr <- g$tmean[rows & !is.na(g$tmean)]
  if (sum(rows) < 200) next
  argvar <- list(fun = "ns", knots = quantile(xr, spec$knots_pct / 100, names = FALSE), Boundary.knots = range(xr))
  cb <- crossbasis(g$tmean, lag = L, argvar = argvar, arglag = list(knots = lagknots))
  rows <- rows & complete.cases(cb)
  nyears <- length(unique(g$year[rows]))
  tb <- ns(g$time[rows], df = round(spec$df_time_per_year * nyears))
  tbasis <- predict(tb, g$time)
  extra <- NULL
  if (identical(spec$covid_mode, "model") && any(g$covid[rows] == 1, na.rm = TRUE)) {
    cv <- rows & g$covid == 1
    tcv <- ns(g$time[cv], df = 16 * length(unique(g$year[cv])))
    extra <- predict(tcv, g$time) * ifelse(is.na(g$covid), 0, g$covid)
  }
  dowf <- factor(g$dow, levels = 0:6)
  fit <- if (is.null(extra)) glm(g$deaths ~ cb + tbasis + dowf + g$holiday, family = quasipoisson, subset = rows) else
    glm(g$deaths ~ cb + tbasis + extra + dowf + g$holiday, family = quasipoisson, subset = rows)
  red <- crossreduce(cb, fit, cen = mean(xr))
  s1[[as.character(p)]] <- list(prov = p, coef = coef(red), vcov = vcov(red), argvar = argvar, xr = xr, g = g,
                                rows = rows, phi = summary(fit)$dispersion, n = sum(rows),
                                avg = mean(xr), iqr = IQR(xr), conv = fit$converged,
                                pcts = quantile(xr, (0:100) / 100, names = FALSE))
}
m <- length(s1)
k <- length(s1[[1]]$coef)
Y <- t(sapply(s1, `[[`, "coef"))
S <- t(sapply(s1, function(z) z$vcov[lower.tri(z$vcov, diag = TRUE)]))
avg <- sapply(s1, `[[`, "avg"); iqr <- sapply(s1, `[[`, "iqr")
share80 <- sapply(s1, function(z) mean(z$g$share80[z$rows], na.rm = TRUE))
preds <- unlist(spec$meta_predictors)
q <- 1 + length(preds)
use_pred <- length(preds) > 0 && m > 2 * q + 1
method <- if (m < 3) "fixed" else "reml"
bscov <- if (m < 2 * k + 2) "diag" else "unstr"
md <- data.frame(tmean_avg = avg, tmean_iqr = iqr, share80 = share80)
fit_mm <- function(form, ...) if (method == "fixed") mixmeta(form, S = S, method = "fixed", ...) else
  mixmeta(form, S = S, method = method, bscov = bscov, ...)
if (use_pred) {
  mv <- fit_mm(as.formula(paste("Y ~", paste(preds, collapse = " + "))), data = md)
} else {
  mv <- fit_mm(Y ~ 1)
}
qt <- qtest(mv)
bl <- blup(mv, vcov = TRUE)
wald <- list()
if (use_pred) for (pr in preds) {
  idx <- grep(paste0("\\.", pr, "$"), names(coef(mv)))
  b <- coef(mv)[idx]; V <- vcov(mv)[idx, idx]
  w <- as.numeric(t(b) %*% solve(V) %*% b)
  wald[[pr]] <- list(stat = w, df = length(idx), p = pchisq(w, length(idx), lower.tail = FALSE))
}
meta <- list(m = m, method = method, struct = bscov, predictors = if (use_pred) preds else list(),
             Q = qt$Q[[1]], Q_df = qt$df[[1]], Q_p = qt$pvalue[[1]],
             I2 = max(0, (qt$Q[[1]] - qt$df[[1]]) / qt$Q[[1]]), wald = wald,
             psi = if (!is.null(mv$Psi)) unname(mv$Psi) else matrix(0, k, k), converged = isTRUE(mv$converged),
             subgroup = spec$subgroup, engine = "r")
write(toJSON(meta, auto_unbox = TRUE, digits = NA), file.path(wd, "meta.json"))

# ------------------------------------------------------------------------------ MMT, curves, attribution
fwd_mean <- function(y, L) {
  n <- length(y); out <- rep(NA_real_, n)
  for (t in seq_len(n)) { v <- y[t:min(n, t + L)]; if (any(!is.na(v))) out[t] <- mean(v, na.rm = TRUE) }
  out
}
period_masks <- function(dates) {
  y <- as.integer(format(dates, "%Y")); mo <- as.integer(format(dates, "%m")); ym <- format(dates, "%Y-%m")
  out <- list(all = rep(TRUE, length(dates)))
  for (yy in sort(unique(y))) { out[[as.character(yy)]] <- y == yy; out[[paste0(yy, "-JJAS")]] <- y == yy & mo %in% 6:9 }
  wy <- ifelse(mo == 12, y + 1, y)
  for (yy in sort(unique(wy))) out[[paste0(yy, "-DJFM")]] <- wy == yy & mo %in% c(12, 1, 2, 3)
  for (z in sort(unique(ym))) out[[paste0("m", z)]] <- ym == z
  out
}
# joint draws. blup_i depends on the pooled meta-regression coefficients beta through
# A_i = (I - Psi Sigma_i^-1) X_i, so draw_i = blup_i + A_i z + e_i with z ~ N(0, V_beta) COMMON to all provinces
# and e_i ~ N(0, Vblup_i - A_i V_beta A_i'): national / regional sums get the correlation that independent draws
# ignored (their 95% CIs covered the truth only 59-74% of the time in the known-truth simulation).
joint <- !isFALSE(spec$joint_draws)
nsj <- max(nsim, 500)
Vb <- vcov(mv); Psi <- if (!is.null(mv$Psi)) mv$Psi else matrix(0, k, k)
Zc <- if (joint) mvrnorm(nsj, rep(0, length(coef(mv))), Vb) else NULL
psd <- function(C) { C <- (C + t(C)) / 2; e <- eigen(C, symmetric = TRUE); e$vectors %*% diag(pmax(e$values, 0), nrow(C)) %*% t(e$vectors) }
# design row of province i, built from the coefficient NAMES: mixmeta orders them predictor-major
# ("b1.(Intercept)", "b2.(Intercept)", ..., "b1.tmean_avg", ...), not outcome-major (earlier code assumed
# outcome-major and made the shared term ~100x too large on the real data; with no predictors both orders coincide)
cn <- names(coef(mv))
has_dot <- grepl(".", cn, fixed = TRUE)                 # intercept-only fits name them "b1", "b2", ...
c_out <- sub("\\..*$", "", cn); c_pred <- ifelse(has_dot, sub("^[^.]*\\.", "", cn), "(Intercept)")
y_names <- colnames(Y); if (is.null(y_names)) y_names <- paste0("b", seq_len(k))
X_row <- function(i) {
  xi <- c("(Intercept)" = 1)
  if (use_pred) xi <- c(xi, setNames(as.numeric(md[i, preds]), preds))
  Xi <- matrix(0, k, length(cn))
  Xi[cbind(match(c_out, y_names), seq_along(cn))] <- xi[c_pred]
  Xi
}
loading_i <- function(i) {
  Si <- matrix(0, k, k); Si[lower.tri(Si, diag = TRUE)] <- S[i, ]; Si <- Si + t(Si) - diag(diag(Si))
  (diag(k) - Psi %*% solve(Si + Psi)) %*% X_row(i)
}
# guard: X_i beta must be province i's fitted mean, else the coefficient order is wrong -> stop, never silently widen
for (i in seq_len(m)) {
  fx <- as.vector(X_row(i) %*% coef(mv)); fm <- as.vector(fitted(mv)[i, ])
  if (!isTRUE(max(abs(fx - fm)) <= 1e-6 * (1 + max(abs(fm))))) stop("joint draws: design rows do not reproduce mixmeta's fitted values")
}
blup_rows <- list(); curves <- list(); dailies <- list(); tot_rows <- list()
nat <- list(); natpt <- list(); natd <- list()
xp <- as.numeric(spec$extreme_pct)
for (i in seq_len(m)) {
  z <- s1[[i]]
  b <- bl[[i]]$blup; V <- bl[[i]]$vcov
  grid <- seq(z$pcts[spec$mmt_range_pct[1] + 1], z$pcts[spec$mmt_range_pct[2] + 1], length.out = 400)
  bg <- do.call(onebasis, c(list(x = grid), z$argvar))
  mmt <- grid[which.min(bg %*% b)]
  if (joint) {
    A <- loading_i(i)
    sims <- matrix(b, nsj, k, byrow = TRUE) + Zc %*% t(A) + mvrnorm(nsj, rep(0, k), psd(V - A %*% Vb %*% t(A)))
  } else sims <- mvrnorm(nsj, b, V)
  mmts <- grid[apply(bg %*% t(sims), 2, which.min)]
  mmt1 <- grid[which.min(bg %*% z$coef)]
  blup_rows[[i]] <- data.frame(prov = z$prov, mmt = mmt, mmt_lo = quantile(mmts, .025), mmt_hi = quantile(mmts, .975),
                               mmt_pct = sum(z$pcts <= mmt) - 1, mmt_stage1 = mmt1, tmean_avg = z$avg, tmean_iqr = z$iqr,
                               phi = z$phi, n = z$n, converged = z$conv,
                               blup = paste(b, collapse = ";"), blup_vcov = paste(as.vector(V), collapse = ";"),
                               red_coef = paste(z$coef, collapse = ";"), red_vcov = paste(as.vector(z$vcov), collapse = ";"),
                               knots = paste(z$argvar$knots, collapse = ";"), boundary = paste(z$argvar$Boundary.knots, collapse = ";"),
                               pcts = paste(z$pcts, collapse = ";"))
  cg <- sort(unique(c(z$pcts, seq(z$pcts[1], z$pcts[101], length.out = 60))))
  bc <- do.call(onebasis, c(list(x = cg), z$argvar))
  bm <- do.call(onebasis, c(list(x = mmt), z$argvar))
  Bc <- sweep(unclass(bc), 2, unclass(bm))
  lp <- Bc %*% b; se <- sqrt(rowSums((Bc %*% V) * Bc))
  bm1 <- do.call(onebasis, c(list(x = mmt1), z$argvar))
  lp1 <- sweep(unclass(bc), 2, unclass(bm1)) %*% z$coef
  curves[[i]] <- data.frame(prov = z$prov, temp = cg, pct = approx(z$pcts, 0:100, cg, rule = 2)$y,
                            rr = exp(lp), rr_lo = exp(lp - 1.96 * se), rr_hi = exp(lp + 1.96 * se), rr_stage1 = exp(lp1))
  g <- z$g
  x <- g$tmean
  yuse <- ifelse(g$use == 1, g$deaths, NA)
  fwd <- fwd_mean(yuse, L)
  bx <- sweep(unclass(do.call(onebasis, c(list(x = x), z$argvar))), 2, unclass(bm))
  lpx <- as.vector(bx %*% b)
  af <- 1 - exp(-lpx); an <- af * fwd
  use <- g$use == 1 & !is.na(an)
  xs <- x[use]; heat <- xs > mmt
  lohi <- quantile(xs, xp / 100, names = FALSE)
  Sd <- sims[seq_len(nsim), , drop = FALSE]
  if (isTRUE(spec$mmt_uncertainty)) {
    # each draw centred at its own minimum, so the CIs carry the uncertainty of the optimum and of the split
    mj <- mmts[seq_len(nsim)]
    bxa <- unclass(do.call(onebasis, c(list(x = xs), z$argvar)))
    cj <- rowSums(unclass(do.call(onebasis, c(list(x = mj), z$argvar))) * Sd)
    ansim <- (1 - exp(-(sweep(bxa %*% t(Sd), 2, cj)))) * fwd[use]          # days x sims
    Hm <- outer(xs, mj, ">")
  } else {
    ansim <- (1 - exp(-(bx[use, , drop = FALSE] %*% t(Sd)))) * fwd[use]   # days x sims
    Hm <- matrix(heat, length(xs), nsim)
  }
  d <- data.frame(prov = z$prov, date = g$date[use], tmean = xs, deaths = g$deaths[use], rr = exp(lpx[use]),
                  af = af[use], an = an[use], an_heat = ifelse(heat, an[use], 0), an_cold = ifelse(!heat, an[use], 0),
                  an_xheat = ifelse(xs > lohi[2], an[use], 0), an_xcold = ifelse(xs < lohi[1], an[use], 0))
  dailies[[i]] <- d
  comps <- list(heat = heat, cold = !heat, xheat = xs > lohi[2], xcold = xs < lohi[1], total = rep(TRUE, length(xs)))
  pm <- period_masks(d$date)
  for (per in names(pm)) {
    dd <- sum(d$deaths[pm[[per]]], na.rm = TRUE)
    natd[[per]] <- (if (is.null(natd[[per]])) 0 else natd[[per]]) + dd
    for (cp in names(comps)) {
      mm <- pm[[per]] & comps[[cp]]
      sv <- if (cp == "heat") colSums(ansim * (pm[[per]] & Hm), na.rm = TRUE) else
        if (cp == "cold") colSums(ansim * (pm[[per]] & !Hm), na.rm = TRUE) else colSums(ansim[mm, , drop = FALSE], na.rm = TRUE)
      pt <- sum(d$an[mm], na.rm = TRUE)
      key <- paste(per, cp, sep = "|")
      nat[[key]] <- (if (is.null(nat[[key]])) 0 else nat[[key]]) + sv
      natpt[[key]] <- (if (is.null(natpt[[key]])) 0 else natpt[[key]]) + pt
      ci <- quantile(sv, c(.025, .975), names = FALSE)
      tot_rows[[length(tot_rows) + 1]] <- data.frame(prov = as.character(z$prov), period = per, component = cp, an = pt,
                                                     an_lo = ci[1], an_hi = ci[2], deaths = dd)
    }
  }
}
for (key in names(nat)) {
  pc <- strsplit(key, "\\|")[[1]]
  ci <- quantile(nat[[key]], c(.025, .975), names = FALSE)
  tot_rows[[length(tot_rows) + 1]] <- data.frame(prov = "ES", period = pc[1], component = pc[2], an = natpt[[key]],
                                                 an_lo = ci[1], an_hi = ci[2], deaths = natd[[pc[1]]])
}
tot <- do.call(rbind, tot_rows)
tot$af <- tot$an / tot$deaths; tot$af_lo <- tot$an_lo / tot$deaths; tot$af_hi <- tot$an_hi / tot$deaths
write.csv(do.call(rbind, blup_rows), file.path(wd, "blup.csv"), row.names = FALSE)
write.csv(do.call(rbind, curves), file.path(wd, "curves.csv"), row.names = FALSE)
dd <- do.call(rbind, dailies); dd$date <- format(dd$date, "%Y-%m-%d")
write.csv(dd, gzfile(file.path(wd, "daily.csv.gz")), row.names = FALSE)
write.csv(tot, file.path(wd, "totals.csv"), row.names = FALSE)
cat(sprintf("[R] done: %d provinces, method %s/%s\n", m, method, bscov))
