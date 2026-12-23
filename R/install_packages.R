#!/usr/bin/env Rscript
# Install the R packages heatmort needs into R_LIBS_USER, with versions matched to the R version:
#   R >= 4.4 (Hyperion, R/4.4.1-gfbf-2023a): dlnm 2.4.10 (current CRAN)     R < 4.4 (Atlas, R 4.2.1): dlnm 2.4.7
#   Rscript R/install_packages.R            core: tsModel, dlnm, mixmeta 1.2.2, jsonlite
#   Rscript R/install_packages.R --inla     also try R-INLA (optional; skipped cleanly if it fails)
# Order of attempts per package: already installed -> CRAN archive tarball (exact version) -> current CRAN ->
# GitHub CRAN mirror tag (git clone + R CMD INSTALL). dlnm >= 2.4.8 requires R >= 4.4, hence the pin.
lib <- Sys.getenv("R_LIBS_USER"); if (lib == "") stop("set R_LIBS_USER (e.g. /scratch/$USER/R_libs)")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(lib, .libPaths()))
repos <- "https://cloud.r-project.org"
# Dependencies that some R modules lack (Hyperion's R/4.4.1-gfbf-2023a ships without the "recommended" packages:
# dlnm needs mgcv and nlme, which need Matrix and lattice; MASS is used for the Monte Carlo CIs). Current CRAN
# versions, installed only when missing, BEFORE the pinned packages (installed from tarballs without resolution).
deps <- c("lattice", "nlme", "Matrix", "mgcv", "MASS")
miss <- deps[!vapply(deps, requireNamespace, logical(1), quietly = TRUE)]
if (length(miss)) { cat("[INFO] installing missing R dependencies:", miss, "\n"); install.packages(miss, repos = repos, lib = lib) }
for (p in deps) cat(sprintf("[%s] %s\n", if (requireNamespace(p, quietly = TRUE)) "OK" else "FAIL", p))
dlnm_pin <- if (getRversion() >= "4.4.0") "2.4.10" else "2.4.7"
pins <- list(tsModel = "0.6-2", dlnm = dlnm_pin, mixmeta = "1.2.2", jsonlite = "1.8.8")
have <- function(p, v = NULL) {
  ok <- requireNamespace(p, quietly = TRUE)
  if (ok && !is.null(v)) ok <- packageVersion(p) == package_version(v) || p == "jsonlite"
  ok
}
for (p in names(pins)) {
  v <- pins[[p]]
  if (have(p, v)) { cat(sprintf("[OK] %s %s already installed\n", p, packageVersion(p))); next }
  urls <- c(sprintf("%s/src/contrib/Archive/%s/%s_%s.tar.gz", repos, p, p, v), sprintf("%s/src/contrib/%s_%s.tar.gz", repos, p, v))
  done <- FALSE
  for (u in urls) {
    tf <- tempfile(fileext = ".tar.gz")
    if (!inherits(try(download.file(u, tf, quiet = TRUE), silent = TRUE), "try-error")) {
      r <- try(install.packages(tf, repos = NULL, type = "source", lib = lib), silent = TRUE)
      if (have(p)) { done <- TRUE; break }
    }
  }
  if (!done) {
    td <- tempfile(); ok <- system(sprintf("git clone -q --depth 1 --branch %s https://github.com/cran/%s %s", v, p, td)) == 0
    if (ok) system(sprintf("R CMD INSTALL -l %s %s", lib, td))
    done <- have(p)
  }
  if (!done && p == "jsonlite") { install.packages("jsonlite", repos = repos, lib = lib); done <- have(p) }
  cat(sprintf("[%s] %s %s\n", if (done) "OK" else "FAIL", p, if (done) as.character(packageVersion(p)) else v))
}
if ("--inla" %in% commandArgs(trailingOnly = TRUE)) {
  # R-INLA binaries need glibc >= 2.28 (fine on Hyperion's Rocky 8; on CentOS 7 they may fail -> INLA is skipped).
  r <- try(install.packages("INLA", repos = c(getOption("repos"), INLA = "https://inla.r-inla-download.org/R/stable"),
                            dep = TRUE, lib = lib), silent = TRUE)
  ok <- requireNamespace("INLA", quietly = TRUE) &&
    !inherits(try(INLA::inla(y ~ 1, data = data.frame(y = rpois(20, 3)), family = "poisson"), silent = TRUE), "try-error")
  cat(sprintf("[%s] INLA (optional)\n", if (ok) "OK" else "SKIP"))
}
suppressPackageStartupMessages({library(dlnm); library(mixmeta)})
cat(sprintf("[DONE] R %s | dlnm %s | mixmeta %s\n", getRversion(), packageVersion("dlnm"), packageVersion("mixmeta")))
