# L0Learn and glmnet on one dataset and grid (Section 5 and Appendix J of the paper).
#
# Usage: Rscript baselines.R <dataset> <mode> <G1> <G2> [data_dir] [out_dir]
#   mode L0L1 / L0L2 : L0Learn.fit, algorithm "CD", nGamma = G1, nLambda = G2, maxSuppSize = 500
#   mode L1L2        : glmnet over G1 values of alpha evenly spaced in [0.05, 0.95] (for loop),
#                      nlambda = G2 per alpha, standardize = FALSE, intercept = FALSE
# data_dir defaults to $PARADEAL_DATA (or <repo>/data); out_dir to
# $PARADEAL_RESULTS/competitors (or experiments/sec5_real_data/results/competitors).
# Reads <dataset>_Xtrain_colmajor.f32, <dataset>_ytrain.f32, <dataset>_dims.json written by
# datasets/build_datasets.py.
#
# Versions used in the paper (Appendix J): R 4.4.0, L0Learn 2.1.0, glmnet 5.0; also jsonlite
# 2.0.0 and Matrix 1.7-3 (install with install_R_packages.R). One core: OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1.
#
# Measured here, in R: runtime (elapsed, system.time around the solver calls only) and storage
# (peak resident memory during the solve above what was resident just before it; the kernel's
# peak counter is reset first via /proc/self/clear_refs, Linux only). Accuracy is NOT computed
# here: the coefficients are written out and scored in Python with the same code as every
# other method (score.py).
#
# Everything is converted to ParaDeAl's objective ||y - X b||^2 + l1 ||b||_1 + l2 ||b||_2^2:
#   L0Learn  solves the problem with y scaled to unit norm (X's columns already have unit norm):
#            (1/2)||y/s - X c||^2 + lambda ||c||_0 + gamma pen(c), s = ||y||, b = s c. In the
#            original units that is (1/2)||y - Xb||^2 + s^2 lambda ||b||_0 + gamma s ||b||_1 (L0L1)
#            or + gamma ||b||^2 (L0L2)  ->  l1 = 2 gamma ||y||,  l2 = 2 gamma
#   glmnet   (1/2n)||y - Xb||^2 + lam (alpha ||b||_1 + (1-alpha)/2 ||b||^2), but glmnet (family
#            gaussian) fits y / s_y with s_y = sqrt(mean(y^2)) (no intercept) and reports lam in
#            y's units, exact for the L1 term and off by s_y for the ridge term (checked through
#            stationarity on the returned solutions)
#            ->  l1 = 2 n lam alpha,  l2 = n lam (1 - alpha) / s_y
#
# Outputs (<tag> = <dataset>_<mode>_<G1>x<G2>): <tag>_configs.csv (one row per returned solution:
# id, k, path parameters, l1, l2), <tag>_coef_{ids,idx}.i32 and <tag>_coef_val.f64 (nonzero
# coefficients as (solution id, 0-based column, value) triplets) and <tag>_R.json (runtime, memory,
# versions).

if (nzchar(Sys.getenv("R_LIBS_USER"))) .libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressMessages({ library(Matrix); library(glmnet); library(L0Learn); library(jsonlite) })

args <- commandArgs(TRUE)
ds <- args[1]; mode <- args[2]; G1 <- as.integer(args[3]); G2 <- as.integer(args[4])
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
repo <- normalizePath(file.path(here, "..", "..", ".."))
D <- if (length(args) >= 5) args[5] else Sys.getenv("PARADEAL_DATA", file.path(repo, "data"))
OUT <- if (length(args) >= 6) args[6] else
  file.path(Sys.getenv("PARADEAL_RESULTS", file.path(repo, "experiments", "sec5_real_data", "results")), "competitors")
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
tag <- sprintf("%s_%s_%dx%d", ds, mode, G1, G2)
MAX_SUPP <- 500

status_kb <- function(field) {
  line <- grep(paste0("^", field, ":"), readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", line))
}
reset_peak <- function() cat("5", file = "/proc/self/clear_refs")

dims <- fromJSON(file.path(D, paste0(ds, "_dims.json")))
n <- dims$n; p <- dims$p
con <- file(file.path(D, paste0(ds, "_Xtrain_colmajor.f32")), "rb")
X <- readBin(con, "numeric", n = n * p, size = 4); close(con)
dim(X) <- c(n, p)
con <- file(file.path(D, paste0(ds, "_ytrain.f32")), "rb")
y <- readBin(con, "numeric", n = n, size = 4); close(con)
invisible(gc())

rss_before <- status_kb("VmRSS")
reset_peak()

cfg <- list(); coefs <- list()
if (mode %in% c("L0L1", "L0L2")) {
  tm <- system.time(
    fit <- L0Learn.fit(X, y, loss = "SquaredError", penalty = mode, algorithm = "CD",
                       nGamma = G1, nLambda = G2, maxSuppSize = MAX_SUPP, intercept = FALSE)
  )
  peak <- status_kb("VmHWM")
  id <- 0
  for (g in seq_along(fit$gamma)) {
    B <- fit$beta[[g]]
    for (j in seq_len(ncol(B))) {
      id <- id + 1
      b <- B[, j]; nz <- which(b != 0)
      cfg[[id]] <- data.frame(id = id, k = length(nz), gamma = fit$gamma[g],
                              lambda0 = fit$lambda[[g]][j],
                              l1 = if (mode == "L0L1") 2 * fit$gamma[g] * sqrt(sum(y^2)) else 0,
                              l2 = if (mode == "L0L2") 2 * fit$gamma[g] else 0)
      if (length(nz)) coefs[[id]] <- data.frame(id = id, j = nz - 1L, v = b[nz])
    }
  }
} else if (mode == "L1L2") {
  alphas <- seq(0.05, 0.95, length.out = G1)
  fits <- vector("list", G1)
  tm <- system.time(
    for (a in seq_len(G1))
      fits[[a]] <- glmnet(X, y, family = "gaussian", alpha = alphas[a], nlambda = G2,
                          standardize = FALSE, intercept = FALSE)
  )
  peak <- status_kb("VmHWM")
  id <- 0
  for (a in seq_len(G1)) {
    f <- fits[[a]]
    for (j in seq_along(f$lambda)) {
      id <- id + 1
      b <- f$beta[, j]; nz <- which(b != 0)
      cfg[[id]] <- data.frame(id = id, k = length(nz), alpha = alphas[a], lambda = f$lambda[j],
                              l1 = 2 * n * f$lambda[j] * alphas[a],
                              l2 = n * f$lambda[j] * (1 - alphas[a]) / sqrt(mean(y^2)))
      if (length(nz)) coefs[[id]] <- data.frame(id = id, j = nz - 1L, v = b[nz])
    }
  }
} else stop("mode must be L0L1, L0L2 or L1L2")

cfg <- do.call(rbind, cfg)
co <- do.call(rbind, coefs[!vapply(coefs, is.null, TRUE)])
write.csv(cfg, file.path(OUT, paste0(tag, "_configs.csv")), row.names = FALSE)
con <- file(file.path(OUT, paste0(tag, "_coef_ids.i32")), "wb"); writeBin(as.integer(co$id), con, size = 4); close(con)
con <- file(file.path(OUT, paste0(tag, "_coef_idx.i32")), "wb"); writeBin(as.integer(co$j), con, size = 4); close(con)
con <- file(file.path(OUT, paste0(tag, "_coef_val.f64")), "wb"); writeBin(as.numeric(co$v), con, size = 8); close(con)

res <- list(dataset = ds, mode = mode, G1 = G1, G2 = G2,
            method = if (mode == "L1L2") "glmnet" else "L0Learn", algorithm = "CD",
            cpu = tryCatch(system("lscpu | grep 'Model name' | sed 's/.*: *//'", intern = TRUE), error = function(e) NA),
            n = n, p = p, n_configs = nrow(cfg),
            runtime_s = unname(tm["elapsed"]), cpu_s = unname(tm["user.self"] + tm["sys.self"]),
            peak_extra_mb = (peak - rss_before) / 1024, peak_rss_mb = peak / 1024,
            data_resident_mb = rss_before / 1024,
            host = Sys.info()[["nodename"]], R = R.version.string,
            glmnet = as.character(packageVersion("glmnet")),
            L0Learn = as.character(packageVersion("L0Learn")))
write(toJSON(res, auto_unbox = TRUE, pretty = TRUE), file.path(OUT, paste0(tag, "_R.json")))
cat(toJSON(res, auto_unbox = TRUE), "\n")
