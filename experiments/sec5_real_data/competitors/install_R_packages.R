# Install the R packages of the competitors at the versions used in the paper, into $R_LIBS_USER.
#   R_LIBS_USER=<dir> Rscript install_R_packages.R
# Paper (Appendix J): R 4.4.0, L0Learn 2.1.0, glmnet 5.0. Also pinned: jsonlite 2.0.0 and the
# compile-time dependencies Rcpp and RcppArmadillo. Matrix (1.7-3 in the paper's runs) is a
# recommended package distributed with R and is not installed here.
lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(lib)) stop("set R_LIBS_USER to a writable library directory")
dir.create(lib, showWarnings = FALSE, recursive = TRUE)
.libPaths(c(lib, .libPaths()))
repos <- "https://cloud.r-project.org"
if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", lib = lib, repos = repos)
pins <- c(Rcpp = "1.1.2", RcppArmadillo = "15.6.0-1", shape = NA, foreach = NA, iterators = NA,
          glmnet = "5.0", L0Learn = "2.1.0", jsonlite = "2.0.0")
for (pkg in names(pins)) {
  v <- pins[[pkg]]
  have <- if (requireNamespace(pkg, quietly = TRUE, lib.loc = lib)) as.character(packageVersion(pkg, lib.loc = lib)) else ""
  if (is.na(v)) { if (!nzchar(have)) install.packages(pkg, lib = lib, repos = repos) }
  else if (have != v) remotes::install_version(pkg, version = v, lib = lib, repos = repos, upgrade = "never")
}
for (pkg in c("glmnet", "L0Learn", "jsonlite")) cat(pkg, as.character(packageVersion(pkg, lib.loc = lib)), "\n")
