# Reference imputations from R Amelia for hansard_sec.robustness.amelia_check.
# Usage: Rscript amelia_check.R <in.csv> <out.csv> <m> <lags> <leads> <polytime> <empri> <seed>
# <in.csv> has a column t (period) and one column per group series, NA where missing.
suppressPackageStartupMessages(library(Amelia))
a <- commandArgs(trailingOnly = TRUE)
d <- read.csv(a[1])
groups <- setdiff(names(d), "t")
lags <- if (as.integer(a[4]) > 0) groups else NULL
leads <- if (as.integer(a[5]) > 0) groups else NULL
set.seed(as.integer(a[8]))
fit <- amelia(d, m = as.integer(a[3]), ts = "t", polytime = as.integer(a[6]),
              lags = lags, leads = leads, empri = as.numeric(a[7]), p2s = 0)
if (fit$code != 1) stop(paste("Amelia returned code", fit$code, fit$message))
out <- do.call(rbind, lapply(seq_along(fit$imputations), function(i) cbind(imp = i, fit$imputations[[i]])))
write.csv(out, a[2], row.names = FALSE)
cat(sprintf("Amelia %s: %d imputations\n", as.character(packageVersion("Amelia")), length(fit$imputations)))
