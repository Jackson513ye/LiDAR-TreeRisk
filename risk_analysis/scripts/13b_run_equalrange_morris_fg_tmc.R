#!/usr/bin/env Rscript
# Step 13b — 9600 ForestGALES TMC evaluations for the equal-range Morris diagnostic.
# Same pipeline as 12b but applies 7 perturbations including target-tree
# geometry (cr_width, cr_depth, tree_ht). Stand neighbourhood summary stays
# fixed (computed once from unperturbed inventory).

set.seed(20260515)

project_root <- "/Volumes/Elements/thesis_data"
tables_dir <- file.path(project_root, "risk_analysis", "tables")

inputs_csv  <- file.path(tables_dir, "morris13_equalrange_evaluation_inputs.csv")
trees_csv   <- file.path(tables_dir, "trees_input_all_rois.csv")
output_csv  <- file.path(tables_dir, "morris13_equalrange_evaluation_cws.csv")
species_template_script <- file.path(project_root, "FGtest", "scripts", "02_species_templates.R")

stopifnot(file.exists(inputs_csv), file.exists(trees_csv), file.exists(species_template_script))

template_log <- capture.output(source(species_template_script, local = FALSE))
invisible(template_log)
sp_urban_base <- sp_urban

evals <- read.csv(inputs_csv, stringsAsFactors = FALSE)
trees_all <- read.csv(trees_csv, stringsAsFactors = FALSE)

stand_pool <- trees_all[
  is.finite(trees_all$x) & is.finite(trees_all$y) &
    is.finite(trees_all$tree_ht) & is.finite(trees_all$dbh) &
    is.finite(trees_all$cr_width) & is.finite(trees_all$cr_depth) &
    trees_all$tree_ht > 0 & trees_all$dbh > 0 &
    trees_all$cr_width > 0 & trees_all$cr_depth > 0,
]

# Per-tree neighbourhood: built once from baseline tree_ht (NOT perturbed) ----
tree_keys <- unique(evals[, c("roi_id", "tree_id")])
nb_cache <- vector("list", nrow(tree_keys))
names(nb_cache) <- paste(tree_keys$roi_id, tree_keys$tree_id, sep = "::")

cat("[neighbourhoods] computing 2H neighbourhoods for", nrow(tree_keys), "sample trees (baseline tree_ht)\n")
for (i in seq_len(nrow(tree_keys))) {
  roi <- tree_keys$roi_id[i]; tid <- tree_keys$tree_id[i]
  trow <- evals[evals$roi_id == roi & evals$tree_id == tid, ][1, ]
  radius <- 2 * trow$tree_ht_base
  d <- sqrt((stand_pool$x - trow$x)^2 + (stand_pool$y - trow$y)^2)
  neigh <- stand_pool[d <= radius, ]
  if (nrow(neigh) < 1) {
    nb_cache[[paste(roi, tid, sep = "::")]] <- NULL; next
  }
  nb_cache[[paste(roi, tid, sep = "::")]] <- list(
    radius_m        = radius,
    neigh_n         = nrow(neigh),
    stand_mean_dbh  = mean(neigh$dbh, na.rm = TRUE),
    stand_top_ht    = max(neigh$tree_ht, na.rm = TRUE),
    stand_cr_width  = mean(neigh$cr_width, na.rm = TRUE),
    stand_cr_depth  = mean(neigh$cr_depth, na.rm = TRUE),
    spacing_current = sqrt(pi * radius^2 / nrow(neigh))
  )
}

n_eval <- nrow(evals)
cat("[run] evaluating", n_eval, "(tree x morris-step) rows\n")

cws_breakage    <- rep(NA_real_, n_eval)
cws_overturning <- rep(NA_real_, n_eval)
cws_min         <- rep(NA_real_, n_eval)
failure_mode    <- rep(NA_character_, n_eval)
valid_eval      <- rep(FALSE, n_eval)
invalid_reason  <- rep(NA_character_, n_eval)

pb <- txtProgressBar(min = 0, max = n_eval, style = 3)
for (j in seq_len(n_eval)) {
  e <- evals[j, ]
  key <- paste(e$roi_id, e$tree_id, sep = "::")
  nb <- nb_cache[[key]]
  if (is.null(nb)) {
    invalid_reason[j] <- "no_neighbourhood"; setTxtProgressBar(pb, j); next
  }

  ftype <- e$functional_type
  sp_p <- sp_urban_base
  sp_p[ftype, "mor"]               <- sp_urban_base[ftype, "mor"]               * e$m_MOR
  sp_p[ftype, "c_reg_soil_1_rd_1"] <- sp_urban_base[ftype, "c_reg_soil_1_rd_1"] * e$m_root

  res <- tryCatch(
    fg_tmc(
      stand_id           = e$roi_id,
      tree_id            = e$tree_id,
      species            = ftype,
      tree_ht            = e$tree_ht_perturbed,
      dbh                = e$dbh_perturbed,
      cr_width           = e$cr_width_perturbed,
      cr_depth           = e$cr_depth_perturbed,
      stand_mean_dbh     = nb$stand_mean_dbh,
      stand_top_ht       = nb$stand_top_ht,
      stand_cr_width     = nb$stand_cr_width,
      stand_cr_depth     = nb$stand_cr_depth,
      spacing_current    = nb$spacing_current,
      spacing_before     = nb$spacing_current,
      years_since_thin   = 5,
      soil_group         = 1,
      rooting            = 1,
      dist_edge          = 9 * nb$stand_top_ht,
      gap_size           = 0,
      ci                 = "none",
      elev_ht            = 1.05 * e$tree_ht_perturbed,
      aerodynamic_ht     = nb$stand_top_ht,
      species_parameters = sp_p,
      full_output        = 0
    ),
    error = function(err) {
      invalid_reason[j] <<- paste0("error:", substr(conditionMessage(err), 1, 60))
      NULL
    }
  )

  if (!is.null(res)) {
    cb <- as.numeric(res$u_elev_b); co <- as.numeric(res$u_elev_o)
    if (is.finite(cb) && is.finite(co)) {
      cws_breakage[j]    <- cb; cws_overturning[j] <- co
      mn <- min(cb, co); cws_min[j] <- mn
      failure_mode[j] <- if (cb < co) "breakage" else "overturning"
      if (mn > 0 && mn <= 60) {
        valid_eval[j] <- TRUE
      } else {
        invalid_reason[j] <- if (mn <= 0) "non_positive" else ">60"
      }
    } else {
      invalid_reason[j] <- "NA"
    }
  }
  setTxtProgressBar(pb, j)
}
close(pb)

out <- cbind(evals,
             data.frame(
               CWS_breakage    = cws_breakage,
               CWS_overturning = cws_overturning,
               CWS_min         = cws_min,
               failure_mode    = failure_mode,
               valid_eval      = valid_eval,
               invalid_reason  = invalid_reason,
               stringsAsFactors = FALSE
             ))

write.csv(out, output_csv, row.names = FALSE)

cat("\n[summary] valid_eval =", sum(out$valid_eval), "/", n_eval,
    "(", round(100 * mean(out$valid_eval), 2), "% )\n")
cat("[summary] invalid by reason:\n")
print(table(out$invalid_reason[!out$valid_eval], useNA = "ifany"))
cat("[outputs]\n  OK ", output_csv, "\n")
