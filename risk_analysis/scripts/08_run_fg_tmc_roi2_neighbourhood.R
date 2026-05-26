#!/usr/bin/env Rscript

# Step 8 — ROI 2 only — run ForestGALES TMC at 1H, 2H, 3H neighbourhoods.
# Output: tree_cws_ROI2_1H_2H_3H.csv  (long: one row per tree x radius)
#
# All TMC settings mirror Stage-1 02_run_fg_tmc_2H.R:
#   - edge/gap neutralization: dist_edge = 9 * stand_top_ht, gap_size = 0
#   - soil_group = 1, rooting = 1, ci = "none"
#   - elev_ht = 1.05 * tree_ht
#   - aerodynamic_ht = stand_top_ht
#   - CWS filter: NA / <=0 / >60 -> invalid
# Stand pool comes from trees_input_all_rois.csv (cross-ROI consistent with Stage-1).

set.seed(20260507)

project_root <- "/Volumes/Elements/thesis_data"
tables_dir <- file.path(project_root, "risk_analysis", "tables")
input_all_csv <- file.path(tables_dir, "trees_input_all_rois.csv")
input_roi2_csv <- file.path(tables_dir, "trees_input_roi2.csv")
output_csv <- file.path(tables_dir, "tree_cws_ROI2_1H_2H_3H.csv")
species_template_script <- file.path(
  project_root, "FGtest", "scripts", "02_species_templates.R"
)

valid_types <- c("U1", "U2", "U3", "U4")
radius_factors <- list("1H" = 1, "2H" = 2, "3H" = 3)

stopifnot(file.exists(input_all_csv), file.exists(input_roi2_csv))

template_log <- capture.output(source(species_template_script, local = FALSE))
invisible(template_log)

trees_all <- read.csv(input_all_csv, stringsAsFactors = FALSE)
for (col in c("tree_ht", "dbh", "cr_width", "cr_depth", "x", "y")) {
  trees_all[[col]] <- suppressWarnings(as.numeric(trees_all[[col]]))
}
trees_all$tree_id <- as.integer(trees_all$tree_id)

stand_pool <- trees_all[
  is.finite(trees_all$x) & is.finite(trees_all$y) &
    is.finite(trees_all$tree_ht) & is.finite(trees_all$dbh) &
    is.finite(trees_all$cr_width) & is.finite(trees_all$cr_depth) &
    trees_all$tree_ht > 0 & trees_all$dbh > 0 &
    trees_all$cr_width > 0 & trees_all$cr_depth > 0,
]

targets <- trees_all[
  trees_all$roi_id == "roi2" & trees_all$functional_type %in% valid_types,
]

cat("=== Step 8: ForestGALES TMC ROI2 1H/2H/3H ===\n")
cat("Stand pool rows (all ROIs, complete geometry):", nrow(stand_pool), "\n")
cat("ROI2 mapped U1-U4 target rows:", nrow(targets), "\n\n")

compute_neighborhood <- function(target, pool, factor) {
  radius_m <- factor * target$tree_ht
  dists <- sqrt((pool$x - target$x)^2 + (pool$y - target$y)^2)
  neigh <- pool[dists <= radius_m, ]
  neigh_n <- nrow(neigh)
  if (neigh_n < 1) {
    return(list(
      radius_m = radius_m, neigh_n = 0L,
      stand_mean_dbh = NA_real_, stand_top_ht = NA_real_,
      stand_cr_width = NA_real_, stand_cr_depth = NA_real_,
      spacing_current = NA_real_
    ))
  }
  list(
    radius_m = radius_m,
    neigh_n = neigh_n,
    stand_mean_dbh = mean(neigh$dbh, na.rm = TRUE),
    stand_top_ht = max(neigh$tree_ht, na.rm = TRUE),
    stand_cr_width = mean(neigh$cr_width, na.rm = TRUE),
    stand_cr_depth = mean(neigh$cr_depth, na.rm = TRUE),
    spacing_current = sqrt(pi * radius_m^2 / neigh_n)
  )
}

empty_row <- function(target, radius_class, reason = NA_character_) {
  data.frame(
    roi_id = target$roi_id,
    tree_id = target$tree_id,
    functional_type = target$functional_type,
    neighbourhood_radius = radius_class,
    radius_m = NA_real_,
    neigh_n = NA_integer_,
    stand_top_ht = NA_real_,
    stand_mean_dbh = NA_real_,
    CWS_breakage = NA_real_,
    CWS_overturning = NA_real_,
    CWS_min = NA_real_,
    failure_mode = NA_character_,
    valid_cws = FALSE,
    filter_reason = reason,
    dbh_5cm_flag = FALSE,
    tree_ht = target$tree_ht,
    dbh = target$dbh,
    x = target$x,
    y = target$y,
    stringsAsFactors = FALSE
  )
}

all_results <- list()

for (radius_class in names(radius_factors)) {
  factor <- radius_factors[[radius_class]]
  cat(sprintf("--- radius %s (factor=%g) ---\n", radius_class, factor))
  results <- vector("list", nrow(targets))
  pb <- txtProgressBar(min = 0, max = nrow(targets), style = 3)
  for (i in seq_len(nrow(targets))) {
    target <- targets[i, ]
    complete_target <- all(is.finite(unlist(target[c(
      "x", "y", "tree_ht", "dbh", "cr_width", "cr_depth"
    )]))) &&
      target$tree_ht > 0 && target$dbh > 0 &&
      target$cr_width > 0 && target$cr_depth > 0
    if (!complete_target) {
      results[[i]] <- empty_row(target, radius_class, reason = "NA")
      setTxtProgressBar(pb, i); next
    }
    nb <- compute_neighborhood(target, stand_pool, factor)
    if (!is.finite(nb$stand_top_ht) || nb$neigh_n < 1) {
      row <- empty_row(target, radius_class, reason = "NA")
      row$radius_m <- nb$radius_m
      row$neigh_n <- nb$neigh_n
      results[[i]] <- row
      setTxtProgressBar(pb, i); next
    }
    row <- tryCatch({
      res <- fg_tmc(
        stand_id = target$roi_id,
        tree_id = target$tree_id,
        species = target$functional_type,
        tree_ht = target$tree_ht,
        dbh = target$dbh,
        cr_width = target$cr_width,
        cr_depth = target$cr_depth,
        stand_mean_dbh = nb$stand_mean_dbh,
        stand_top_ht = nb$stand_top_ht,
        stand_cr_width = nb$stand_cr_width,
        stand_cr_depth = nb$stand_cr_depth,
        spacing_current = nb$spacing_current,
        spacing_before = nb$spacing_current,
        years_since_thin = 5,
        soil_group = 1,
        rooting = 1,
        dist_edge = 9 * nb$stand_top_ht,
        gap_size = 0,
        ci = "none",
        elev_ht = 1.05 * target$tree_ht,
        aerodynamic_ht = nb$stand_top_ht,
        species_parameters = sp_urban,
        full_output = 0
      )
      cws_b <- as.numeric(res$u_elev_b)
      cws_o <- as.numeric(res$u_elev_o)
      cws_min <- min(cws_b, cws_o)
      fmode <- if (is.na(cws_b) || is.na(cws_o)) NA_character_ else if (cws_b < cws_o) "breakage" else "overturning"
      data.frame(
        roi_id = target$roi_id,
        tree_id = target$tree_id,
        functional_type = target$functional_type,
        neighbourhood_radius = radius_class,
        radius_m = nb$radius_m,
        neigh_n = nb$neigh_n,
        stand_top_ht = nb$stand_top_ht,
        stand_mean_dbh = nb$stand_mean_dbh,
        CWS_breakage = cws_b,
        CWS_overturning = cws_o,
        CWS_min = cws_min,
        failure_mode = fmode,
        valid_cws = FALSE,
        filter_reason = NA_character_,
        dbh_5cm_flag = FALSE,
        tree_ht = target$tree_ht,
        dbh = target$dbh,
        x = target$x,
        y = target$y,
        stringsAsFactors = FALSE
      )
    }, error = function(e) {
      warning(sprintf("TMC failed %s/%s tree=%s: %s",
                      radius_class, target$roi_id, target$tree_id, e$message))
      row <- empty_row(target, radius_class, reason = "NA")
      row$radius_m <- nb$radius_m
      row$neigh_n <- nb$neigh_n
      row$stand_top_ht <- nb$stand_top_ht
      row$stand_mean_dbh <- nb$stand_mean_dbh
      row
    })
    results[[i]] <- row
    setTxtProgressBar(pb, i)
  }
  close(pb)
  all_results[[radius_class]] <- do.call(rbind, results)
}

output <- do.call(rbind, all_results)
output$filter_reason <- ifelse(
  is.na(output$CWS_min), "NA",
  ifelse(output$CWS_min <= 0, "negative",
         ifelse(output$CWS_min > 60, ">60", "valid"))
)
output$valid_cws <- output$filter_reason == "valid"
output$dbh_5cm_flag <- output$dbh == 5 & output$valid_cws

output <- output[order(output$tree_id, output$neighbourhood_radius), ]
write.csv(output, output_csv, row.names = FALSE)

cat("\n\n=== Step 8 outputs ===\n")
cat("Long CWS CSV:", output_csv, "\n")

cat("\n--- Valid CWS counts per radius ---\n")
print(table(radius = output$neighbourhood_radius, valid_cws = output$valid_cws))

cat("\n--- filter_reason per radius ---\n")
print(table(radius = output$neighbourhood_radius, reason = output$filter_reason))

cat("\n--- CWS_min quantiles per radius (valid only) ---\n")
for (rc in names(radius_factors)) {
  v <- output$CWS_min[output$neighbourhood_radius == rc & output$valid_cws]
  cat(sprintf("%s (n=%d): ", rc, length(v)))
  print(quantile(v, probs = c(0.05, 0.25, 0.5, 0.75, 0.95)))
}
