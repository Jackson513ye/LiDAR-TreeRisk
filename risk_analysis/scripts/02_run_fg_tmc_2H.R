#!/usr/bin/env Rscript

# Stage-1 Step 4: run ForestGALES TMC at a single 2H neighbourhood scale.

set.seed(20260507)

# fgr lives in a project-local library; ensure it is on the path before the
# species-template script (which also sets this) is sourced.
.libPaths(c("/Users/jacksonye/FGtest/fgr", .libPaths()))

project_root <- "/Volumes/Elements/thesis_data"

# Dual-location output (Background §8.2.1): the stage archive is written first,
# then every product is mirrored byte-for-byte to the aggregate directory.
stage_dir <- file.path(project_root, "risk_analysis", "results", "step04_cws_2H", "tables")
agg_dir <- file.path(project_root, "risk_analysis", "tables")
dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(agg_dir, recursive = TRUE, showWarnings = FALSE)

input_csv <- file.path(stage_dir, "trees_input_all_rois.csv")
output_csv <- file.path(stage_dir, "tree_cws_2H.csv")
summary_md <- file.path(stage_dir, "cws_filter_summary.md")
agg_output_csv <- file.path(agg_dir, "tree_cws_2H.csv")
agg_summary_md <- file.path(agg_dir, "cws_filter_summary.md")
species_template_script <- file.path(project_root, "FGtest", "scripts", "02_species_templates.R")
build_script <- file.path(project_root, "risk_analysis", "scripts", "02a_build_trees_input.py")

valid_types <- c("U1", "U2", "U3", "U4")

if (!file.exists(input_csv)) {
  stop("Missing TMC input CSV. Run: python3 ", build_script)
}

# Redo-experiment rule: delete prior CWS table + filter summary in both locations.
for (p in c(output_csv, summary_md, agg_output_csv, agg_summary_md)) {
  if (file.exists(p)) {
    file.remove(p)
    cat("Removed stale output:", p, "\n")
  }
}

# The template script is the authoritative U1-U4 parameter implementation.
# It also prints validation output, so capture it here to keep Step 4 logs focused.
template_log <- capture.output(source(species_template_script, local = FALSE))
invisible(template_log)

trees_all <- read.csv(input_csv, stringsAsFactors = FALSE)
required_cols <- c(
  "roi_id", "tree_id", "functional_type", "tree_ht", "dbh",
  "cr_width", "cr_depth", "x", "y"
)
missing_cols <- setdiff(required_cols, names(trees_all))
if (length(missing_cols) > 0) {
  stop("Input CSV is missing required columns: ", paste(missing_cols, collapse = ", "))
}

for (col in c("tree_ht", "dbh", "cr_width", "cr_depth", "x", "y")) {
  trees_all[[col]] <- suppressWarnings(as.numeric(trees_all[[col]]))
}
trees_all$tree_id <- as.integer(trees_all$tree_id)

is_mapped <- trees_all$functional_type %in% valid_types
targets <- trees_all[is_mapped, ]

stand_pool <- trees_all[
  is.finite(trees_all$x) &
    is.finite(trees_all$y) &
    is.finite(trees_all$tree_ht) &
    is.finite(trees_all$dbh) &
    is.finite(trees_all$cr_width) &
    is.finite(trees_all$cr_depth) &
    trees_all$tree_ht > 0 &
    trees_all$dbh > 0 &
    trees_all$cr_width > 0 &
    trees_all$cr_depth > 0,
]

compute_neighborhood <- function(target, pool) {
  radius_m <- 2 * target$tree_ht
  dists <- sqrt((pool$x - target$x)^2 + (pool$y - target$y)^2)
  neigh <- pool[dists <= radius_m, ]
  neigh_n <- nrow(neigh)

  if (neigh_n < 1) {
    return(list(
      radius_m = radius_m,
      neigh_n = 0L,
      stand_mean_dbh = NA_real_,
      stand_top_ht = NA_real_,
      stand_cr_width = NA_real_,
      stand_cr_depth = NA_real_,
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

empty_result <- function(target, reason = NA_character_) {
  data.frame(
    roi_id = target$roi_id,
    tree_id = target$tree_id,
    functional_type = target$functional_type,
    neighbourhood_radius = "2H",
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

cat("=== Step 4: ForestGALES TMC 2H ===\n")
cat("Input rows:", nrow(trees_all), "\n")
cat("Mapped U1-U4 target rows:", nrow(targets), "\n")
cat("Neighbourhood stand-pool rows with complete geometry:", nrow(stand_pool), "\n")
cat("Edge/gap neutralization: dist_edge = 9 * stand_top_ht, gap_size = 0\n")

results <- vector("list", nrow(targets))
tmc_ran <- rep(FALSE, nrow(targets))

pb <- txtProgressBar(min = 0, max = nrow(targets), style = 3)
for (i in seq_len(nrow(targets))) {
  target <- targets[i, ]

  complete_target <- all(is.finite(unlist(target[c(
    "x", "y", "tree_ht", "dbh", "cr_width", "cr_depth"
  )]))) &&
    target$tree_ht > 0 &&
    target$dbh > 0 &&
    target$cr_width > 0 &&
    target$cr_depth > 0

  if (!complete_target) {
    results[[i]] <- empty_result(target, reason = "NA")
    setTxtProgressBar(pb, i)
    next
  }

  nb <- compute_neighborhood(target, stand_pool)
  if (!is.finite(nb$stand_top_ht) || nb$neigh_n < 1) {
    row <- empty_result(target, reason = "NA")
    row$radius_m <- nb$radius_m
    row$neigh_n <- nb$neigh_n
    results[[i]] <- row
    setTxtProgressBar(pb, i)
    next
  }

  tmc_ran[i] <- TRUE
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

    cws_breakage <- as.numeric(res$u_elev_b)
    cws_overturning <- as.numeric(res$u_elev_o)
    cws_min <- min(cws_breakage, cws_overturning)
    failure_mode <- if (
      is.na(cws_breakage) || is.na(cws_overturning)
    ) {
      NA_character_
    } else if (cws_breakage < cws_overturning) {
      "breakage"
    } else {
      "overturning"
    }

    data.frame(
      roi_id = target$roi_id,
      tree_id = target$tree_id,
      functional_type = target$functional_type,
      neighbourhood_radius = "2H",
      radius_m = nb$radius_m,
      neigh_n = nb$neigh_n,
      stand_top_ht = nb$stand_top_ht,
      stand_mean_dbh = nb$stand_mean_dbh,
      CWS_breakage = cws_breakage,
      CWS_overturning = cws_overturning,
      CWS_min = cws_min,
      failure_mode = failure_mode,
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
    warning(sprintf(
      "TMC failed for %s tree_id=%s: %s",
      target$roi_id,
      target$tree_id,
      e$message
    ))
    row <- empty_result(target, reason = "NA")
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

output <- do.call(rbind, results)

output$filter_reason <- ifelse(
  is.na(output$CWS_min),
  "NA",
  ifelse(output$CWS_min <= 0, "negative", ifelse(output$CWS_min > 60, ">60", "valid"))
)
output$valid_cws <- output$filter_reason == "valid"
output$dbh_5cm_flag <- output$dbh == 5 & output$valid_cws

output <- output[order(output$roi_id, output$tree_id), ]
write.csv(output, output_csv, row.names = FALSE)
file.copy(output_csv, agg_output_csv, overwrite = TRUE)

tmc_ran_df <- data.frame(
  roi_id = targets$roi_id,
  tmc_ran = tmc_ran,
  stringsAsFactors = FALSE
)

rois <- sort(unique(trees_all$roi_id))
summary_rows <- lapply(rois, function(roi) {
  input_roi <- trees_all[trees_all$roi_id == roi, ]
  output_roi <- output[output$roi_id == roi, ]
  tmc_roi <- tmc_ran_df[tmc_ran_df$roi_id == roi, ]

  data.frame(
    ROI = roi,
    `matched trees in input` = nrow(input_roi),
    `mapped to U1-U4` = sum(input_roi$functional_type %in% valid_types),
    `TMC ran` = sum(tmc_roi$tmc_ran),
    `NA` = sum(output_roi$filter_reason == "NA"),
    `<=0` = sum(output_roi$filter_reason == "negative"),
    `>60` = sum(output_roi$filter_reason == ">60"),
    `valid CWS` = sum(output_roi$valid_cws),
    check.names = FALSE
  )
})
summary_table <- do.call(rbind, summary_rows)

markdown_table <- function(df) {
  header <- paste0("| ", paste(names(df), collapse = " | "), " |")
  separator <- paste0("| ", paste(rep("---", ncol(df)), collapse = " | "), " |")
  rows <- apply(df, 1, function(row) paste0("| ", paste(row, collapse = " | "), " |"))
  c(header, separator, rows)
}
writeLines(markdown_table(summary_table), summary_md)
file.copy(summary_md, agg_summary_md, overwrite = TRUE)

cat("\n\n=== Step 4 outputs ===\n")
cat("Main CWS CSV:", output_csv, "\n")
cat("TMC input CSV:", input_csv, "\n")
cat("Filter summary MD:", summary_md, "\n")

cat("\n--- Filter summary ---\n")
print(summary_table, row.names = FALSE)

cat("\n--- Required ROI tuple: matched, U1-U4, valid_cws ---\n")
tuple_table <- summary_table[, c("ROI", "matched trees in input", "mapped to U1-U4", "valid CWS")]
print(tuple_table, row.names = FALSE)

cat("\n--- CWS_min global quantiles, all non-NA rows ---\n")
non_na_cws <- output$CWS_min[!is.na(output$CWS_min)]
if (length(non_na_cws) > 0) {
  print(quantile(non_na_cws, probs = c(0.05, 0.25, 0.50, 0.75, 0.95), na.rm = TRUE))
} else {
  cat("No non-NA CWS_min values.\n")
}

cat("\n--- CWS_min invalid extremes before filtering ---\n")
invalid_non_na <- output[!output$valid_cws & !is.na(output$CWS_min), ]
if (nrow(invalid_non_na) > 0) {
  cat("Invalid non-NA CWS_min min:", min(invalid_non_na$CWS_min), "\n")
  cat("Invalid non-NA CWS_min max:", max(invalid_non_na$CWS_min), "\n")
  print(
    invalid_non_na[order(-invalid_non_na$CWS_min), c(
      "roi_id", "tree_id", "functional_type", "dbh", "tree_ht",
      "CWS_breakage", "CWS_overturning", "CWS_min", "filter_reason"
    )],
    row.names = FALSE
  )
} else {
  cat("No invalid non-NA CWS_min rows.\n")
}

cat("\n--- failure_mode frequency ---\n")
print(table(output$failure_mode, useNA = "ifany"))

cat("\n--- DBH = 5 cm valid/invalid counts ---\n")
dbh5 <- output[output$dbh == 5, ]
if (nrow(dbh5) > 0) {
  print(table(valid_cws = dbh5$valid_cws))
} else {
  cat("No DBH = 5 cm target rows.\n")
}
cat("dbh_5cm_flag == true rows:", sum(output$dbh_5cm_flag), "\n")

cat("\n--- Valid CWS ratio by ROI ---\n")
valid_ratio <- data.frame(
  roi_id = rois,
  valid_ratio = sapply(rois, function(roi) {
    roi_output <- output[output$roi_id == roi, ]
    mean(roi_output$valid_cws)
  }),
  stringsAsFactors = FALSE
)
print(valid_ratio, row.names = FALSE)
if (any(valid_ratio$valid_ratio < 0.80)) {
  warning("At least one ROI has valid CWS ratio below 80%.")
}

cat("\n--- Dual-location output check ---\n")
check_pair <- function(stage_p, agg_p, is_csv) {
  stage_ok <- file.exists(stage_p)
  agg_ok <- file.exists(agg_p)
  identical_bytes <- stage_ok && agg_ok &&
    identical(readBin(stage_p, "raw", file.info(stage_p)$size),
              readBin(agg_p, "raw", file.info(agg_p)$size))
  n_stage <- if (stage_ok && is_csv) nrow(read.csv(stage_p, stringsAsFactors = FALSE)) else NA
  n_agg <- if (agg_ok && is_csv) nrow(read.csv(agg_p, stringsAsFactors = FALSE)) else NA
  cat(sprintf(
    "%s: stage=%s agg=%s rows(stage/agg)=%s/%s byte-identical=%s\n",
    basename(stage_p), stage_ok, agg_ok, n_stage, n_agg, identical_bytes
  ))
}
check_pair(output_csv, agg_output_csv, TRUE)
check_pair(summary_md, agg_summary_md, FALSE)
check_pair(input_csv, file.path(agg_dir, "trees_input_all_rois.csv"), TRUE)
