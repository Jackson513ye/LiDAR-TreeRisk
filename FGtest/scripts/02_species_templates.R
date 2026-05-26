# =============================================================================
# Phase 1: 构建荷兰城市功能型参数模板 (U1-U4)
# 项目: ForestGALES fgr — 荷兰城市街道树木风险评估
# 脚本: 02_species_templates.R
# 说明: 基于文献 green-wood MOE/MOR + fgr 内置近缘树种其余参数，
#       定义 U1-U4 参数行，合并到 species_parameters 中，验证并导出。
# 文献来源详见: data/literature_references.md
# =============================================================================

# --- Task 1.1: 读取内置参数，确定借用基准值 ---

.libPaths(c("/Users/jacksonye/FGtest/fgr", .libPaths()))
library(fgr)

sp <- read.csv("/Users/jacksonye/FGtest/data/species_params_builtin.csv",
               row.names = 1)

# 阔叶基准: BE (Beech) + OK (Oak)（内置无 SY/AH）
broadleaf_codes <- c("BE", "OK")
key_cols <- c("moe", "mor", "fknot", "stem_density", "canopy_density",
              "c_drag", "n_drag", "drag_upper_limit",
              "c_reg_soil_1_rd_1", "c_reg_soil_1_rd_2")

cat("=== 阔叶基准 (BE, OK) ===\n")
print(sp[broadleaf_codes, key_cols])
num_cols <- sapply(sp, is.numeric)
bl_mean <- colMeans(sp[broadleaf_codes, num_cols])  # 数值列均值

cat("\n=== 针叶基准 (SP) ===\n")
print(sp["SP", key_cols])

# --- Task 1.2: 构建 U1-U4 参数行 ---
#
# MOE/MOR: 文献 green-wood 值按功能型内树种简单平均
#   （air-dry 来源已按 MOE/1.30, MOR/1.55 转换为 green 估算值）
# stem_density / canopy_density: 借用 fgr 内置近缘树种（fgr 用 green density，
#   与文献常报的 basic density 定义不同，不可直接替换）
# c_drag, n_drag, c_reg, 树冠几何, 材积: 借用 fgr 内置近缘树种
#
# 详细逐树种取值见 data/literature_references.md 第 4 节

# ---- U1: Broadleaf deciduous large (Acer, Quercus, Fraxinus, Tilia, etc.) ----
# 文献均值来自 8 树种:
#   A.pseudoplatanus 8.40/66, A.platanoides 8.20/76(air-dry conv.),
#   Q.robur 10.50/72, F.excelsior 9.50/66, T.cordata 4.67/31.3,
#   U.minor 5.40/54(air-dry conv.), P.x acerifolia 4.67/61.4,
#   A.hippocastanum 5.30/41
u1 <- sp["BE", ]  # 以 Beech 为模板（保留所有 45 列）
u1$common_name        <- "Dutch_BL_large"
u1$moe                <- 7.08e+09      # 8-species literature green mean
u1$mor                <- 58500000       # 8-species literature green mean
u1$fknot              <- 0.55           # plan.md 指导值
u1$stem_density       <- 1158           # BE+OK 均值
u1$canopy_density     <- 1.38           # BE+OK 均值
u1$c_drag             <- 2.5358         # BE+OK 均值
u1$n_drag             <- 0.875          # BE+OK 均值
u1$drag_upper_limit   <- 20             # 阔叶标准
# c_reg: 直接用 BE+OK 均值（两者完全相同）
u1$c_reg_soil_1_rd_1  <- 198.5
u1$c_reg_soil_1_rd_2  <- 230.8
u1$c_reg_soil_1_rd_3  <- bl_mean["c_reg_soil_1_rd_3"]
u1$c_reg_soil_2_rd_1  <- bl_mean["c_reg_soil_2_rd_1"]
u1$c_reg_soil_2_rd_2  <- bl_mean["c_reg_soil_2_rd_2"]
u1$c_reg_soil_2_rd_3  <- bl_mean["c_reg_soil_2_rd_3"]
u1$c_reg_soil_3_rd_1  <- bl_mean["c_reg_soil_3_rd_1"]
u1$c_reg_soil_3_rd_2  <- bl_mean["c_reg_soil_3_rd_2"]
u1$c_reg_soil_3_rd_3  <- bl_mean["c_reg_soil_3_rd_3"]
u1$c_reg_soil_4_rd_1  <- bl_mean["c_reg_soil_4_rd_1"]
u1$c_reg_soil_4_rd_2  <- bl_mean["c_reg_soil_4_rd_2"]
u1$c_reg_soil_4_rd_3  <- bl_mean["c_reg_soil_4_rd_3"]
# msw: 用 BE+OK 均值
u1$msw_soil_1_rd_1    <- bl_mean["msw_soil_1_rd_1"]
u1$msw_soil_1_rd_2    <- bl_mean["msw_soil_1_rd_2"]
u1$msw_soil_1_rd_3    <- bl_mean["msw_soil_1_rd_3"]
u1$msw_soil_2_rd_1    <- bl_mean["msw_soil_2_rd_1"]
u1$msw_soil_2_rd_2    <- bl_mean["msw_soil_2_rd_2"]
u1$msw_soil_2_rd_3    <- bl_mean["msw_soil_2_rd_3"]
u1$msw_soil_3_rd_1    <- bl_mean["msw_soil_3_rd_1"]
u1$msw_soil_3_rd_2    <- bl_mean["msw_soil_3_rd_2"]
u1$msw_soil_3_rd_3    <- bl_mean["msw_soil_3_rd_3"]
u1$msw_soil_4_rd_1    <- bl_mean["msw_soil_4_rd_1"]
u1$msw_soil_4_rd_2    <- bl_mean["msw_soil_4_rd_2"]
u1$msw_soil_4_rd_3    <- bl_mean["msw_soil_4_rd_3"]
# 树冠几何/材积: 借用 BE+OK 均值（兜底参数，精度要求低）
u1$param0_height      <- bl_mean["param0_height"]
u1$param1_height      <- bl_mean["param1_height"]
u1$param0_cr_width    <- bl_mean["param0_cr_width"]
u1$param1_cr_width    <- bl_mean["param1_cr_width"]
u1$param0_cr_depth    <- bl_mean["param0_cr_depth"]
u1$param1_cr_depth    <- bl_mean["param1_cr_depth"]
u1$param0_vol         <- bl_mean["param0_vol"]
u1$param1_vol         <- bl_mean["param1_vol"]
u1$param2_vol         <- bl_mean["param2_vol"]
u1$param3_vol         <- bl_mean["param3_vol"]
u1$param4_vol         <- bl_mean["param4_vol"]
u1$rb                 <- 0              # BE+OK 均为 0

# ---- U2: Broadleaf deciduous small (Prunus, Sorbus, Crataegus) ----
# 文献均值来自 3 树种:
#   P.avium 8.30/64(green), S.aucuparia 7.60/74(air-dry conv.),
#   C.monogyna 7.30/77(surrogate C.calpodendron, air-dry conv.)
u2 <- u1  # 基于 U1 模板（继承 c_reg, c_drag 等）
u2$common_name        <- "Dutch_BL_small"
u2$moe                <- 7.73e+09           # 3-species literature green mean
u2$mor                <- 71700000           # 3-species literature green mean
u2$fknot              <- 0.60               # plan.md 指导值
u2$stem_density       <- 1050               # 略低于 U1（小型树）
u2$canopy_density     <- 1.20               # 略低于 U1

# ---- U3: Willow / flexible (Salix alba, S. fragilis) ----
# 文献均值来自 2 树种:
#   S.alba 5.60/31(green, var. coerulea), S.fragilis 5.60/35(green)
u3 <- u1  # 基于 U1 模板（继承 c_reg, c_drag 等）
u3$common_name        <- "Dutch_Willow"
u3$moe                <- 5.60e+09           # S.alba + S.fragilis green mean
u3$mor                <- 33000000           # S.alba + S.fragilis green mean
u3$fknot              <- 0.80               # 柳树节少
u3$stem_density       <- 500                # 柳木轻（plan.md 指导值）
u3$canopy_density     <- 1.00               # 稀疏冠

# ---- U4: Conifer (Pinus, Metasequoia) ----
# 文献均值来自 2 树种:
#   P.sylvestris 7.70/44(green), M.glyptostroboides 4.30/31(green)
u4 <- sp["SP", ]  # 以 Scots Pine 为模板
u4$common_name        <- "Dutch_Conifer"
u4$moe                <- 6.00e+09           # P.sylvestris + Metasequoia green mean
u4$mor                <- 37500000           # P.sylvestris + Metasequoia green mean
u4$fknot              <- 0.70               # plan.md 指导值
# 其余参数（stem_density, c_drag, c_reg 等）沿用 SP 值

# --- Task 1.3: 合并并验证扩展参数表 ---

sp_urban <- fgr:::species_parameters
sp_urban <- rbind(sp_urban, u1, u2, u3, u4)
rownames(sp_urban)[(nrow(sp_urban) - 3):nrow(sp_urban)] <- c("U1", "U2", "U3", "U4")

cat("\n=== U1-U4 关键参数汇总 ===\n")
print(sp_urban[c("U1", "U2", "U3", "U4"), key_cols])

# 验证: 对 U1-U4 各跑一次 fg_tmc 测试
# 使用典型荷兰街道树参数: tree_ht=15m, dbh=30cm, spacing=6m
test_params <- data.frame(
  code = c("U1", "U2", "U3", "U4"),
  stringsAsFactors = FALSE
)

cat("\n=== fg_tmc() 验证 ===\n")
for (code in test_params$code) {
  res <- fg_tmc(
    stand_id           = "test",
    tree_id            = paste0("t_", code),
    species            = code,
    tree_ht            = 15,
    dbh                = 30,
    spacing_current    = 6,
    stand_mean_dbh     = 30,
    stand_top_ht       = 15,
    species_parameters = sp_urban,
    full_output        = 0
  )
  cat(sprintf("%s: u_elev_b = %.2f m/s, u_elev_o = %.2f m/s\n",
              code, res$u_elev_b, res$u_elev_o))
}

# --- Task 1.4: 导出 U1-U4 参数表供审查 ---

dir.create("/Users/jacksonye/FGtest/data", showWarnings = FALSE)
write.csv(sp_urban[c("U1", "U2", "U3", "U4"), ],
          "/Users/jacksonye/FGtest/data/species_params_urban.csv",
          row.names = TRUE)
cat("\n导出完成: data/species_params_urban.csv (4 行)\n")

cat("\n=== Phase 1 完成 ===\n")
