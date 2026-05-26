#!/usr/bin/env python3
"""
OpenFOAM 输出生成器
===================
从 lad_results.json 生成 OpenFOAM 所需的配置文件:
  1) fvOptions   — 树冠多孔区域 (Darcy-Forchheimer)
  2) snappyHexMeshDict 片段 — 引用 STL 几何
  3) 合并所有树冠 STL 到单个文件 (可选)

输入:
  - output/crowns/lad_results.json
  - output/crowns/crown_*.stl

输出:
  - output/openfoam/constant/fvOptions
  - output/openfoam/system/snappyHexMeshDict
  - output/openfoam/constant/triSurface/  (STL 文件)
"""

import json
import shutil
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# =====================================================================
# fvOptions — Darcy-Forchheimer 多孔区域
# =====================================================================
FVOPTIONS_HEADER = """\
/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2312                                 |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvOptions;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
// Tree crown porous zones — Darcy-Forchheimer model
// LAD method: Arnqvist et al. (2020) SR/AR column-based Beer-Lambert (k=0.5)
//   fallback: voxel ray casting for trees without enriched AHN data
// Aerodynamic: Cd=0.2, f=2*Cd*LAD (OF has 1/2 factor), d≈0 (inertia-dominated)
// References:
//   Koch et al. (2020) Biosystems Eng. 190:47-57
//   Buccolieri et al. (2018) Sust. Cities & Soc. 41:227-241
//   Endalew et al. (2009) J. Comput. Appl. Math. 168:17-27
"""

FVOPTIONS_ZONE_TEMPLATE = """\
    porosity_{name}
    {{
        type            explicitPorositySource;
        active          true;

        explicitPorositySourceCoeffs
        {{
            selectionMode   cellZone;
            cellZone        {name};

            type            DarcyForchheimer;

            // d [m^-2] — viscous resistance
            // f [m^-1] — inertial resistance
            // LAD = {lad:.4f} m²/m³, Cd = 0.2, f = 2·Cd·LAD
            d   d [{d_dim}]  ({d:.1f} {d:.1f} {d:.1f});
            f   f [{f_dim}]  ({f:.4f} {f:.4f} {f:.4f});
        }}
    }}
"""


def generate_fvoptions(trees: list, output_path: Path):
    """生成 fvOptions 文件"""
    lines = [FVOPTIONS_HEADER, "\n{"]

    for t in trees:
        name = f"crown_{t['tree_id']}"
        lad = t["LAD_m2_m3"]
        d = t["d_viscous_m2"]
        f = t["f_inertial_m1"]

        zone = FVOPTIONS_ZONE_TEMPLATE.format(
            name=name,
            lad=lad,
            d=d,
            f=f,
            d_dim="0 -2 0 0 0 0 0",
            f_dim="0 -1 0 0 0 0 0",
        )
        lines.append(zone)

    lines.append("}\n")
    lines.append("// ************************************************************************* //\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        fh.write("\n".join(lines))
    log.info(f"fvOptions 写入: {output_path} ({len(trees)} 个树冠区域)")


# =====================================================================
# snappyHexMeshDict
# =====================================================================
SNAPPY_HEADER = """\
/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2312                                 |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      snappyHexMeshDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
// Auto-generated tree crown geometry for snappyHexMesh
// {n_trees} tree crowns
"""


def generate_snappy_geometry(trees: list, output_path: Path):
    """生成 snappyHexMeshDict 中 geometry 和 refinementSurfaces 代码片段"""
    lines = [SNAPPY_HEADER.format(n_trees=len(trees))]

    # geometry block
    lines.append("geometry\n{")
    for t in trees:
        name = f"crown_{t['tree_id']}"
        stl_file = t.get("crown_stl", f"{name}.stl")
        lines.append(f"    {name}")
        lines.append("    {")
        lines.append(f'        type triSurfaceMesh;')
        lines.append(f'        file "{stl_file}";')
        lines.append("    }")
    lines.append("}\n")

    # refinementSurfaces
    lines.append("castellatedMeshControls\n{")
    lines.append("    refinementSurfaces\n    {")
    for t in trees:
        name = f"crown_{t['tree_id']}"
        lines.append(f"        {name}")
        lines.append("        {")
        lines.append("            level (2 3);")
        lines.append(f"            cellZone {name};")
        lines.append(f"            faceZone {name}_faces;")
        lines.append("            cellZoneInside inside;")
        lines.append("        }")
    lines.append("    }")
    lines.append("}\n")

    lines.append("// ************************************************************************* //\n")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as fh:
        fh.write("\n".join(lines))
    log.info(f"snappyHexMeshDict 写入: {output_path}")


# =====================================================================
# STL 复制
# =====================================================================
def copy_stl_files(trees: list, crown_dir: Path, tri_dir: Path):
    """将 STL 文件复制到 constant/triSurface/"""
    tri_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for t in trees:
        stl_name = t.get("crown_stl", f"crown_{t['tree_id']}.stl")
        src = crown_dir / stl_name
        dst = tri_dir / stl_name
        if src.exists():
            shutil.copy2(src, dst)
            copied += 1
    log.info(f"复制了 {copied}/{len(trees)} 个 STL 到 {tri_dir}")


# =====================================================================
# LAD 统计 CSV
# =====================================================================
def write_lad_csv(trees: list, output_path: Path):
    """输出简洁的 LAD 表格"""
    import csv

    fields = [
        "tree_id", "species", "n_crown_points",
        "crown_height_m", "transmittance", "path_length_m",
        "LAD_m2_m3", "d_viscous_m2", "f_inertial_m1",
        "center_x", "center_y", "center_z",
        # [Phase 3] 新增字段
        "method", "PAI", "n_columns",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trees)
    log.info(f"LAD CSV: {output_path}")


# =====================================================================
# main
# =====================================================================
def main():
    base_dir = Path(__file__).parent.parent
    crown_dir = base_dir / "output" / "crowns"
    lad_json = crown_dir / "lad_results.json"

    if not lad_json.exists():
        log.error(f"请先运行 reconstruct_crowns.py 生成 {lad_json}")
        return

    with open(lad_json) as f:
        data = json.load(f)

    trees = data["trees"]
    log.info(f"加载了 {len(trees)} 棵树的 LAD 结果")

    # OpenFOAM 输出目录
    of_dir = base_dir / "output" / "openfoam"

    # 1) fvOptions
    generate_fvoptions(trees, of_dir / "constant" / "fvOptions")

    # 2) snappyHexMeshDict
    generate_snappy_geometry(trees, of_dir / "system" / "snappyHexMeshDict")

    # 3) 复制 STL
    copy_stl_files(trees, crown_dir, of_dir / "constant" / "triSurface")

    # 4) LAD CSV
    write_lad_csv(trees, of_dir / "lad_summary.csv")

    # 打印统计
    if trees:
        lads = [t["LAD_m2_m3"] for t in trees]
        import numpy as np
        log.info(f"LAD 统计: mean={np.mean(lads):.3f}, "
                 f"median={np.median(lads):.3f}, "
                 f"std={np.std(lads):.3f}, "
                 f"range=[{np.min(lads):.3f}, {np.max(lads):.3f}]")

    log.info("OpenFOAM 文件生成完毕")


if __name__ == "__main__":
    main()
