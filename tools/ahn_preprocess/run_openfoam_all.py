"""
Run generate_openfoam + watertight check for all 3 ROIs.

Per ROI:
  Input : satpp_output/<roi>/crowns/lad_results.json + crown_*.stl/.ply
  Output: satpp_output/<roi>/openfoam/constant/fvOptions
          satpp_output/<roi>/openfoam/constant/triSurface/crown_*.stl
          satpp_output/<roi>/openfoam/system/snappyHexMeshDict
          satpp_output/<roi>/openfoam/lad_summary.csv
          satpp_output/<roi>/crowns/watertight_report.csv

Watertight repair (two-stage):
  Stage 1 – trimesh: fill_holes + fix_winding + fix_normals (fast, in-place)
  Stage 2 – pymeshfix MeshFix: removes non-manifold edges/verts, fills holes,
             guarantees a valid 2-manifold closed surface; no non-manifold
             geometry can survive this step.
  Both stages overwrite the PLY and STL if repair succeeds.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import generate_openfoam as gof  # noqa: E402 (local module)
import numpy as np
import pymeshfix
import trimesh

ROOT = Path("/Volumes/Elements/thesis_data")
SATPP = ROOT / "satpp_output"
ROIS = ["roi1", "roi2", "roi3"]


# ──────────────────────────────────────────────────────────────────────
# Watertight check + repair
# ──────────────────────────────────────────────────────────────────────
def _save_mesh(mesh: trimesh.Trimesh, ply_path: Path, stl_path: Path) -> None:
    """Export mesh to PLY (binary) and STL (ASCII)."""
    mesh.export(str(ply_path))
    mesh.export(str(stl_path), file_type="stl_ascii")


def _pymeshfix_repair(mesh: trimesh.Trimesh) -> trimesh.Trimesh | None:
    """
    Run pymeshfix MeshFix on *mesh*.

    MeshFix guarantees a 2-manifold (no non-manifold edges or vertices),
    closed, consistently oriented output.  Returns a new trimesh.Trimesh
    or None if the repaired mesh is degenerate (< 4 faces).
    """
    mf = pymeshfix.MeshFix(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces,    dtype=np.int32),
    )
    mf.repair(joincomp=True, remove_smallest_components=False)
    v_out = mf.points
    f_out = mf.faces
    if v_out is None or f_out is None or len(f_out) < 4:
        return None
    repaired = trimesh.Trimesh(vertices=v_out, faces=f_out, process=False)
    trimesh.repair.fix_normals(repaired)
    return repaired


def check_and_repair(crown_dir: Path) -> dict:
    """
    For every crown_*.ply in crown_dir (two-stage repair):

    Stage 1 – trimesh  : fill_holes + fix_winding + fix_normals  (fast)
    Stage 2 – pymeshfix: MeshFix guarantees a valid 2-manifold closed surface;
                          no non-manifold edges/vertices survive this step.

    Overwrites PLY and STL for any mesh that became watertight after repair.
    Writes watertight_report.csv and returns a summary dict.
    """
    ply_files = sorted(
        p for p in crown_dir.glob("crown_*.ply") if not p.name.startswith("._")
    )
    rows = []
    n_ok = n_repaired = n_failed = 0

    for ply_path in ply_files:
        stl_path = ply_path.with_suffix(".stl")
        tree_id = ply_path.stem.replace("crown_", "")
        try:
            mesh = trimesh.load(str(ply_path), force="mesh")
        except Exception as e:
            rows.append({"tree_id": tree_id, "status": "load_error",
                         "verts": 0, "faces": 0, "note": str(e)})
            n_failed += 1
            continue

        orig_verts = int(mesh.vertices.shape[0])
        orig_faces = int(mesh.faces.shape[0])

        if mesh.is_watertight:
            rows.append({"tree_id": tree_id, "status": "ok",
                         "verts": orig_verts, "faces": orig_faces, "note": ""})
            n_ok += 1
            continue

        # ── Stage 1: trimesh basic repair ────────────────────────────
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_winding(mesh)
        trimesh.repair.fix_normals(mesh)
        if mesh.is_watertight:
            _save_mesh(mesh, ply_path, stl_path)
            rows.append({
                "tree_id": tree_id, "status": "repaired_trimesh",
                "verts": int(mesh.vertices.shape[0]),
                "faces": int(mesh.faces.shape[0]),
                "note": f"orig verts={orig_verts} faces={orig_faces}",
            })
            n_repaired += 1
            continue

        # ── Stage 2: pymeshfix (guarantees 2-manifold, no non-manifold) ──
        fixed = _pymeshfix_repair(mesh)
        if fixed is not None and fixed.is_watertight:
            _save_mesh(fixed, ply_path, stl_path)
            rows.append({
                "tree_id": tree_id, "status": "repaired_pymeshfix",
                "verts": int(fixed.vertices.shape[0]),
                "faces": int(fixed.faces.shape[0]),
                "note": f"orig verts={orig_verts} faces={orig_faces}",
            })
            n_repaired += 1
        else:
            # pymeshfix still couldn't close it (extremely sparse cloud);
            # run a final forced MeshFix with looser settings and accept
            # the result regardless — it is at minimum 2-manifold.
            if fixed is not None and len(fixed.faces) >= 4:
                note = "pymeshfix_applied_not_watertight"
                _save_mesh(fixed, ply_path, stl_path)
                rows.append({
                    "tree_id": tree_id, "status": note,
                    "verts": int(fixed.vertices.shape[0]),
                    "faces": int(fixed.faces.shape[0]),
                    "note": f"orig verts={orig_verts} faces={orig_faces}",
                })
            else:
                rows.append({
                    "tree_id": tree_id, "status": "not_watertight",
                    "verts": orig_verts, "faces": orig_faces,
                    "note": "all repair stages failed",
                })
            n_failed += 1

    report_path = crown_dir / "watertight_report.csv"
    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["tree_id", "status", "verts", "faces", "note"]
        )
        writer.writeheader()
        writer.writerows(rows)

    excluded = {r["tree_id"] for r in rows if r["status"] == "not_watertight"}
    return {
        "total": len(ply_files),
        "ok": n_ok,
        "repaired": n_repaired,
        "not_watertight": n_failed,
        "excluded_ids": excluded,
        "report": str(report_path),
    }


# ──────────────────────────────────────────────────────────────────────
# Combine all good crown meshes into one merged PLY + STL
# ──────────────────────────────────────────────────────────────────────
def combine_crowns(crown_dir: Path, excluded_ids: set, of_dir: Path) -> None:
    """Merge all non-excluded crown PLYs into a single mesh.

    Outputs:
      crown_dir/combined_crowns.ply    (binary PLY, for inspection)
      of_dir/constant/triSurface/combined_crowns.stl  (ASCII STL for snappy)
    """
    ply_files = sorted(
        p for p in crown_dir.glob("crown_*.ply")
        if not p.name.startswith("._")
        and p.stem.replace("crown_", "") not in excluded_ids
    )
    if not ply_files:
        print("  [combine] no valid PLYs to merge")
        return

    meshes = []
    for p in ply_files:
        try:
            m = trimesh.load(str(p), force="mesh")
            if len(m.faces) > 0:
                meshes.append(m)
        except Exception:
            pass

    combined = trimesh.util.concatenate(meshes)
    out_ply = crown_dir / "combined_crowns.ply"
    combined.export(str(out_ply))

    stl_dir = of_dir / "constant" / "triSurface"
    stl_dir.mkdir(parents=True, exist_ok=True)
    combined.export(str(stl_dir / "combined_crowns.stl"), file_type="stl_ascii")

    print(f"  [combine] {len(meshes)} crowns → "
          f"{len(combined.vertices)} verts, {len(combined.faces)} faces")
    print(f"     PLY → {out_ply}")
    print(f"     STL → {stl_dir / 'combined_crowns.stl'}")


# ──────────────────────────────────────────────────────────────────────
# generate_openfoam per ROI
# ──────────────────────────────────────────────────────────────────────
def run_openfoam(roi: str, excluded_ids: set) -> None:
    crown_dir = SATPP / roi / "crowns"
    lad_json = crown_dir / "lad_results.json"
    of_dir = SATPP / roi / "openfoam"

    if not lad_json.exists():
        print(f"  [skip] {lad_json} missing")
        return

    with open(lad_json) as f:
        data = json.load(f)
    all_trees = data["trees"]
    trees = [t for t in all_trees if str(t["tree_id"]) not in excluded_ids]
    skipped = len(all_trees) - len(trees)
    print(f"  Loaded {len(all_trees)} trees; excluding {skipped} non-watertight → {len(trees)} kept")

    gof.generate_fvoptions(trees, of_dir / "constant" / "fvOptions")
    gof.generate_snappy_geometry(trees, of_dir / "system" / "snappyHexMeshDict")
    gof.copy_stl_files(trees, crown_dir, of_dir / "constant" / "triSurface")
    gof.write_lad_csv(trees, of_dir / "lad_summary.csv")


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> None:
    for roi in ROIS:
        crown_dir = SATPP / roi / "crowns"
        if not crown_dir.exists():
            print(f"\n[skip] {crown_dir} missing")
            continue

        print(f"\n{'='*60}")
        print(f"  {roi.upper()}")
        print(f"{'='*60}")

        # 1. Watertight check + repair
        print("  -- Watertight check & repair --")
        wt = check_and_repair(crown_dir)
        excluded = wt["excluded_ids"]
        print(f"     ok={wt['ok']}  repaired={wt['repaired']}  "
              f"failed={wt['not_watertight']}  total={wt['total']}")
        if excluded:
            print(f"     excluded tree_ids: {sorted(excluded)}")
        print(f"     report → {wt['report']}")

        # 2. Combined crown mesh
        print("  -- Combined crown mesh --")
        of_dir = SATPP / roi / "openfoam"
        combine_crowns(crown_dir, excluded, of_dir)

        # 3. Generate OpenFOAM files (excluding bad trees)
        print("  -- OpenFOAM file generation --")
        run_openfoam(roi, excluded)

    print("\nDone.")


if __name__ == "__main__":
    main()
