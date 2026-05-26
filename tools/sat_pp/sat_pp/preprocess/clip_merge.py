"""
Clip AHN LAZ tiles to a research-area polygon and merge them.

Requires the ``pdal`` CLI to be available on ``$PATH``.

Usage::

    from sat_pp.preprocess.clip_merge import clip_and_merge

    clip_and_merge(
        tiles=["37FZ2_21.LAZ", "37FZ1_25.LAZ"],
        roi_geojson="researchArea_rd.geojson",
        output="ahn5_research_area.laz",
    )
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


def _pdal_env() -> dict:
    """Return an env dict with ``PROJ_DATA`` set if the Homebrew PROJ is present."""
    env = os.environ.copy()
    homebrew_proj = "/opt/homebrew/share/proj"
    if os.path.isdir(homebrew_proj):
        env["PROJ_DATA"] = homebrew_proj
    return env


def _run_pdal(pipeline: dict, env: dict) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(pipeline, f)
        f.flush()
        pipe_file = f.name
    try:
        result = subprocess.run(
            ["pdal", "pipeline", pipe_file],
            env=env, capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"PDAL error: {result.stderr}", file=sys.stderr)
            raise RuntimeError(result.stderr)
    finally:
        os.unlink(pipe_file)


def _point_count(laz_path: str, env: dict) -> int:
    result = subprocess.run(
        ["pdal", "info", "--summary", laz_path],
        env=env, capture_output=True, text=True,
    )
    data = json.loads(result.stdout)
    return int(data.get("summary", {}).get("num_points", 0))


def clip_and_merge(
    tiles: list[str],
    roi_geojson: str,
    output: str,
    *,
    crs: str = "EPSG:28992",
) -> str:
    """Clip *tiles* to the ROI polygon in *roi_geojson* and merge into *output*.

    Parameters
    ----------
    tiles : list[str]
        Paths to input LAZ / LAS files.
    roi_geojson : str
        GeoJSON file with a single polygon feature (in CRS matching the tiles).
    output : str
        Output LAZ path.
    crs : str
        Coordinate reference system label (for informational printing only).

    Returns
    -------
    str
        Path to the merged output LAZ.
    """
    env = _pdal_env()

    # ---- load ROI polygon as WKT ----
    with open(roi_geojson) as f:
        d = json.load(f)
    coords = d["features"][0]["geometry"]["coordinates"][0]
    wkt = "POLYGON((" + ", ".join(f"{c[0]} {c[1]}" for c in coords) + "))"
    print(f"ROI polygon: {len(coords)} vertices  CRS={crs}")

    # ---- clip each tile ----
    clipped: list[str] = []
    for src in tiles:
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        dst = os.path.join(
            os.path.dirname(output) or ".",
            f"_clip_{os.path.basename(src).replace('.LAZ', '.laz')}",
        )
        print(f"  Clipping {src} → {dst} ...")
        pipeline = {
            "pipeline": [
                {"type": "readers.las", "filename": src},
                {"type": "filters.crop", "polygon": wkt},
                {
                    "type": "writers.las",
                    "filename": dst,
                    "compression": "laszip",
                    "minor_version": 4,
                    "dataformat_id": 6,
                },
            ]
        }
        _run_pdal(pipeline, env)
        n = _point_count(dst, env)
        print(f"    → {n:,} points")
        clipped.append(dst)

    # ---- merge ----
    print(f"  Merging {len(clipped)} files → {output} ...")
    readers = [{"type": "readers.las", "filename": c} for c in clipped]
    merge_pipeline = {
        "pipeline": readers + [
            {"type": "filters.merge"},
            {
                "type": "writers.las",
                "filename": output,
                "compression": "laszip",
                "minor_version": 4,
                "dataformat_id": 6,
            },
        ]
    }
    _run_pdal(merge_pipeline, env)
    n = _point_count(output, env)
    print(f"  Done! {output} — {n:,} points total")

    # clean up intermediates
    for c in clipped:
        os.remove(c)

    return output
