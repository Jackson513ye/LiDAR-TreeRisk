"""
Filter an AHN LAZ file by classification codes.

Requires the ``pdal`` CLI.

Usage::

    from sat_pp.preprocess.filter_class import filter_classification

    filter_classification(
        input_laz="ahn5_research_area.laz",
        output_laz="ahn5_class1_2.laz",
        keep_classes=[1, 2],
    )
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


def _pdal_env() -> dict:
    env = os.environ.copy()
    homebrew_proj = "/opt/homebrew/share/proj"
    if os.path.isdir(homebrew_proj):
        env["PROJ_DATA"] = homebrew_proj
    return env


def filter_classification(
    input_laz: str,
    output_laz: str,
    keep_classes: list[int] | None = None,
) -> str:
    """Keep only points whose classification is in *keep_classes*.

    Parameters
    ----------
    input_laz : str
        Source LAZ/LAS file.
    output_laz : str
        Destination LAZ file.
    keep_classes : list[int], optional
        Classification codes to keep.  Default ``[1, 2]`` (unclassified +
        ground).

    Returns
    -------
    str
        Path to *output_laz*.
    """
    if keep_classes is None:
        keep_classes = [1, 2]

    env = _pdal_env()

    if not os.path.exists(input_laz):
        raise FileNotFoundError(input_laz)

    lo, hi = min(keep_classes), max(keep_classes)
    limits = f"Classification[{lo}:{hi}]"
    print(f"Filtering {input_laz} → {output_laz}")
    print(f"  Keeping classes: {keep_classes}  (PDAL limits: {limits})")

    pipeline = {
        "pipeline": [
            {"type": "readers.las", "filename": input_laz},
            {"type": "filters.range", "limits": limits},
            {
                "type": "writers.las",
                "filename": output_laz,
                "compression": "laszip",
                "minor_version": 4,
                "dataformat_id": 6,
            },
        ]
    }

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

    # verify
    info_result = subprocess.run(
        [
            "pdal", "info", "--stats", output_laz,
            "--filters.stats.dimensions=Classification",
            "--filters.stats.enumerate=Classification",
        ],
        env=env, capture_output=True, text=True,
    )
    d = json.loads(info_result.stdout)
    stat = d["stats"]["statistic"][0]
    print(f"  Result: {stat['count']:,} points")
    print(f"  Classes: {stat.get('values', 'N/A')}")
    return output_laz
