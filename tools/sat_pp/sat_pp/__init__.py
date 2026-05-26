"""
sat_pp — SegmentAnyTree Post-Processing Pipeline
=================================================

From SaT LAZ output → matched individual tree point clouds + structural
parameters (height, DBH, crown dimensions).

Typical usage via CLI::

    sat-pp --sat-laz data/sat_out.laz \\
           --bag-dir data/3DBAG \\
           --tree-geojson data/trees.geojson \\
           --results-dir output/

Or as a library::

    from sat_pp.pipeline import run_pipeline
    run_pipeline(sat_laz="data/sat_out.laz", ...)
"""

__version__ = "0.1.0"
