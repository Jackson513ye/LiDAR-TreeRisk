"""
Default parameters for every pipeline step.

All values can be overridden at runtime via CLI flags or by passing a custom
``dict`` / ``SimpleNamespace`` to :func:`sat_pp.pipeline.run_pipeline`.
"""

from types import SimpleNamespace

# ---------- Step 1: Extract & tile-overlap dedup ----------
OVERLAP_DIST = 0.01              # m – within this = same point
MERGE_OVERLAP_THRESHOLD = 0.30   # merge if ≥30 % of smaller instance overlaps
CENTROID_SEARCH_RADIUS = 20.0    # m – bbox pre-filter
BBOX_BUFFER = 1.0                # m – bbox overlap buffer

# ---------- Step 2: 3DBAG building filter ----------
BUILDING_BUFFER = 1.0            # m – buffer around footprint polygons

# ---------- Step 3: Strong anchor detection ----------
ANCHOR_Z_LOW5_MAX = 7.0          # m – avg lowest 5 pts Z must be below this
ANCHOR_Z_RANGE_MIN = 4.0         # m – vertical extent must exceed this
ANCHOR_MIN_POINTS = 100          # minimum point count

# ---------- Step 4: Pole / wall filter (default OFF) ----------
POLE_CROWN_DIAM_MAX = 3.0
POLE_MID_SPAN_MAX = 1.0
POLE_Z_RANGE_MIN = 3.0
POLE_MAX_POINTS = 200

WALL_MIN_XY_MAX = 1.5
WALL_MID_MIN_SPAN_MAX = 0.5
WALL_Z_RANGE_MIN = 3.0
WALL_ASPECT_MAX = 0.5

# ---------- Step 5: Two-phase merge ----------
MERGE_HULL_BUFFER = 2.0          # m – convex hull expansion
MERGE_ANCHOR_DIST = 20.0         # m – phase A pre-filter
MERGE_NONANCHOR_DIST = 15.0      # m – phase B pre-filter
MERGE_SIZE_RATIO = 0.3           # phase B max size ratio

# ---------- Step 6: Cylinder matching ----------
MATCH_K = 3.0                    # m – max search radius
MATCH_MIN_FRAC = 0.10            # min fraction of instance pts in cylinder

# ---------- Step 7: PLY export ----------
PLY_N_SEGMENTS = 32              # cylinder mesh segments


def defaults() -> SimpleNamespace:
    """Return a namespace with all default parameter values."""
    import sat_pp.config as _m
    return SimpleNamespace(**{
        k: v for k, v in vars(_m).items()
        if k.isupper() and not k.startswith("_")
    })
