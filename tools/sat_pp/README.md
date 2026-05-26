# sat_pp — SegmentAnyTree Post-Processing Pipeline

> From SegmentAnyTree (SaT) LAZ output → matched individual-tree point clouds + structural parameters.

## Overview

**sat_pp** takes the raw instance-segmented point cloud produced by
[SegmentAnyTree](https://github.com/maciekwielgosz/SegmentAnyTree) and turns it
into a clean, per-tree dataset aligned with a municipal tree inventory.

```
SaT LAZ ──► Extract & Dedup ──► Building Filter ──► Anchor Detection
         ──► [Pole/Wall Filter] ──► Instance Merge ──► Tree Matching ──► Export
```

### Pipeline steps

| # | Step | Description |
|---|------|-------------|
| 1 | **Extract & Dedup** | Keep `PredSemantic=1, PredInstance>0` points; Union-Find merge of tile-overlap instances; mm-precision coordinate dedup |
| 2 | **3DBAG Building Filter** | Remove instances whose centroid falls inside LoD1.2 building footprints (+ 1 m buffer) |
| 3 | **Anchor Detection** | Tag strong anchors: lowest-5-pt Z < 7 m, Z range > 4 m, n ≥ 100 |
| 4 | **Pole/Wall Filter** *(optional)* | Remove thin shafts & narrow walls via mid-slice XY analysis |
| 5 | **Instance Merge** | Phase A: non-anchor → anchor (convex hull + 2 m buffer). Phase B: non-anchor ↔ non-anchor (size ratio < 0.3, iterative) |
| 6 | **Tree Matching** | Expanding-cylinder match against inventory positions (K = 3 m, min 10 % fraction) |
| 7 | **Export** | Matched LAZ, combined PLY, individual PLYs, search-cylinder mesh, summary |

### Pre-processing (optional)

| Module | Description |
|--------|-------------|
| `preprocess.clip_merge` | Clip AHN LAZ tiles to a research-area polygon and merge (requires PDAL CLI) |
| `preprocess.filter_class` | Keep only selected AHN classification codes (requires PDAL CLI) |

### Post-processing

| Module | Description |
|--------|-------------|
| `postprocess.height_dbh` | Per-tree height (top-5 % Z method) + inventory DBH → CSV |

## Installation

```bash
cd sat_pp
pip install -e .
```

### Dependencies

- Python ≥ 3.10
- numpy, scipy, laspy, lazrs, shapely

Optional (pre-processing only):
- PDAL CLI (`brew install pdal` / `apt install pdal`)

## Usage

### CLI

```bash
# Full pipeline
sat-pp \
    --sat-laz data/sat_output.laz \
    --bag-dir data/3DBAG \
    --tree-geojson data/trees.geojson \
    --results-dir output/

# With optional pole/wall filter
sat-pp --sat-laz ... --bag-dir ... --tree-geojson ... --enable-wallpole-filter
```

Or via `python -m`:

```bash
python -m sat_pp --sat-laz data/sat_output.laz ...
```

### Python API

```python
from sat_pp.pipeline import run_pipeline

run_pipeline(
    sat_laz="data/sat_output.laz",
    bag_dir="data/3DBAG",
    tree_geojson="data/trees.geojson",
    results_dir="output/",
)
```

### Pre-processing

```python
from sat_pp.preprocess.clip_merge import clip_and_merge
from sat_pp.preprocess.filter_class import filter_classification

# 1. Clip AHN tiles to ROI
clip_and_merge(
    tiles=["37FZ2_21.LAZ", "37FZ1_25.LAZ"],
    roi_geojson="researchArea_rd.geojson",
    output="ahn5_clipped.laz",
)

# 2. Keep only class 1 + 2
filter_classification(
    input_laz="ahn5_clipped.laz",
    output_laz="ahn5_class1_2.laz",
    keep_classes=[1, 2],
)
```

### Post-processing

```python
from sat_pp.postprocess.height_dbh import compute_height_dbh

compute_height_dbh(
    ply_path="output/matched_trees_all.ply",
    geojson_path="data/trees.geojson",
    output_csv="output/tree_height_dbh.csv",
)
```

## Input requirements

### SaT LAZ file

Must contain the extra dimensions `PredSemantic` (int) and `PredInstance` (int)
as produced by SegmentAnyTree. Tree points are expected to have
`PredSemantic = 1` and `PredInstance > 0`.

### 3DBAG directory

A directory containing sub-folders with OBJ files named `*-LoD12-3D.obj`.
Download tiles from [3DBAG](https://3dbag.nl/).

### Tree inventory GeoJSON

Each feature must have:
- `properties.ID` — unique integer tree identifier
- Coordinates in EPSG:28992 (RD New), either:
  - `properties.X` / `properties.Y`, **or**
  - `geometry.coordinates`

Supported optional fields: `BOOMSORTIMENT` / `BOOMSOORT_WETENSCHAPPELIJ` (species),
`AANLEGJAAR` / `LEEFTIJD` (age), `DIAMETER` / `STAMDIAMETERKLASSE` (DBH).

## Output files

| File | Description |
|------|-------------|
| `matched_trees.laz` | All matched points with `tree_id` and `instance_id` |
| `unmatched_instances.laz` | Left-over instances |
| `matched_trees_all.ply` | Combined PLY with colour, species index, age |
| `individual_trees/*.ply` | One PLY per matched tree |
| `search_cylinders.ply` | All search cylinders (green = matched, red = unmatched) |
| `unmatched_trees_cylinders.ply` | Unmatched cylinders only |
| `matching_summary.txt` | Match statistics and per-tree details |
| `species_index.txt` | Species name ↔ index mapping |

## Configuration

All default thresholds are in [`sat_pp/config.py`](sat_pp/config.py).
Key parameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `OVERLAP_DIST` | 0.01 m | Tile-overlap duplicate distance |
| `BUILDING_BUFFER` | 1.0 m | Buffer around 3DBAG footprints |
| `ANCHOR_Z_LOW5_MAX` | 7.0 m | Max avg Z of lowest 5 points for anchor |
| `ANCHOR_Z_RANGE_MIN` | 4.0 m | Min vertical extent for anchor |
| `ANCHOR_MIN_POINTS` | 100 | Min point count for anchor |
| `MERGE_HULL_BUFFER` | 2.0 m | Convex hull expansion for merge |
| `MERGE_SIZE_RATIO` | 0.3 | Max size ratio for Phase B merge |
| `MATCH_K` | 3.0 m | Max search cylinder radius |
| `MATCH_MIN_FRAC` | 0.10 | Min fraction of instance in cylinder |

## Package structure

```
sat_pp/
├── pyproject.toml
├── README.md
└── sat_pp/
    ├── __init__.py
    ├── __main__.py
    ├── cli.py               # CLI entry point
    ├── config.py             # Default parameters
    ├── io_utils.py           # LAZ / PLY I/O
    ├── geometry.py           # Instance stats, convex hull, cylinder mesh
    ├── pipeline.py           # Orchestrator
    ├── steps/
    │   ├── s1_extract.py     # Extract & tile-overlap dedup
    │   ├── s2_building.py    # 3DBAG building filter
    │   ├── s3_anchors.py     # Anchor detection
    │   ├── s4_wallpole.py    # Pole / wall filter
    │   ├── s5_merge.py       # Two-phase instance merge
    │   ├── s6_match.py       # Cylinder matching
    │   └── s7_export.py      # Export PLY / LAZ / summary
    ├── preprocess/
    │   ├── clip_merge.py     # PDAL: clip & merge LAZ tiles
    │   └── filter_class.py   # PDAL: classification filter
    └── postprocess/
        └── height_dbh.py     # Tree height + DBH → CSV
```

## License

MIT
