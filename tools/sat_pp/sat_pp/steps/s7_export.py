"""
Step 7 — Export matched / unmatched LAZ, combined & individual PLY files,
search cylinder meshes, and matching summary.
"""

from __future__ import annotations

import datetime
import os
import time

import numpy as np

from sat_pp import config as C
from sat_pp.geometry import make_cylinder_mesh
from sat_pp.io_utils import ensure_dir, save_laz, write_ply_ascii, write_ply_points


# ------------------------------------------------------------------
# Field-name helpers (support multiple inventories)
# ------------------------------------------------------------------

def _get_species(props: dict) -> str:
    for key in ("BOOMSOORT_WETENSCHAPPELIJ", "BOOMSORTIMENT", "GESLACHT"):
        if key in props and props[key]:
            return props[key]
    return "Unknown"


def _get_age(props: dict) -> int:
    for key in ("LEEFTIJD", "AANLEGJAAR"):
        if key in props and props[key] is not None:
            val = props[key]
            if key == "AANLEGJAAR":
                return datetime.date.today().year - int(val)
            return int(val)
    return 0


# ------------------------------------------------------------------
# Main export function
# ------------------------------------------------------------------

def export(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    inst: np.ndarray,
    results_dir: str,
    tree_ids: np.ndarray,
    tree_x: np.ndarray,
    tree_y: np.ndarray,
    tree_props_list: list[dict],
    radii: np.ndarray,
    inst_to_tree: dict,
    tree_to_insts: dict,
    matched_trees: set,
    unmatched_trees: set,
    inst_sizes: dict,
) -> None:
    """Write all output files to *results_dir*."""
    print("\n" + "=" * 60)
    print("STEP 7: Export results")
    print("=" * 60)
    t = time.time()
    ensure_dir(results_dir)
    n_trees = len(tree_ids)

    # ---- 7a: matched / unmatched LAZ ----
    tree_id_arr = np.zeros(len(x), dtype=np.int32)
    matched_mask = np.zeros(len(x), dtype=bool)

    for inst_id, tree_idx in inst_to_tree.items():
        imask = inst == inst_id
        tree_id_arr[imask] = int(tree_ids[tree_idx])
        matched_mask[imask] = True

    xm, ym, zm = x[matched_mask], y[matched_mask], z[matched_mask]
    im, tm = inst[matched_mask], tree_id_arr[matched_mask]

    laz_path = os.path.join(results_dir, "matched_trees.laz")
    save_laz(
        laz_path,
        xm, ym, zm,
        [
            ("instance_id", np.uint32, im.astype(np.uint32)),
            ("tree_id", np.int32, tm),
        ],
    )
    print(f"  Saved {laz_path} ({len(xm):,} pts, {len(matched_trees)} trees)")

    unmatched_mask = ~matched_mask
    if unmatched_mask.sum() > 0:
        xu, yu, zu, iu = (
            x[unmatched_mask], y[unmatched_mask],
            z[unmatched_mask], inst[unmatched_mask],
        )
        ulaz_path = os.path.join(results_dir, "unmatched_instances.laz")
        save_laz(ulaz_path, xu, yu, zu, [
            ("instance_id", np.uint32, iu.astype(np.uint32)),
        ])
        print(f"  Saved {ulaz_path} ({len(xu):,} pts)")

    # ---- 7b: combined PLY with attributes ----
    unique_tree_ids = sorted(int(t_) for t_ in np.unique(tm))
    tree_props_map: dict[int, dict] = {}
    for feat_props in tree_props_list:
        tree_props_map[int(feat_props["ID"])] = feat_props

    species_set = sorted(
        set(_get_species(tree_props_map.get(tid, {})) for tid in unique_tree_ids)
    )
    species_to_idx = {s: i for i, s in enumerate(species_set)}

    np.random.seed(123)
    tid_color = {
        tid: np.random.randint(40, 255, size=3, dtype=np.uint8)
        for tid in unique_tree_ids
    }

    red = np.zeros(len(xm), dtype=np.uint8)
    green = np.zeros(len(xm), dtype=np.uint8)
    blue = np.zeros(len(xm), dtype=np.uint8)
    leeftijd_arr = np.zeros(len(xm), dtype=np.int16)
    species_idx_arr = np.zeros(len(xm), dtype=np.int16)

    for tid in unique_tree_ids:
        mask = tm == tid
        c = tid_color[tid]
        red[mask], green[mask], blue[mask] = c[0], c[1], c[2]
        props = tree_props_map.get(tid, {})
        leeftijd_arr[mask] = _get_age(props)
        sp = _get_species(props)
        species_idx_arr[mask] = species_to_idx.get(sp, 0)

    colors = np.column_stack([red, green, blue])
    ply_all_path = os.path.join(results_dir, "matched_trees_all.ply")
    write_ply_points(
        ply_all_path, xm, ym, zm,
        colors=colors,
        extra_fields=[
            ("tree_id", "int", tm),
            ("instance_id", "int", im),
            ("leeftijd", "short", leeftijd_arr),
            ("species_idx", "short", species_idx_arr),
        ],
    )
    print(f"  Saved {ply_all_path} ({len(xm):,} pts)")

    # species index
    sp_path = os.path.join(results_dir, "species_index.txt")
    with open(sp_path, "w") as f:
        for sp, idx in sorted(species_to_idx.items(), key=lambda kv: kv[1]):
            f.write(f"{idx}\t{sp}\n")
    print(f"  Saved {sp_path} ({len(species_set)} species)")

    # ---- 7c: individual tree PLYs ----
    ind_dir = os.path.join(results_dir, "individual_trees")
    ensure_dir(ind_dir)

    for ti, tid in enumerate(unique_tree_ids):
        mask = tm == tid
        tx_, ty_, tz_ = xm[mask], ym[mask], zm[mask]
        tr, tg, tb = red[mask], green[mask], blue[mask]
        t_inst = im[mask]
        n = len(tx_)

        props = tree_props_map.get(tid, {})
        species = _get_species(props)
        age = _get_age(props)
        diam_class = props.get("STAMDIAMETERKLASSE", props.get("DIAMETER", "Unknown"))
        boomnr = props.get("BOOMNUMMER", props.get("ID", 0))
        sp_short = species.replace(" ", "_").replace("'", "")[:30]
        fname = f"tree_{tid}_{boomnr}_{sp_short}.ply"

        t_colors = np.column_stack([tr, tg, tb])
        write_ply_points(
            os.path.join(ind_dir, fname),
            tx_, ty_, tz_,
            colors=t_colors,
            extra_fields=[("instance_id", "int", t_inst)],
            comments=[
                f"tree_id {tid}",
                f"species {species}",
                f"leeftijd {age}",
                f"stamdiameter {diam_class}",
                f"n_instances {len(np.unique(t_inst))}",
            ],
        )

        if (ti + 1) % 100 == 0:
            print(f"    {ti + 1}/{len(unique_tree_ids)} trees exported")

    print(f"  Saved {len(unique_tree_ids)} individual PLYs to {ind_dir}/")

    # ---- 7d: search cylinder meshes ----
    z_floor = float(z.min()) - 1.0
    z_ceil = float(z.max()) + 1.0

    all_v, all_f, all_c = [], [], []
    offset = 0

    np.random.seed(42)
    for ti in range(n_trees):
        if ti in matched_trees:
            color = np.array(
                [np.random.randint(30, 80),
                 np.random.randint(150, 255),
                 np.random.randint(30, 80)],
                dtype=np.uint8,
            )
        else:
            color = np.array(
                [np.random.randint(200, 255),
                 np.random.randint(30, 80),
                 np.random.randint(30, 80)],
                dtype=np.uint8,
            )

        v, f, c = make_cylinder_mesh(
            tree_x[ti], tree_y[ti], radii[ti],
            z_floor, z_ceil, C.PLY_N_SEGMENTS, color, offset,
        )
        all_v.append(v)
        all_f.append(f)
        all_c.append(c)
        offset += len(v)

    all_v_arr = np.vstack(all_v)
    all_f_arr = np.vstack(all_f)
    all_c_arr = np.vstack(all_c)
    cyl_path = os.path.join(results_dir, "search_cylinders.ply")
    write_ply_ascii(cyl_path, all_v_arr, all_f_arr, all_c_arr)
    print(f"  Saved {cyl_path} ({n_trees} cylinders)")

    # unmatched only
    if unmatched_trees:
        um_v, um_f, um_c = [], [], []
        um_offset = 0
        for ti in sorted(unmatched_trees):
            color = np.array([255, 60, 60], dtype=np.uint8)
            v, f, c = make_cylinder_mesh(
                tree_x[ti], tree_y[ti], radii[ti],
                z_floor, z_ceil, C.PLY_N_SEGMENTS, color, um_offset,
            )
            um_v.append(v)
            um_f.append(f)
            um_c.append(c)
            um_offset += len(v)
        um_v_arr = np.vstack(um_v)
        um_f_arr = np.vstack(um_f)
        um_c_arr = np.vstack(um_c)
        um_path = os.path.join(results_dir, "unmatched_trees_cylinders.ply")
        write_ply_ascii(um_path, um_v_arr, um_f_arr, um_c_arr)
        print(f"  Saved {um_path} ({len(unmatched_trees)} cylinders)")

    # ---- 7e: matching summary ----
    summary = []
    summary.append(f"Parameters: K={C.MATCH_K}m, MIN_FRAC={C.MATCH_MIN_FRAC}")
    summary.append(f"Trees: {n_trees}")
    summary.append(
        f"Matched trees: {len(matched_trees)} / {n_trees} "
        f"({len(matched_trees) / n_trees * 100:.1f}%)"
    )
    summary.append(f"Matched instances: {len(inst_to_tree)}")
    summary.append(f"Unmatched trees: {len(unmatched_trees)}")
    summary.append("")
    summary.append("Instances per tree:")
    insts_per = [len(v) for v in tree_to_insts.values()]
    for cnt in sorted(set(insts_per)):
        summary.append(f"  {cnt}: {insts_per.count(cnt)} trees")
    summary.append("")
    summary.append("Match details (tree_ID → instance_IDs):")
    for ti in sorted(tree_to_insts.keys()):
        tid = tree_ids[ti]
        ilist = tree_to_insts[ti]
        isizes = [inst_sizes.get(i, 0) for i in ilist]
        items = sorted(zip(ilist, isizes), key=lambda p: -p[1])
        desc = ", ".join(f"{iid}({sz}pts)" for iid, sz in items)
        summary.append(f"  ID={tid}: {desc}")

    summary_path = os.path.join(results_dir, "matching_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary))
    print(f"  Saved {summary_path}")

    print(f"  Step 7 time: {time.time() - t:.1f}s")
