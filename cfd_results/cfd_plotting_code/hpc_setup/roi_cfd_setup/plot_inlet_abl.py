#!/usr/bin/env python3
"""
Extract inlet ABL profiles for each ROI and compare them with the corrected
OpenFOAM v2312 atmBoundaryLayer profile.

In v2312, atmBoundaryLayer height is relative to the inlet patch minimum z.
The corrected cases use ROI-specific Zref values:

    Zref = DTM_z_max - blockMesh_Zmin + 10 m

The physical target point is DTM_z_max + 10 m, where U should be 15.285 m/s
after rerunning simpleFoam.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROIS = (1, 2, 3)
ROI_INFO = {
    # (Xmin, blockMesh Zmin, DTM z_max, corrected Zref, label)
    1: (-765.504, -10.0, 2.888000011444092, 22.888000011444092, "roi1"),
    2: (-600.160, -8.0, 2.9539999961853027, 20.953999996185303, "roi2"),
    3: (-485.977, -4.0, 7.942999839782715, 21.942999839782715, "roi3"),
}

UREF, Z0, KAPPA = 15.285, 0.03, 0.41


def ustar(zref):
    return KAPPA * UREF / np.log((zref + Z0) / Z0)


def abl_log_abs_z(z_abs, zmin, zref):
    z_rel = np.maximum(z_abs - zmin, 0.0)
    return (ustar(zref) / KAPPA) * np.log((z_rel + Z0) / Z0)


def extract_inlet_profile(raw_path, Xmin, x_window=20.0, z_max=12.0):
    """Read raw cuttingPlane file and return (z_sorted, U_mean(z))
    for points within [Xmin, Xmin + x_window]."""
    data = np.loadtxt(raw_path, comments="#")
    x, y, z = data[:, 0], data[:, 1], data[:, 2]
    Ux, Uy, Uz = data[:, 3], data[:, 4], data[:, 5]
    Umag = np.sqrt(Ux**2 + Uy**2 + Uz**2)
    mask = (x >= Xmin - 0.5) & (x <= Xmin + x_window) & (z <= z_max)
    if mask.sum() == 0:
        # fall back: no exact inlet sample at y=0; widen
        mask = (x >= Xmin) & (x <= Xmin + x_window)
    return z[mask], Umag[mask], Ux[mask]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)

    colors = {"roi1": "tab:blue", "roi2": "tab:orange", "roi3": "tab:green"}

    for N in ROIS:
        Xmin, zmin, gZmax, zref, label = ROI_INFO[N]
        raw = (f"/scratch/hongyuye/roi{N}/openfoam/case_rot/"
               f"postProcessing/sampleDict/5000/U_verticalSlice_EW.raw")

        zz_abs = np.linspace(zmin + 0.001, gZmax + 16.0, 240)
        UU = abl_log_abs_z(zz_abs, zmin, zref)
        axes[0].plot(UU, zz_abs, "--", color=colors[f"roi{N}"], lw=2,
                     label=f"{label} analytical Zref={zref:.3f}")
        axes[1].plot(UU, zz_abs - gZmax, "--", color=colors[f"roi{N}"], lw=2,
                     label=f"{label} analytical Zref={zref:.3f}")
        axes[0].scatter([UREF], [gZmax + 10.0], color=colors[f"roi{N}"],
                        s=70, zorder=5)
        axes[1].scatter([UREF], [10.0], color=colors[f"roi{N}"],
                        s=70, zorder=5)

        if not os.path.exists(raw):
            print(f"[skip] {raw} missing")
            continue
        z, Umag, Ux = extract_inlet_profile(raw, Xmin, z_max=gZmax + 16.0)
        print(f"  roi{N}  inlet sample: {len(z)} pts, "
              f"z range [{z.min():.2f}, {z.max():.2f}]")
        # Bin by z and compute mean
        z_bins = np.linspace(zmin, gZmax + 16.0, 70)
        z_centres = 0.5 * (z_bins[:-1] + z_bins[1:])
        idx = np.digitize(z, z_bins) - 1
        Umean = np.full(z_centres.shape, np.nan)
        for i in range(len(z_centres)):
            sel = (idx == i)
            if sel.sum() > 0:
                Umean[i] = Umag[sel].mean()

        # Left plot: absolute z
        axes[0].plot(Umean, z_centres, "o-", color=colors[f"roi{N}"],
                     label=label, ms=5, lw=1.5)

        # Right plot: z above local "ground"
        z_above = z_centres - gZmax
        axes[1].plot(Umean, z_above, "o-", color=colors[f"roi{N}"],
                     label=f"{label} sampled",
                     ms=5, lw=1.5)

    axes[0].set_xlabel("|U|  (m/s)")
    axes[0].set_ylabel("z  (m, absolute / ROI-centred)")
    axes[0].set_title("Inlet ABL profile — absolute z")
    axes[0].set_ylim(-12, 25)
    axes[0].set_xlim(0, 20)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].axhline(10.0, ls=":", c="grey", lw=1)
    axes[1].axvline(UREF, ls=":", c="grey", lw=1)
    axes[1].set_xlabel("|U|  (m/s)")
    axes[1].set_ylabel("z above DTM z_max  (m)")
    axes[1].set_title("Inlet ABL profile — z above DTM z_max")
    axes[1].set_ylim(-12, 16)
    axes[1].set_xlim(0, 20)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Inlet ABL profile: simulated vs analytical log law\n"
                 f"(corrected target: U(DTM z_max + 10 m) = {UREF} m/s)",
                 fontsize=13)
    fig.tight_layout()
    out = "/scratch/hongyuye/roi_cfd_setup/inlet_abl_comparison.png"
    fig.savefig(out, dpi=150)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
