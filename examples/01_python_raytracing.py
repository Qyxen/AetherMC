#!/usr/bin/env python3
"""Example 01: Standalone Python Ray Tracing, Geometry Inspection & Slice Plotting.

Demonstrates AetherMC's pure-Python + C++ engine with zero MOAB/DAGMC:
  1. Loading a CAD file (.h5m, .amc, or .stl) via ``aethermc.load()``
  2. Inspecting acceleration stats (BVH8, convex fast path, CSDF coverage, memory)
  3. Exact volume & surface-area measurement (divergence theorem)
  4. Single-ray and OpenMP-parallel 500k-ray batch tracing (``ray_fire_batch``)
  5. High-resolution 2D CAD cross-section rasterization via ``find_volume_batch``

Usage:
  python examples/01_python_raytracing.py [model.h5m] [--plot-out slice.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO_ROOT / "bench_models" / "tokamak_blanket.h5m"


def plot_slice(eng: aethermc.Engine, out_path: Path, res: int = 600) -> None:
    """Render a crisp 2D poloidal (X-Z) cross-section using find_volume_batch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    # Compute bounding box over non-graveyard, non-complement volumes
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for i, v in enumerate(eng.volumes):
        if v.is_graveyard or v.is_implicit_complement:
            continue
        vmin, vmax = eng.volume_bbox(i)
        lo = np.minimum(lo, vmin)
        hi = np.maximum(hi, vmax)

    pad = 0.08 * np.maximum(hi - lo, 1.0)
    xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], res)
    zs = np.linspace(lo[2] - pad[2], hi[2] + pad[2], res)
    X, Z = np.meshgrid(xs, zs)
    pts = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])

    t0 = time.perf_counter()
    vols = eng.find_volume_batch(pts).reshape(res, res)
    dt_ms = (time.perf_counter() - t0) * 1e3
    print(f"Rasterized {res}x{res} ({pts.shape[0]:,} pts) slice in {dt_ms:.1f} ms "
          f"({pts.shape[0] / (dt_ms * 1e-3) / 1e6:.1f} Mpts/s)")

    # Map volume index -> material color index
    mat_palette = {
        "tungsten": "#e76f51",
        "lipb": "#2a9d8f",
        "steel": "#457b9d",
        "uo2": "#d62828",
        "zircaloy": "#8d99ae",
        "water": "#4cc9f0",
        "graphite": "#495057",
        "helium": "#e9c46a",
        "void": "#f8f9fa",
        "graveyard": "#e9ecef",
    }
    fallback_colors = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#6d597a"]

    mat_names: list[str] = []
    vol_to_cls = np.zeros(len(eng.volumes) + 1, dtype=np.int32)
    for i, v in enumerate(eng.volumes):
        m = (v.material or "void").lower()
        if v.is_implicit_complement or m in ("void", "vacuum", "graveyard"):
            m = "void"
        if m not in mat_names:
            mat_names.append(m)
        vol_to_cls[i] = mat_names.index(m)
    vol_to_cls[-1] = mat_names.index("void") if "void" in mat_names else 0

    img = vol_to_cls[np.where(vols >= 0, vols, -1)]
    colors = [
        mat_palette.get(m, fallback_colors[idx % len(fallback_colors)])
        for idx, m in enumerate(mat_names)
    ]

    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=180)
    ax.imshow(
        img,
        origin="lower",
        extent=[xs[0], xs[-1], zs[0], zs[-1]],
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=max(len(colors) - 1, 1),
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xlabel("X [cm]", fontsize=10)
    ax.set_ylabel("Z [cm]", fontsize=10)
    ax.set_title(
        f"AetherMC Poloidal Cross-Section (Y = 0) — {res}×{res} Rasterized in {dt_ms:.1f} ms",
        fontsize=11,
        fontweight="bold",
    )
    legend_handles = [
        Patch(facecolor=colors[i], edgecolor="#333333", linewidth=0.6, label=mat_names[i])
        for i in range(len(mat_names))
    ]
    ax.legend(handles=legend_handles, loc="upper right", framealpha=0.92, fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved slice plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone AetherMC Python ray-tracing example.")
    parser.add_argument("model", nargs="?", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--n-rays", type=int, default=500_000)
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args()

    # 1. Load geometry (pure HDF5 for .h5m, zero MOAB/DAGMC)
    eng = aethermc.load(args.model)
    st = eng.stats()
    csdf_pct = 100.0 * st.csdf_interior_voxels / max(st.csdf_total_voxels, 1)

    print(f"Model:    {args.model.name}")
    print(f"Topology: {st.num_volumes} volumes, {st.num_surfaces} surfaces, {st.num_unique_tris:,} unique triangles")
    print(f"Accel:    BVH8={st.num_bvh_volumes}, convex={st.num_convex_volumes}, "
          f"CSDF={st.csdf_shape[0]}x{st.csdf_shape[1]}x{st.csdf_shape[2]} ({csdf_pct:.1f}% interior)")
    print(f"Build:    {st.build_time_total_ms:.1f} ms | Memory: {st.memory_bytes / (1024**2):.2f} MB\n")

    # 2. Exact volume & surface area measurement
    print("Volume summary (first 6 volumes):")
    for i, v in enumerate(eng.volumes[:6]):
        vol_cm3 = eng.measure_volume(i)
        tag = " [IC]" if v.is_implicit_complement else (" [graveyard]" if v.is_graveyard else "")
        print(f"  vol[{i:2d}] id={v.global_id:3d}  mat={v.material or 'void':<10s}  V={vol_cm3:14.2f} cm^3{tag}")

    # 3. Single-ray query & surface crossing trace
    origin = np.array([620.0, 0.0, 0.0]) if "tokamak" in args.model.name.lower() else np.array([0.0, 0.0, 0.0])
    direction = np.array([1.0, 0.0, 0.0])
    vol = eng.find_volume(origin, direction)
    print(f"\nRay trace from {origin.tolist()} along +X (start vol={vol}, mat={eng.volumes[vol].material}):")
    pos = origin.copy()
    excl_tri = -1
    for step in range(4):
        hit = eng.ray_fire(vol, pos, direction, exclude_tri_id=excl_tri)
        if hit.surf_idx < 0:
            break
        pos = pos + hit.dist * direction
        nxt_mat = eng.volumes[hit.next_vol_idx].material if hit.next_vol_idx >= 0 else "none"
        print(f"  step {step + 1}: d={hit.dist:8.3f} cm -> surf={hit.surf_idx:2d} -> "
              f"next_vol={hit.next_vol_idx:2d} ({nxt_mat})")
        if hit.next_vol_idx < 0 or eng.volumes[hit.next_vol_idx].is_graveyard:
            break
        vol = hit.next_vol_idx
        excl_tri = hit.tri_id

    # 4. OpenMP-parallel batch ray-fire throughput test
    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(args.n_rays, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    orgs = np.broadcast_to(origin, (args.n_rays, 3)).copy()
    start_vol = eng.find_volume(origin)
    v_ids = np.full(args.n_rays, start_vol, dtype=np.int32)

    t0 = time.perf_counter()
    dists, surfs, _, _ = eng.ray_fire_batch(v_ids, orgs, dirs)
    dt = time.perf_counter() - t0
    n_hits = int(np.sum(surfs >= 0))
    print(f"\nBatch ray_fire ({args.n_rays:,} rays, OpenMP): {dt * 1e3:.2f} ms -> "
          f"{args.n_rays / dt / 1e6:.2f} Mray/s (hits={n_hits:,}/{args.n_rays:,}, "
          f"mean dist={np.mean(dists[surfs >= 0]):.2f} cm)")

    if args.plot_out is not None:
        plot_slice(eng, args.plot_out)


if __name__ == "__main__":
    main()
