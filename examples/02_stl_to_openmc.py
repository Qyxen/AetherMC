#!/usr/bin/env python3
"""Example 02: Pure Multi-Part .stl Assembly -> Zero-MOAB OpenMC Eigenvalue.

Demonstrates a complete CAD-to-OpenMC workflow with ZERO MOAB, ZERO DAGMC,
and ZERO .h5m files:
  1. Generate two watertight binary .stl parts (HEU fuel sphere + H2O reflector)
  2. Stitch shared conformal faces + auto-graveyard via ``aethermc.from_stl()``
  3. Export a compact ``.amc`` binary geometry container
  4. Run zero-MOAB OpenMC using ``<aether_universe filename="...amc" />``
  5. Compare k_eff side-by-side against an analytic OpenMC CSG reference
  6. Optionally render a 2D equatorial cross-section plot

Usage:
  OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
    python examples/02_stl_to_openmc.py [--plot-out stl_slice.png]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    """Write an (N, 3, 3) array of triangles to a binary STL file."""
    with open(path, "wb") as f:
        f.write(b"AetherMC Example 02 STL".ljust(80, b"\x00"))
        f.write(struct.pack("<I", tris.shape[0]))
        for t in tris:
            nrm = np.cross(t[1] - t[0], t[2] - t[0])
            ln = np.linalg.norm(nrm)
            if ln > 0.0:
                nrm = nrm / ln
            f.write(struct.pack("<3f", *nrm.astype(np.float32)))
            for v in t:
                f.write(struct.pack("<3f", *v.astype(np.float32)))
            f.write(struct.pack("<H", 0))


def icosphere_tris(radius: float, subdivisions: int = 3) -> np.ndarray:
    """Generate a watertight outward-oriented triangulated sphere."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    vlist = verts.tolist()
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = 0.5 * (np.array(vlist[a]) + np.array(vlist[b]))
                p /= np.linalg.norm(p)
                cache[key] = len(vlist)
                vlist.append(p.tolist())
            return cache[key]

        nxt = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            nxt.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = nxt

    v_arr = np.asarray(vlist, dtype=np.float64) * radius
    tris = np.empty((len(faces), 3, 3), dtype=np.float64)
    for i, (a, b, c) in enumerate(faces):
        t = v_arr[[a, b, c]]
        if np.dot(np.cross(t[1] - t[0], t[2] - t[0]), t.mean(axis=0)) < 0.0:
            t = t[[0, 2, 1]]
        tris[i] = t
    return tris


def run_openmc(openmc_bin: Path, run_dir: Path, threads: int) -> tuple[float, float, float, int]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    proc = subprocess.run(
        [str(openmc_bin), "-s", str(threads)],
        cwd=run_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    m_k = re.search(r"Combined k-effective\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    m_r = re.search(r"Calculation Rate \(active\)\s*=\s*([0-9.eE+-]+)\s*particles/second", out)
    lost = sum(1 for ln in out.splitlines() if "marked as lost" in ln.lower())
    return float(m_k.group(1)), float(m_k.group(2)), float(m_r.group(1)), lost


def plot_stl_slice(eng: aethermc.Engine, k_amc: float, err_amc: float, k_csg: float, err_csg: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    res = 500
    xs = np.linspace(-26.0, 26.0, res)
    ys = np.linspace(-26.0, 26.0, res)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    vols = eng.find_volume_batch(pts).reshape(res, res)

    # Color map: 0=void/graveyard, 1=fuel, 2=water
    cls = np.zeros_like(vols)
    for i, v in enumerate(eng.volumes):
        m = (v.material or "").lower()
        if m == "fuel":
            cls[vols == i] = 1
        elif m == "water":
            cls[vols == i] = 2

    fig, ax = plt.subplots(figsize=(6.2, 6.4), dpi=180)
    cmap = ListedColormap(["#f1f3f5", "#e63946", "#4cc9f0"])
    ax.imshow(cls, origin="lower", extent=[-26, 26, -26, 26], cmap=cmap, vmin=0, vmax=2, aspect="equal")

    # Overlay exact analytic reference circles
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.plot(12.0 * np.cos(theta), 12.0 * np.sin(theta), "k--", lw=0.8, alpha=0.65)
    ax.plot(20.0 * np.cos(theta), 20.0 * np.sin(theta), "k--", lw=0.8, alpha=0.65)

    ax.set_xlabel("X [cm]", fontsize=10)
    ax.set_ylabel("Y [cm]", fontsize=10)
    ax.set_title(
        f"STL → .amc Water-Reflected HEU Sphere (Z = 0)\n"
        f"AetherMC: k = {k_amc:.5f} ± {err_amc:.5f}  |  CSG Ref: k = {k_csg:.5f} ± {err_csg:.5f}",
        fontsize=10,
        fontweight="bold",
    )
    handles = [
        Patch(facecolor="#e63946", edgecolor="#333", lw=0.6, label="HEU Fuel (R = 12 cm, STL)"),
        Patch(facecolor="#4cc9f0", edgecolor="#333", lw=0.6, label="H₂O Reflector (R = 20 cm, STL)"),
        Patch(facecolor="#f1f3f5", edgecolor="#333", lw=0.6, label="Void / Auto-Graveyard"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.3, frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved STL slice plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure STL -> .amc -> zero-MOAB OpenMC example.")
    parser.add_argument("--openmc-bin", type=Path, default=DEFAULT_OPENMC_BIN)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args()

    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        sys.exit("Error: set OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml")

    r_fuel, r_refl = 12.0, 20.0
    mats_xml = """<?xml version='1.0' encoding='utf-8'?>
<materials>
  <material id="1" name="fuel">
    <density units="g/cm3" value="18.74"/>
    <nuclide ao="0.935" name="U235"/>
    <nuclide ao="0.065" name="U238"/>
  </material>
  <material id="2" name="water">
    <density units="g/cm3" value="1.0"/>
    <nuclide ao="2.0" name="H1"/>
    <nuclide ao="1.0" name="O16"/>
  </material>
</materials>
"""
    settings_xml = """<?xml version='1.0' encoding='utf-8'?>
<settings>
  <run_mode>eigenvalue</run_mode>
  <particles>10000</particles>
  <batches>30</batches>
  <inactive>5</inactive>
  <seed>42</seed>
  <source strength="1.0">
    <space type="point"><parameters>0 0 0</parameters></space>
  </source>
</settings>
"""

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        fuel_stl = td_path / "fuel.stl"
        water_stl = td_path / "water.stl"

        # 1. Write two separate binary STL parts (outer reflector shell has inner cavity)
        fuel_tris = icosphere_tris(r_fuel, subdivisions=3)
        outer_tris = icosphere_tris(r_refl, subdivisions=3)
        inner_cavity = fuel_tris[:, [0, 2, 1], :]
        write_binary_stl(fuel_stl, fuel_tris)
        write_binary_stl(water_stl, np.concatenate([outer_tris, inner_cavity], axis=0))

        # 2. Weld vertices, stitch shared fuel/water surface, add graveyard, export .amc
        eng = aethermc.from_stl(
            {"fuel": fuel_stl, "water": water_stl},
            auto_orient=True,
            auto_graveyard=True,
            graveyard_padding=5.0,
        )
        amc_path = td_path / "reflected_sphere.amc"
        eng.export_amc(amc_path)
        st = eng.stats()
        print(f"Assembled STL -> {amc_path.name} ({amc_path.stat().st_size / 1024:.1f} KB): "
              f"{st.num_volumes} vols, {st.num_surfaces} stitched surfs, {st.num_unique_tris:,} unique tris")

        # 3. Run zero-MOAB OpenMC with <aether_universe>
        amc_dir = td_path / "run_aether"
        amc_dir.mkdir()
        (amc_dir / "materials.xml").write_text(mats_xml)
        (amc_dir / "settings.xml").write_text(settings_xml)
        (amc_dir / "geometry.xml").write_text(
            f"<geometry><aether_universe id=\"1\" filename=\"{amc_path}\" /></geometry>\n"
        )
        k_amc, err_amc, rate_amc, lost_amc = run_openmc(args.openmc_bin, amc_dir, args.threads)

        # 4. Run analytic OpenMC CSG reference
        csg_dir = td_path / "run_csg"
        csg_dir.mkdir()
        (csg_dir / "materials.xml").write_text(mats_xml)
        (csg_dir / "settings.xml").write_text(settings_xml)
        (csg_dir / "geometry.xml").write_text(
            f"<geometry>\n"
            f"  <surface id=\"1\" type=\"sphere\" coeffs=\"0 0 0 {r_fuel}\" />\n"
            f"  <surface id=\"2\" type=\"sphere\" coeffs=\"0 0 0 {r_refl}\" boundary=\"vacuum\" />\n"
            f"  <cell id=\"1\" material=\"1\" region=\"-1\" />\n"
            f"  <cell id=\"2\" material=\"2\" region=\"1 -2\" />\n"
            f"</geometry>\n"
        )
        k_csg, err_csg, rate_csg, lost_csg = run_openmc(args.openmc_bin, csg_dir, args.threads)

        print(f"\nAetherMC (STL->.amc): k_eff = {k_amc:.5f} +/- {err_amc:.5f} | "
              f"{rate_amc:,.0f} p/s | lost = {lost_amc}")
        print(f"Analytic CSG Ref:     k_eff = {k_csg:.5f} +/- {err_csg:.5f} | "
              f"{rate_csg:,.0f} p/s | lost = {lost_csg}")
        print(f"Tessellation delta:   {k_amc - k_csg:+.5f} (subdiv=3 icosphere volume ratio ~ 0.992)")

        if args.plot_out is not None:
            plot_stl_slice(eng, k_amc, err_amc, k_csg, err_csg, args.plot_out)


if __name__ == "__main__":
    main()
