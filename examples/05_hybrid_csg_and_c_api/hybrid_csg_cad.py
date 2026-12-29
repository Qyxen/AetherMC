#!/usr/bin/env python3
"""Example 05a: Hybrid CSG + CAD Geometry (No CAD Graveyard Required).

Demonstrates nesting an ``<aether_universe>`` (loaded from a pure STL -> .amc
fuel sphere with NO graveyard volume) inside a native OpenMC CSG bounding box
with reflective/vacuum CSG walls!

Usage:
  OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
    python examples/05_hybrid_csg_and_c_api/hybrid_csg_cad.py [--plot-out hybrid.png]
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"


def make_sphere_stl(path: Path, radius: float, subdivisions: int = 3) -> None:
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

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                p = 0.5 * (np.array(vlist[a]) + np.array(vlist[b]))
                p /= np.linalg.norm(p)
                cache[key] = len(vlist)
                vlist.append(p.tolist())
            return cache[key]

        faces = [t for a, b, c in faces for t in (
            (a, mid(a, b), mid(c, a)), (b, mid(b, c), mid(a, b)),
            (c, mid(c, a), mid(b, c)), (mid(a, b), mid(b, c), mid(c, a)),
        )]
    v_arr = np.asarray(vlist, dtype=np.float64) * radius
    with open(path, "wb") as f:
        f.write(b"AetherMC Hybrid Sphere".ljust(80, b"\x00"))
        f.write(struct.pack("<I", len(faces)))
        for a, b, c in faces:
            t = v_arr[[a, b, c]]
            nrm = np.cross(t[1] - t[0], t[2] - t[0])
            if np.dot(nrm, t.mean(axis=0)) < 0.0:
                t = t[[0, 2, 1]]
                nrm = -nrm
            nrm /= np.linalg.norm(nrm)
            f.write(struct.pack("<3f", *nrm.astype(np.float32)))
            for v in t:
                f.write(struct.pack("<3f", *v.astype(np.float32)))
            f.write(struct.pack("<H", 0))


def plot_hybrid(eng: aethermc.Engine, keff: float, err: float, rate: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle

    res = 500
    xs = np.linspace(-22.0, 22.0, res)
    ys = np.linspace(-22.0, 22.0, res)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    vols = eng.find_volume_batch(pts).reshape(res, res)

    # 0 = outside CSG box, 1 = CSG water reflector, 2 = CAD HEU fuel sphere
    cls = np.zeros_like(vols)
    in_outer = (np.abs(X) <= 18.0) & (np.abs(Y) <= 18.0)
    in_inner = (np.abs(X) <= 12.0) & (np.abs(Y) <= 12.0)
    cls[in_outer] = 1
    cls[in_inner] = 3  # CAD universe void complement inside inner CSG box
    for i, v in enumerate(eng.volumes):
        if (v.material or "").lower() == "fuel":
            cls[in_inner & (vols == i)] = 2

    fig, ax = plt.subplots(figsize=(6.2, 6.5), dpi=180)
    cmap = ListedColormap(["#f8f9fa", "#4cc9f0", "#e63946", "#e9ecef"])
    ax.imshow(cls, origin="lower", extent=[-22, 22, -22, 22], cmap=cmap, vmin=0, vmax=3, aspect="equal")
    ax.add_patch(Rectangle((-12, -12), 24, 24, fill=False, edgecolor="#1d3557", lw=1.6, ls="--"))
    ax.add_patch(Rectangle((-18, -18), 36, 36, fill=False, edgecolor="#000000", lw=1.6))

    ax.set_xlabel("X [cm]", fontsize=10)
    ax.set_ylabel("Y [cm]", fontsize=10)
    ax.set_title(
        f"Hybrid CSG + CAD (<aether_universe> inside CSG Box)\n"
        f"k_eff = {keff:.5f} ± {err:.5f}  |  {rate:,.0f} p/s (Zero-MOAB)",
        fontsize=10.2,
        fontweight="bold",
    )
    handles = [
        Patch(facecolor="#e63946", edgecolor="#333", lw=0.6, label="CAD Fuel Sphere (STL → .amc, R = 10 cm)"),
        Patch(facecolor="#e9ecef", edgecolor="#1d3557", lw=0.9, ls="--", label="CAD Universe Box (±12 cm, CSG fill)"),
        Patch(facecolor="#4cc9f0", edgecolor="#000", lw=0.9, label="CSG H₂O Reflector (±18 cm, Vacuum BC)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, fontsize=8.3, frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved hybrid CSG+CAD plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid CSG + AetherMC CAD geometry example.")
    parser.add_argument("--openmc-bin", type=Path, default=DEFAULT_OPENMC_BIN)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args()

    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        sys.exit("Error: set OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml")

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        stl_path = d / "fuel_sphere.stl"
        amc_path = d / "fuel_sphere.amc"
        make_sphere_stl(stl_path, radius=10.0, subdivisions=3)

        # Notice auto_graveyard=False — CSG outer walls supply the vacuum boundary!
        eng = aethermc.from_stl({"fuel": stl_path}, auto_orient=True, auto_graveyard=False)
        eng.export_amc(amc_path)

        (d / "materials.xml").write_text("""<?xml version='1.0' encoding='utf-8'?>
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
""")
        # CSG root universe (id=0): inner box filled with AetherMC CAD universe (id=10),
        # surrounded by a native CSG water reflector with vacuum boundaries.
        (d / "geometry.xml").write_text(f"""<?xml version='1.0' encoding='utf-8'?>
<geometry>
  <surface id="1"  type="x-plane" coeffs="-12.0" />
  <surface id="2"  type="x-plane" coeffs="12.0" />
  <surface id="3"  type="y-plane" coeffs="-12.0" />
  <surface id="4"  type="y-plane" coeffs="12.0" />
  <surface id="5"  type="z-plane" coeffs="-12.0" />
  <surface id="6"  type="z-plane" coeffs="12.0" />

  <surface id="11" type="x-plane" coeffs="-18.0" boundary="vacuum" />
  <surface id="12" type="x-plane" coeffs="18.0"  boundary="vacuum" />
  <surface id="13" type="y-plane" coeffs="-18.0" boundary="vacuum" />
  <surface id="14" type="y-plane" coeffs="18.0"  boundary="vacuum" />
  <surface id="15" type="z-plane" coeffs="-18.0" boundary="vacuum" />
  <surface id="16" type="z-plane" coeffs="18.0"  boundary="vacuum" />

  <aether_universe id="10" filename="{amc_path}" auto_geom_ids="true" />

  <cell id="100" universe="0" fill="10" region="1 -2 3 -4 5 -6" />
  <cell id="101" universe="0" material="2" region="(11 -12 13 -14 15 -16) ~(1 -2 3 -4 5 -6)" />
</geometry>
""")
        (d / "settings.xml").write_text("""<?xml version='1.0' encoding='utf-8'?>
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
""")

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(args.threads)
        proc = subprocess.run(
            [str(args.openmc_bin), "-s", str(args.threads)],
            cwd=d,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        m_k = re.search(r"Combined k-effective\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", proc.stdout)
        m_r = re.search(r"Calculation Rate \(active\)\s*=\s*([0-9.eE+-]+)\s*particles/second", proc.stdout)
        lost = sum(1 for ln in proc.stdout.splitlines() if "marked as lost" in ln.lower())
        keff, err, rate = float(m_k.group(1)), float(m_k.group(2)), float(m_r.group(1))
        print(f"Hybrid CSG + CAD: k_eff = {keff:.5f} +/- {err:.5f} | {rate:,.0f} p/s | lost = {lost}")

        if args.plot_out is not None:
            plot_hybrid(eng, keff, err, rate, args.plot_out)


if __name__ == "__main__":
    main()
