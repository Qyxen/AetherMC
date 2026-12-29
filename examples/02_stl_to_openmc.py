#!/usr/bin/env python3
"""Example 02: Pure Multi-Part .stl Assembly -> Zero-MOAB OpenMC Eigenvalue.

Demonstrates a complete CAD-to-OpenMC workflow with ZERO MOAB, ZERO DAGMC,
and ZERO .h5m files using pre-generated binary STL parts in ``examples/data/``:
  1. Load ``fuel.stl`` (R = 12 cm) and ``water.stl`` (R = 20 cm shell)
  2. Weld vertices, stitch conformal shared faces, and add an auto-graveyard
     via ``aethermc.from_stl()``
  3. Export a compact ``.amc`` binary geometry container
  4. Run zero-MOAB OpenMC using ``<aether_universe filename="...amc" />``
  5. Compare k_eff side-by-side against an analytic OpenMC CSG reference

Usage:
  OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
    python examples/02_stl_to_openmc.py [--plot-out stl_slice.png]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"
DEFAULT_STL_DIR = REPO_ROOT / "examples" / "data" / "reflected_sphere"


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
    X, Y = np.meshgrid(xs, xs)
    vols = eng.find_volume_batch(np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])).reshape(res, res)

    cls = np.zeros_like(vols)
    for i, v in enumerate(eng.volumes):
        m = (v.material or "").lower()
        if m == "fuel":
            cls[vols == i] = 1
        elif m == "water":
            cls[vols == i] = 2

    fig, ax = plt.subplots(figsize=(6.2, 6.4), dpi=180)
    ax.imshow(cls, origin="lower", extent=[-26, 26, -26, 26], cmap=ListedColormap(["#f1f3f5", "#e63946", "#4cc9f0"]), vmin=0, vmax=2, aspect="equal")
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.plot(12.0 * np.cos(theta), 12.0 * np.sin(theta), "k--", lw=0.8, alpha=0.65)
    ax.plot(20.0 * np.cos(theta), 20.0 * np.sin(theta), "k--", lw=0.8, alpha=0.65)
    ax.set_xlabel("X [cm]")
    ax.set_ylabel("Y [cm]")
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
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved STL slice plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure STL -> .amc -> zero-MOAB OpenMC example.")
    parser.add_argument("--stl-dir", type=Path, default=DEFAULT_STL_DIR)
    parser.add_argument("--openmc-bin", type=Path, default=DEFAULT_OPENMC_BIN)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args()

    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        sys.exit("Error: set OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml")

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

        # 1. Load pre-generated binary STL parts, stitch shared faces, add graveyard, export .amc
        eng = aethermc.from_stl(
            {"fuel": args.stl_dir / "fuel.stl", "water": args.stl_dir / "water.stl"},
            auto_orient=True,
            auto_graveyard=True,
            graveyard_padding=5.0,
        )
        amc_path = td_path / "reflected_sphere.amc"
        eng.export_amc(amc_path)
        st = eng.stats()
        print(f"Assembled STL -> {amc_path.name} ({amc_path.stat().st_size / 1024:.1f} KB): "
              f"{st.num_volumes} vols, {st.num_surfaces} stitched surfs, {st.num_unique_tris:,} unique tris")

        # 2. Run zero-MOAB OpenMC with <aether_universe>
        amc_dir = td_path / "run_aether"
        amc_dir.mkdir()
        (amc_dir / "materials.xml").write_text(mats_xml)
        (amc_dir / "settings.xml").write_text(settings_xml)
        (amc_dir / "geometry.xml").write_text(
            f'<geometry><aether_universe id="1" filename="{amc_path}" /></geometry>\n'
        )
        k_amc, err_amc, rate_amc, lost_amc = run_openmc(args.openmc_bin, amc_dir, args.threads)

        # 3. Run analytic OpenMC CSG reference
        csg_dir = td_path / "run_csg"
        csg_dir.mkdir()
        (csg_dir / "materials.xml").write_text(mats_xml)
        (csg_dir / "settings.xml").write_text(settings_xml)
        (csg_dir / "geometry.xml").write_text(
            '<geometry>\n'
            '  <surface id="1" type="sphere" coeffs="0 0 0 12.0" />\n'
            '  <surface id="2" type="sphere" coeffs="0 0 0 20.0" boundary="vacuum" />\n'
            '  <cell id="1" material="1" region="-1" />\n'
            '  <cell id="2" material="2" region="1 -2" />\n'
            '</geometry>\n'
        )
        k_csg, err_csg, rate_csg, lost_csg = run_openmc(args.openmc_bin, csg_dir, args.threads)

        print(f"\nAetherMC (STL->.amc): k_eff = {k_amc:.5f} +/- {err_amc:.5f} | "
              f"{rate_amc:,.0f} p/s | lost = {lost_amc}")
        print(f"Analytic CSG Ref:     k_eff = {k_csg:.5f} +/- {err_csg:.5f} | "
              f"{rate_csg:,.0f} p/s | lost = {lost_csg}")
        print(f"Difference:           {k_amc - k_csg:+.5f}")

        if args.plot_out is not None:
            plot_stl_slice(eng, k_amc, err_amc, k_csg, err_csg, args.plot_out)


if __name__ == "__main__":
    main()
