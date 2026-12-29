#!/usr/bin/env python3
"""Example 04: PWR 7x7 Fission Assembly & Reflective CAD Boundary Conditions.

Demonstrates two fission reactor workflows in zero-MOAB OpenMC:
  1. 7x7 PWR fuel assembly (102 volumes, 35k tris) eigenvalue simulation
  2. Official OpenMC reflective CAD model (``refl/dagmc.h5m``) with
     ``auto_geom_ids="true"`` and reflective boundary conditions
  3. High-resolution XY cross-section plot of the 7x7 PWR pin lattice

Usage:
  OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
    python examples/04_fission_and_reflective.py [--plot-out pwr_slice.png]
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
import openmc
import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"
DEFAULT_PWR_H5M = REPO_ROOT / "bench_models" / "pwr_assembly.h5m"
DEFAULT_REFL_H5M = REPO_ROOT / "contrib" / "openmc" / "tests" / "regression_tests" / "dagmc" / "refl" / "dagmc.h5m"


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


def plot_pwr(h5m: Path, keff: float, err: float, rate: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    eng = aethermc.from_h5m(h5m)
    res = 700
    xs = np.linspace(-6.0, 6.0, res)
    ys = np.linspace(-6.0, 6.0, res)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    vols = eng.find_volume_batch(pts).reshape(res, res)

    mat_to_id = {"void": 0, "water": 1, "zircaloy": 2, "uo2": 3, "steel": 4}
    lut = np.zeros(len(eng.volumes) + 1, dtype=np.int32)
    for i, v in enumerate(eng.volumes):
        m = (v.material or "void").lower()
        lut[i] = mat_to_id.get(m, 0) if not (v.is_graveyard or v.is_implicit_complement) else 0

    img = lut[np.where(vols >= 0, vols, -1)]
    cmap = ListedColormap(["#f8f9fa", "#4cc9f0", "#adb5bd", "#d62828", "#264653"])

    fig, ax = plt.subplots(figsize=(6.4, 6.6), dpi=180)
    ax.imshow(img, origin="lower", extent=[-6, 6, -6, 6], cmap=cmap, vmin=0, vmax=4, aspect="equal")
    ax.set_xlabel("X [cm]", fontsize=10)
    ax.set_ylabel("Y [cm]", fontsize=10)
    ax.set_title(
        f"7×7 PWR CAD Assembly (102 vols, 35,316 tris, Z = 0)\n"
        f"k_eff = {keff:.5f} ± {err:.5f}  |  {rate:,.0f} p/s (Zero-MOAB)",
        fontsize=10.5,
        fontweight="bold",
    )
    handles = [
        Patch(facecolor="#d62828", edgecolor="#333", lw=0.6, label="UO₂ Fuel (4.5% U-235)"),
        Patch(facecolor="#adb5bd", edgecolor="#333", lw=0.6, label="Zircaloy Cladding"),
        Patch(facecolor="#4cc9f0", edgecolor="#333", lw=0.6, label="H₂O Moderator"),
        Patch(facecolor="#264653", edgecolor="#333", lw=0.6, label="Steel Shroud"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8.4, frameon=True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved PWR slice plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="PWR 7x7 and Reflective CAD OpenMC examples.")
    parser.add_argument("--pwr-h5m", type=Path, default=DEFAULT_PWR_H5M)
    parser.add_argument("--refl-h5m", type=Path, default=DEFAULT_REFL_H5M)
    parser.add_argument("--openmc-bin", type=Path, default=DEFAULT_OPENMC_BIN)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args()

    xs_xml = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not xs_xml:
        sys.exit("Error: set OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml")

    # Part A: 7x7 PWR assembly
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        uo2 = openmc.Material(name="uo2")
        uo2.add_nuclide("U235", 0.045)
        uo2.add_nuclide("U238", 0.955)
        uo2.add_nuclide("O16", 2.0)
        uo2.set_density("g/cm3", 10.3)

        zirc = openmc.Material(name="zircaloy")
        zirc.add_element("Zr", 1.0)
        zirc.set_density("g/cm3", 6.55)

        water = openmc.Material(name="water")
        water.add_nuclide("H1", 2.0)
        water.add_nuclide("O16", 1.0)
        water.set_density("g/cm3", 0.75)

        steel = openmc.Material(name="steel")
        steel.add_element("Fe", 0.70)
        steel.add_element("Cr", 0.19)
        steel.add_element("Ni", 0.11)
        steel.set_density("g/cm3", 7.9)

        mats = openmc.Materials([uo2, zirc, water, steel])
        mats.cross_sections = xs_xml
        mats.export_to_xml(d / "materials.xml")

        (d / "geometry.xml").write_text(
            f"<geometry><aether_universe id=\"1\" filename=\"{args.pwr_h5m}\" /></geometry>\n"
        )

        src = openmc.IndependentSource()
        src.space = openmc.stats.Box([-4.5, -4.5, -18.0], [4.5, 4.5, 18.0])
        src.constraints = {"fissionable": True}
        src.energy = openmc.stats.Watt()

        settings = openmc.Settings()
        settings.run_mode = "eigenvalue"
        settings.batches = 25
        settings.inactive = 5
        settings.particles = 15_000
        settings.source = src
        settings.seed = 12345
        settings.export_to_xml(d / "settings.xml")

        k_pwr, err_pwr, rate_pwr, lost_pwr = run_openmc(args.openmc_bin, d, args.threads)
        print(f"[A] PWR 7x7 Assembly:  k_eff = {k_pwr:.5f} +/- {err_pwr:.5f} | "
              f"{rate_pwr:,.0f} p/s | lost = {lost_pwr}")

        if args.plot_out is not None:
            plot_pwr(args.pwr_h5m, k_pwr, err_pwr, rate_pwr, args.plot_out)

    # Part B: Official OpenMC reflective CAD model (refl/dagmc.h5m)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        fuel = openmc.Material(material_id=40, name="fuel")
        fuel.add_nuclide("U235", 0.05)
        fuel.add_nuclide("U238", 0.95)
        fuel.add_nuclide("O16", 2.0)
        fuel.set_density("g/cm3", 10.0)

        mod = openmc.Material(material_id=41, name="moderator")
        mod.add_nuclide("H1", 2.0)
        mod.add_nuclide("O16", 1.0)
        mod.set_density("g/cm3", 1.0)

        mats = openmc.Materials([fuel, mod])
        mats.cross_sections = xs_xml
        mats.export_to_xml(d / "materials.xml")

        (d / "geometry.xml").write_text(
            f"<geometry>\n"
            f"  <aether_universe id=\"1\" filename=\"{args.refl_h5m}\" auto_geom_ids=\"true\" />\n"
            f"</geometry>\n"
        )

        settings = openmc.Settings()
        settings.run_mode = "eigenvalue"
        settings.batches = 30
        settings.inactive = 5
        settings.particles = 10_000
        settings.seed = 1
        settings.source = openmc.IndependentSource(space=openmc.stats.Box([-4, -4, -4], [4, 4, 4]))
        settings.export_to_xml(d / "settings.xml")

        k_refl, err_refl, rate_refl, lost_refl = run_openmc(args.openmc_bin, d, args.threads)
        print(f"[B] Reflective CAD:    k_eff = {k_refl:.5f} +/- {err_refl:.5f} | "
              f"{rate_refl:,.0f} p/s | lost = {lost_refl}")


if __name__ == "__main__":
    main()
