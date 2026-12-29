#!/usr/bin/env python3
"""Example 03: Fusion Neutronics — ITER-Style D-Torus Tokamak TBR (.h5m).

Runs a 14.1 MeV D-T fusion fixed-source Tritium Breeding Ratio (TBR) simulation
on a 102k-triangle, 100% non-convex toroidal blanket model directly in
zero-MOAB OpenMC using pure-HDF5 ``<aether_universe>``.

Usage:
  OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
    python examples/03_tokamak_tbr.py [--plot-out tokamak_slice.png]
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
DEFAULT_H5M = REPO_ROOT / "bench_models" / "tokamak_blanket.h5m"


def plot_tokamak(h5m: Path, tbr: float, tbr_err: float, rate: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    eng = aethermc.from_h5m(h5m)
    res = 600
    xs = np.linspace(-1050.0, 1050.0, res)
    zs = np.linspace(-600.0, 600.0, res)
    X, Z = np.meshgrid(xs, zs)
    pts_pol = np.column_stack([X.ravel(), np.zeros(X.size), Z.ravel()])
    vols_pol = eng.find_volume_batch(pts_pol).reshape(res, res)

    ys_eq = np.linspace(-1050.0, 1050.0, res)
    Xe, Ye = np.meshgrid(xs, ys_eq)
    pts_eq = np.column_stack([Xe.ravel(), Ye.ravel(), np.zeros(Xe.size)])
    vols_eq = eng.find_volume_batch(pts_eq).reshape(res, res)

    mat_to_id = {"void": 0, "tungsten": 1, "lipb": 2, "steel": 3}
    lut = np.zeros(len(eng.volumes) + 1, dtype=np.int32)
    for i, v in enumerate(eng.volumes):
        m = (v.material or "void").lower()
        lut[i] = mat_to_id.get(m, 0) if not (v.is_graveyard or v.is_implicit_complement) else 0

    img_pol = lut[np.where(vols_pol >= 0, vols_pol, -1)]
    img_eq = lut[np.where(vols_eq >= 0, vols_eq, -1)]
    cmap = ListedColormap(["#f8f9fa", "#e76f51", "#2a9d8f", "#264653"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
    ax1.imshow(img_pol, origin="lower", extent=[xs[0], xs[-1], zs[0], zs[-1]], cmap=cmap, vmin=0, vmax=3, aspect="equal")
    ax1.scatter([-620.0, 620.0], [0.0, 0.0], c="#ffbe0b", edgecolors="#000", s=55, zorder=5, label="14.1 MeV D-T plasma ring")
    ax1.set_title("Poloidal Cross-Section (Y = 0)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("X [cm]")
    ax1.set_ylabel("Z [cm]")

    ax2.imshow(img_eq, origin="lower", extent=[xs[0], xs[-1], ys_eq[0], ys_eq[-1]], cmap=cmap, vmin=0, vmax=3, aspect="equal")
    th = np.linspace(0, 2 * np.pi, 360)
    ax2.plot(620.0 * np.cos(th), 620.0 * np.sin(th), color="#ffbe0b", lw=1.6, ls="--")
    ax2.set_title("Equatorial Midplane (Z = 0)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("X [cm]")
    ax2.set_ylabel("Y [cm]")

    handles = [
        Patch(facecolor="#e76f51", edgecolor="#333", lw=0.6, label="Tungsten First Wall"),
        Patch(facecolor="#2a9d8f", edgecolor="#333", lw=0.6, label="LiPb Breeding Blanket"),
        Patch(facecolor="#264653", edgecolor="#333", lw=0.6, label="Steel Shield"),
        Patch(facecolor="#ffbe0b", edgecolor="#333", lw=0.6, label="14.1 MeV D-T Source (R = 620 cm)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.8, frameon=True)
    fig.suptitle(
        f"ITER-Style D-Torus Tokamak (102,424 tris) — TBR = {tbr:.5f} ± {tbr_err:.5f}  |  {rate:,.0f} p/s (Zero-MOAB)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved Tokamak cross-section plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="ITER-style D-Torus Tokamak TBR example.")
    parser.add_argument("--h5m", type=Path, default=DEFAULT_H5M)
    parser.add_argument("--openmc-bin", type=Path, default=DEFAULT_OPENMC_BIN)
    parser.add_argument("--particles", type=int, default=20_000)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    parser.add_argument("--plot-out", type=Path, default=None)
    args = parser.parse_args()

    xs_xml = os.environ.get("OPENMC_CROSS_SECTIONS")
    if not xs_xml:
        sys.exit("Error: set OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml")

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)

        # 1. Real ENDF/B-VIII.0 fusion materials
        tungsten = openmc.Material(name="tungsten")
        tungsten.add_element("W", 1.0)
        tungsten.set_density("g/cm3", 19.25)

        lipb = openmc.Material(name="lipb")
        lipb.add_nuclide("Li6", 0.15)
        lipb.add_nuclide("Li7", 0.02)
        lipb.add_element("Pb", 0.83)
        lipb.set_density("g/cm3", 9.4)

        steel = openmc.Material(name="steel")
        steel.add_element("Fe", 0.70)
        steel.add_element("Cr", 0.19)
        steel.add_element("Ni", 0.11)
        steel.set_density("g/cm3", 7.9)

        mats = openmc.Materials([tungsten, lipb, steel])
        mats.cross_sections = xs_xml
        mats.export_to_xml(d / "materials.xml")

        # 2. Pure-HDF5 AetherMC universe (zero MOAB/DAGMC)
        (d / "geometry.xml").write_text(
            f"<?xml version='1.0' encoding='utf-8'?>\n"
            f"<geometry>\n"
            f"  <aether_universe id=\"1\" filename=\"{args.h5m}\" />\n"
            f"</geometry>\n"
        )

        # 3. 14.1 MeV D-T toroidal plasma ring source at R = 620 cm, Z = 0 cm
        src = openmc.IndependentSource()
        src.space = openmc.stats.CylindricalIndependent(
            r=openmc.stats.Discrete([620.0], [1.0]),
            phi=openmc.stats.Uniform(0.0, 2.0 * np.pi),
            z=openmc.stats.Discrete([0.0], [1.0]),
        )
        src.angle = openmc.stats.Isotropic()
        src.energy = openmc.stats.Discrete([14.1e6], [1.0])

        settings = openmc.Settings()
        settings.run_mode = "fixed source"
        settings.batches = args.batches
        settings.particles = args.particles
        settings.source = src
        settings.seed = 12345
        settings.export_to_xml(d / "settings.xml")

        # 4. Tritium Breeding Ratio (n,Xt) tally in LiPb blanket
        tbr_tally = openmc.Tally(name="TBR")
        tbr_tally.filters = [openmc.MaterialFilter([lipb])]
        tbr_tally.scores = ["(n,Xt)"]
        openmc.Tallies([tbr_tally]).export_to_xml(d / "tallies.xml")

        # 5. Run zero-MOAB OpenMC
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

        for ln in proc.stdout.splitlines():
            if any(k in ln for k in ("AetherMC loaded", "Total time in simulation", "Calculation Rate")):
                print(ln.strip())

        tout = (d / "tallies.out").read_text()
        m_tbr = re.search(r"\(n,Xt\)\s+([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)", tout)
        m_rate = re.search(r"Calculation Rate.*=\s*([0-9.eE+-]+)\s*particles/second", proc.stdout)
        tbr, tbr_err = float(m_tbr.group(1)), float(m_tbr.group(2))
        rate = float(m_rate.group(1))
        lost = sum(1 for ln in proc.stdout.splitlines() if "marked as lost" in ln.lower())
        print(f"TBR (n,Xt) in LiPb = {tbr:.5f} +/- {tbr_err:.5f} | {rate:,.0f} p/s | lost = {lost}")

        if args.plot_out is not None:
            plot_tokamak(args.h5m, tbr, tbr_err, rate, args.plot_out)


if __name__ == "__main__":
    main()
