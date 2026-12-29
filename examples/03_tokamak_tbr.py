#!/usr/bin/env python3
"""Example 03: Fusion Neutronics — ITER-Style D-Torus Tokamak TBR (.h5m).

Runs a 14.1 MeV D-T fusion fixed-source Tritium Breeding Ratio (TBR) simulation
on a 102k-triangle, 100% non-convex toroidal blanket model directly in
zero-MOAB OpenMC using pure-HDF5 ``<aether_universe>``.

Usage:
  OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
    python examples/03_tokamak_tbr.py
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"
DEFAULT_H5M = REPO_ROOT / "bench_models" / "tokamak_blanket.h5m"


def main() -> None:
    parser = argparse.ArgumentParser(description="ITER-style D-Torus Tokamak TBR example.")
    parser.add_argument("--h5m", type=Path, default=DEFAULT_H5M)
    parser.add_argument("--openmc-bin", type=Path, default=DEFAULT_OPENMC_BIN)
    parser.add_argument("--particles", type=int, default=20_000)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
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
            f'  <aether_universe id="1" filename="{args.h5m}" />\n'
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

        tout = (d / "tallies.out").read_text()
        m_tbr = re.search(r"\(n,Xt\)\s+([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)", tout)
        m_rate = re.search(r"Calculation Rate.*=\s*([0-9.eE+-]+)\s*particles/second", proc.stdout)
        tbr, tbr_err = float(m_tbr.group(1)), float(m_tbr.group(2))
        rate = float(m_rate.group(1))
        lost = sum(1 for ln in proc.stdout.splitlines() if "marked as lost" in ln.lower())
        print(f"TBR (n,Xt) in LiPb = {tbr:.5f} +/- {tbr_err:.5f} | {rate:,.0f} p/s | lost = {lost}")


if __name__ == "__main__":
    main()
