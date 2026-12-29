#!/usr/bin/env python3
"""Example 05a: Hybrid CSG + CAD Geometry (No CAD Graveyard Required).

Demonstrates nesting an ``<aether_universe>`` (loaded from the pre-generated
``examples/data/hybrid_sphere/fuel_sphere.stl`` with NO graveyard volume)
inside a native OpenMC CSG bounding box surrounded by an analytic CSG water
reflector with vacuum outer planes.

Usage:
  OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
    python examples/05_hybrid_csg_and_c_api/hybrid_csg_cad.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"
DEFAULT_STL = REPO_ROOT / "examples" / "data" / "hybrid_sphere" / "fuel_sphere.stl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid CSG + AetherMC CAD geometry example.")
    parser.add_argument("--stl", type=Path, default=DEFAULT_STL)
    parser.add_argument("--openmc-bin", type=Path, default=DEFAULT_OPENMC_BIN)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args()

    if not os.environ.get("OPENMC_CROSS_SECTIONS"):
        sys.exit("Error: set OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml")

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        amc_path = d / "fuel_sphere.amc"

        # Notice auto_graveyard=False — native CSG outer walls provide the vacuum boundary!
        eng = aethermc.from_stl({"fuel": args.stl}, auto_orient=True, auto_graveyard=False)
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


if __name__ == "__main__":
    main()
