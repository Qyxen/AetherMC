"""Example 05a: Hybrid CSG + CAD Geometry (No CAD Graveyard Required)."""

from pathlib import Path
import openmc
import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STL_PATH = REPO_ROOT / "examples" / "data" / "hybrid_sphere" / "fuel_sphere.stl"
OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"

# 1. Convert STL fuel sphere to .amc with NO graveyard — CSG outer walls handle vacuum BC
eng = aethermc.from_stl({"fuel": STL_PATH}, auto_orient=True, auto_graveyard=False)
eng.export_amc("fuel_sphere.amc")

# 2. Define materials
fuel = openmc.Material(material_id=1, name="fuel")
fuel.set_density("g/cm3", 18.74)
fuel.add_nuclide("U235", 0.935)
fuel.add_nuclide("U238", 0.065)

water = openmc.Material(material_id=2, name="water")
water.set_density("g/cm3", 1.0)
water.add_nuclide("H1", 2.0)
water.add_nuclide("O16", 1.0)

openmc.Materials([fuel, water]).export_to_xml()

# 3. Nest <aether_universe> inside a native OpenMC CSG box surrounded by a CSG water reflector
Path("geometry.xml").write_text("""<?xml version="1.0" encoding="utf-8"?>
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

  <aether_universe id="10" filename="fuel_sphere.amc" auto_geom_ids="true" />

  <cell id="100" universe="0" fill="10" region="1 -2 3 -4 5 -6" />
  <cell id="101" universe="0" material="2" region="(11 -12 13 -14 15 -16) ~(1 -2 3 -4 5 -6)" />
</geometry>
""")

# 4. Eigenvalue settings
settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.particles = 10_000
settings.batches = 30
settings.inactive = 5
settings.seed = 42
settings.source = openmc.IndependentSource(space=openmc.stats.Point((0.0, 0.0, 0.0)))
settings.export_to_xml()

# 5. Run zero-MOAB OpenMC
openmc.run(openmc_exec=str(OPENMC_BIN) if OPENMC_BIN.exists() else "openmc")
