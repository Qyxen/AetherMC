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
fuel = openmc.Material(name="fuel")
fuel.set_density("g/cm3", 18.74)
fuel.add_nuclide("U235", 0.935)
fuel.add_nuclide("U238", 0.065)

water = openmc.Material(name="water")
water.set_density("g/cm3", 1.0)
water.add_nuclide("H1", 2.0)
water.add_nuclide("O16", 1.0)

openmc.Materials([fuel, water]).export_to_xml()

# 3. Nest openmc.AetherMCUniverse directly inside a native OpenMC CSG cell + water reflector
cad_univ = openmc.AetherMCUniverse("fuel_sphere.amc", auto_geom_ids=True)

inner_box = -openmc.model.RectangularPrism(24.0, 24.0) & +openmc.ZPlane(-12.0) & -openmc.ZPlane(12.0)
outer_box = (
    -openmc.model.RectangularPrism(36.0, 36.0, boundary_type="vacuum")
    & +openmc.ZPlane(-18.0, boundary_type="vacuum")
    & -openmc.ZPlane(18.0, boundary_type="vacuum")
)

cad_cell = openmc.Cell(fill=cad_univ, region=inner_box)
refl_cell = openmc.Cell(fill=water, region=outer_box & ~inner_box)
openmc.Geometry([cad_cell, refl_cell]).export_to_xml()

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
