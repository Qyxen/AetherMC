"""Example 04: 7x7 PWR CAD Assembly & Reflective Boundary Conditions in Zero-MOAB OpenMC."""

from pathlib import Path
import openmc

REPO_ROOT = Path(__file__).resolve().parent.parent
PWR_H5M = REPO_ROOT / "bench_models" / "pwr_assembly.h5m"
REFL_H5M = REPO_ROOT / "contrib" / "openmc" / "tests" / "regression_tests" / "dagmc" / "refl" / "dagmc.h5m"
OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"
openmc_exec = str(OPENMC_BIN) if OPENMC_BIN.exists() else "openmc"

# ==============================================================================
# Part A: 7x7 PWR CAD Assembly (102 volumes, 35,316 triangles)
# ==============================================================================
pwr_dir = Path("pwr_run")
pwr_dir.mkdir(exist_ok=True)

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

openmc.Materials([uo2, zirc, water, steel]).export_to_xml(pwr_dir / "materials.xml")
(pwr_dir / "geometry.xml").write_text(
    f'<geometry><aether_universe id="1" filename="{PWR_H5M}" /></geometry>\n'
)

src = openmc.IndependentSource(
    space=openmc.stats.Box([-4.5, -4.5, -18.0], [4.5, 4.5, 18.0]),
    energy=openmc.stats.Watt(),
    constraints={"fissionable": True},
)
settings = openmc.Settings()
settings.run_mode = "eigenvalue"
settings.batches = 25
settings.inactive = 5
settings.particles = 15_000
settings.source = src
settings.seed = 12345
settings.export_to_xml(pwr_dir / "settings.xml")

openmc.run(cwd=pwr_dir, openmc_exec=openmc_exec)

# ==============================================================================
# Part B: Reflective CAD Boundary Conditions (OpenMC official refl/dagmc.h5m)
# ==============================================================================
refl_dir = Path("refl_run")
refl_dir.mkdir(exist_ok=True)

fuel = openmc.Material(material_id=40, name="fuel")
fuel.add_nuclide("U235", 0.05)
fuel.add_nuclide("U238", 0.95)
fuel.add_nuclide("O16", 2.0)
fuel.set_density("g/cm3", 10.0)

mod = openmc.Material(material_id=41, name="moderator")
mod.add_nuclide("H1", 2.0)
mod.add_nuclide("O16", 1.0)
mod.set_density("g/cm3", 1.0)

openmc.Materials([fuel, mod]).export_to_xml(refl_dir / "materials.xml")
(refl_dir / "geometry.xml").write_text(
    f'<geometry><aether_universe id="1" filename="{REFL_H5M}" auto_geom_ids="true" /></geometry>\n'
)

refl_settings = openmc.Settings()
refl_settings.run_mode = "eigenvalue"
refl_settings.batches = 30
refl_settings.inactive = 5
refl_settings.particles = 10_000
refl_settings.seed = 1
refl_settings.source = openmc.IndependentSource(space=openmc.stats.Box([-4, -4, -4], [4, 4, 4]))
refl_settings.export_to_xml(refl_dir / "settings.xml")

openmc.run(cwd=refl_dir, openmc_exec=openmc_exec)
