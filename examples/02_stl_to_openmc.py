"""Example 02: Pure Multi-Part .stl Assembly -> Zero-MOAB OpenMC Eigenvalue Simulation."""

from pathlib import Path
import openmc
import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent
STL_DIR = REPO_ROOT / "examples" / "data" / "reflected_sphere"
OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"

# 1. Load pre-generated binary STL parts, stitch shared faces, add vacuum graveyard, export .amc
eng = aethermc.from_stl(
    {"fuel": STL_DIR / "fuel.stl", "water": STL_DIR / "water.stl"},
    auto_orient=True,
    auto_graveyard=True,
    graveyard_padding=5.0,
)
eng.export_amc("reflected_sphere.amc")

# 2. Define OpenMC materials (names match the STL material keys above)
fuel = openmc.Material(name="fuel")
fuel.set_density("g/cm3", 18.74)
fuel.add_nuclide("U235", 0.935)
fuel.add_nuclide("U238", 0.065)

water = openmc.Material(name="water")
water.set_density("g/cm3", 1.0)
water.add_nuclide("H1", 2.0)
water.add_nuclide("O16", 1.0)

openmc.Materials([fuel, water]).export_to_xml()

# 3. Write <aether_universe> geometry pointing to the .amc file
Path("geometry.xml").write_text(
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<geometry>\n'
    '  <aether_universe id="1" filename="reflected_sphere.amc" />\n'
    '</geometry>\n'
)

# 4. Define eigenvalue settings & point source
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
