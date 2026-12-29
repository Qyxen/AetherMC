"""Example 03: ITER-Style D-Torus Fusion Tokamak TBR Simulation (Pure HDF5 .h5m)."""

from pathlib import Path
import numpy as np
import openmc

REPO_ROOT = Path(__file__).resolve().parent.parent
H5M_PATH = REPO_ROOT / "bench_models" / "tokamak_blanket.h5m"
OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"

# 1. Define ENDF/B-VIII.0 fusion materials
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

openmc.Materials([tungsten, lipb, steel]).export_to_xml()

# 2. Load the .h5m tokamak model via pure-HDF5 <aether_universe> (zero MOAB/DAGMC)
Path("geometry.xml").write_text(
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<geometry>\n'
    f'  <aether_universe id="1" filename="{H5M_PATH}" />\n'
    '</geometry>\n'
)

# 3. 14.1 MeV D-T toroidal plasma ring source at R = 620 cm, Z = 0 cm
source = openmc.IndependentSource()
source.space = openmc.stats.CylindricalIndependent(
    r=openmc.stats.Discrete([620.0], [1.0]),
    phi=openmc.stats.Uniform(0.0, 2.0 * np.pi),
    z=openmc.stats.Discrete([0.0], [1.0]),
)
source.angle = openmc.stats.Isotropic()
source.energy = openmc.stats.Discrete([14.1e6], [1.0])

settings = openmc.Settings()
settings.run_mode = "fixed source"
settings.batches = 10
settings.particles = 20_000
settings.source = source
settings.seed = 12345
settings.export_to_xml()

# 4. Tritium Breeding Ratio (n,Xt) tally in the LiPb breeding blanket
tbr = openmc.Tally(name="TBR")
tbr.filters = [openmc.MaterialFilter([lipb])]
tbr.scores = ["(n,Xt)"]
openmc.Tallies([tbr]).export_to_xml()

# 5. Run zero-MOAB OpenMC
openmc.run(openmc_exec=str(OPENMC_BIN) if OPENMC_BIN.exists() else "openmc")
