"""Example 06: Unstructured Tetrahedral Volume Mesh Tally (AetherMesh) in OpenMC."""

from pathlib import Path
import numpy as np
import openmc
import aethermc

REPO_ROOT = Path(__file__).resolve().parent.parent
STL_DIR = REPO_ROOT / "examples" / "data" / "reflected_sphere"
OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"

# 1. Build CAD geometry (.stl -> .amc) and a 6,000-tet volume mesh (.amsh)
eng = aethermc.from_stl(
    {"fuel": STL_DIR / "fuel.stl", "water": STL_DIR / "water.stl"},
    auto_orient=True,
    auto_graveyard=True,
)
eng.export_amc("reflected_sphere.amc")

with aethermc.TetMesh.from_box((-20.0, -20.0, -20.0), (20.0, 20.0, 20.0), shape=(10, 10, 10)) as tm:
    tm.save_amsh("sphere_mesh.amsh")

# 2. Define materials and AetherMC CAD geometry
fuel = openmc.Material(name="fuel")
fuel.set_density("g/cm3", 10.4)
fuel.add_nuclide("U235", 0.05)
fuel.add_nuclide("U238", 0.95)
fuel.add_nuclide("O16", 2.0)

water = openmc.Material(name="water")
water.set_density("g/cm3", 1.0)
water.add_nuclide("H1", 2.0)
water.add_nuclide("O16", 1.0)

materials = openmc.Materials([fuel, water])
geometry = openmc.Geometry(openmc.AetherMCUniverse("reflected_sphere.amc"))

# 3. Define unstructured tetrahedral mesh tally using AetherMesh (zero MOAB)
umesh = openmc.UnstructuredMesh("sphere_mesh.amsh", library="aethermc")
umesh.output = True  # Automatically writes tally_<id>.<batch>.vtk for ParaView

mesh_tally = openmc.Tally(name="tet_flux")
mesh_tally.filters = [openmc.MeshFilter(umesh)]
mesh_tally.scores = ["flux", "fission"]
mesh_tally.estimator = "tracklength"

# 4. Run zero-MOAB OpenMC
settings = openmc.Settings()
settings.particles = 20_000
settings.batches = 20
settings.inactive = 5
settings.seed = 42
settings.source = openmc.IndependentSource(space=openmc.stats.Point((0.0, 0.0, 0.0)))

model = openmc.Model(geometry, materials, settings, openmc.Tallies([mesh_tally]))
sp_path = model.run(openmc_exec=str(OPENMC_BIN) if OPENMC_BIN.exists() else "openmc")

# 5. Read per-tetrahedron flux from the StatePoint
with openmc.StatePoint(sp_path) as sp:
    tally = sp.get_tally(name="tet_flux")
    flux = tally.get_values(scores=["flux"]).ravel()
    sp_mesh = sp.meshes[umesh.id]
    flux_density = flux / sp_mesh.volumes
    print(f"Tets: {sp_mesh.n_elements:,} | Total flux: {flux.sum():.5f} | Peak flux/cm^3: {flux_density.max():.5e}")
