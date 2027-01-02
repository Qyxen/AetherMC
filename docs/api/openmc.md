# OpenMC Integration API

When OpenMC is built with AetherMC enabled (`./scripts/build_openmc.sh` or `-DOPENMC_USE_AETHERMC=ON`), AetherMC integrates as a first-class geometry backend (`GeometryType::AETHER`) and unstructured mesh tally library (`library="aethermc"`) with **zero MOAB, zero DAGMC, and zero libMesh** dependencies.

You can check whether your OpenMC build has AetherMC enabled at runtime:

```python
import openmc
print(openmc.lib.get_feature_enabled("aethermc"))  # True
```

---

## `openmc.AetherMCUniverse`

```python
class openmc.AetherMCUniverse(
    filename: str | Path,
    universe_id: int | None = None,
    name: str = "",
    auto_geom_ids: bool = False,
    length_multiplier: float = 1.0,
)
```

Drop-in CAD geometry universe for OpenMC mirroring `openmc.DAGMCUniverse`, accepting both **`.h5m`** (MOAB/DAGMC HDF5) and **`.amc`** (AetherMC binary container) files.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `filename` | `str \| Path` | *required* | Path to the `.h5m` or `.amc` CAD geometry file. |
| `universe_id` | `int \| None` | `None` | Unique universe ID (auto-assigned if `None`). |
| `name` | `str` | `""` | Optional human-readable name. |
| `auto_geom_ids` | `bool` | `False` | If `True`, automatically assign non-colliding cell and surface IDs on initialization; if `False`, preserve IDs from the CAD file. |
| `length_multiplier` | `float` | `1.0` | Positive coordinate scaling factor applied when loading the CAD geometry (e.g., `0.1` for mm $\to$ cm). |

### Properties

| Property | Type | Description |
| --- | --- | --- |
| `filename` | `Path` | Path to the underlying `.h5m` or `.amc` file. |
| `auto_geom_ids` | `bool` | Whether cell/surface IDs are auto-assigned on load. |
| `length_multiplier` | `float` | Coordinate scale factor ($> 0$). |
| `bounding_box` | `openmc.BoundingBox` | Axis-aligned `(lower_left, upper_right)` bounding box read directly from the `.h5m` or `.amc` file (with `length_multiplier` applied). |
| `material_names` | `list[str]` | Sorted list of non-void, non-graveyard material names declared inside the CAD file. |

### Methods

- **`bounding_region(bounded_type='box', boundary_type='vacuum', starting_id=10000, padding_distance=0.0) -> openmc.Region`**
  Creates a CSG bounding box (`'box'`) or bounding sphere (`'sphere'`) around `self.bounding_box` expanded by `padding_distance` with the given OpenMC `boundary_type` (`'vacuum'`, `'reflective'`, `'white'`, etc.).
- **`bounded_universe(bounding_cell_id=10000, **kwargs) -> openmc.Universe`**
  Wraps this `AetherMCUniverse` inside a single CSG bounding cell (`openmc.Cell(fill=self, region=self.bounding_region(**kwargs))`) and returns the enclosing `openmc.Universe`. Useful for CAD models without a graveyard volume or hybrid CSG + CAD models.
- **`add_cell(cell: openmc.Cell) -> None`** / **`remove_cell(cell: openmc.Cell | int) -> None`**
  Adds or removes per-cell material, temperature, or density overrides (exported as nested `<cell>` tags inside `<aether_universe>`).
- **`AetherMCUniverse.from_csg(geometry_or_universe, filename=None, *, universe_id=None, name='', auto_geom_ids=True, length_multiplier=1.0, bounds=None, merge_lattice_cells=True) -> AetherMCUniverse`** *(classmethod)*
  Compiles an `openmc.Geometry` or `openmc.UniverseBase` (planes, boxes, hex prisms, cylinders, spheres, centered Z-cones, nested transformed universes, and `RectLattice` / `HexLattice` grids) directly into `.amc` v2 and returns a ready-to-embed `AetherMCUniverse` preserving per-cell material, temperature, and density metadata. Unsupported exotic surfaces (e.g., `ZTorus`, general `Quadric`, truncated spheres) raise `ValueError` cleanly so those cells stay in native OpenMC CSG around the compiled `AetherMCUniverse`.
- **`AetherMCUniverse.from_xml_element(elem, mats=None) -> AetherMCUniverse`** *(classmethod)*
  Deserializes an `<aether_universe>` element from `geometry.xml`.
- **`AetherMCUniverse.from_hdf5(group) -> AetherMCUniverse`** *(classmethod)*
  Deserializes an AetherMC universe from `summary.h5`.

### Usage Examples

=== "Standalone CAD Root Universe"

    ```python
    import openmc

    cad_univ = openmc.AetherMCUniverse("tokamak.h5m")
    geometry = openmc.Geometry(root=cad_univ)
    ```

=== "Bounded Hybrid CSG + CAD (No Graveyard Needed)"

    ```python
    import openmc

    cad_univ = openmc.AetherMCUniverse(
        "assembly.amc",
        auto_geom_ids=True,
    )
    root_univ = cad_univ.bounded_universe(
        bounded_type="box",
        boundary_type="vacuum",
        padding_distance=5.0,
    )
    geometry = openmc.Geometry(root=root_univ)
    ```

=== "Generated `geometry.xml`"

    ```xml
    <?xml version="1.0" encoding="utf-8"?>
    <geometry>
      <aether_universe id="1" filename="tokamak.h5m" auto_geom_ids="true" length_multiplier="1.0" />
    </geometry>
    ```

!!! tip "Opt-In Analytic Distillation (`AETHERMC_ANALYTIC=1`)"
    By default, `AetherMCUniverse` runs in **strict faceted parity mode** (`enable_analytic_surfaces = false`), matching MOAB DAGMC / Double-Down / XDG geometry bit-for-bit and preserving faceted ducts (such as VVER hexagonal assemblies). To eliminate chord-sagitta bias and opt into `Aether-ASD` analytic distillation on certified curved CAD surfaces, set `AETHERMC_ANALYTIC=1`:

    ```bash
    AETHERMC_ANALYTIC=1 openmc -s 16
    ```

!!! note "Strict `.h5m` / Material Validation"
    AetherMC matches OpenMC DAGMC semantics by rejecting unknown `boundary:` conditions and raising an error if any non-graveyard explicit volume has no material (`mat:<name>`, `mat:void`, or a nested `<cell>` override). Implicit complement `_comp` material groups are automatically honored.

---

## `openmc.UnstructuredMesh` (`library="aethermc"`)

AetherMC registers `"aethermc"` as a native unstructured mesh library inside OpenMC's `UnstructuredMesh` class (`AetherMesh`).

```python
mesh = openmc.UnstructuredMesh(
    filename="model_tet.h5m",   # .amsh, .vtk, or .h5m (Tet4)
    library="aethermc",         # auto-inferred when extension is .amsh
    length_multiplier=1.0,
)
mesh.output = True              # writes native C++ tally_<id>.<batch>.vtk
```

### Supported Inputs & Estimators

| Feature | Support | Notes |
| --- | --- | --- |
| **File formats** | `.amsh`, `.vtk`, `.h5m` | `.amsh` automatically selects `library="aethermc"`. For `.h5m` and `.vtk`, pass `library="aethermc"` explicitly. |
| **Element type** | Linear 4-node tetrahedra (`Tet4`) | Checked and reoriented automatically for positive signed volume. |
| **Tally estimators** | `tracklength` and `collision` | Track-length uses zero-copy `aethermc_tetmesh_track_segments_norm` with Morton-ordered AVX2 4-plane stepping. |
| **Native VTK output** | `mesh.output = True` | Automatically writes `tally_<id>.<batch>.vtk` from C++ with mean and standard deviation cell arrays — zero `vtk` Python package or MOAB required. |

### Complete Tally Snippet

```python
import openmc

tet_mesh = openmc.UnstructuredMesh("tokamak_tet.h5m", library="aethermc")
tet_mesh.output = True

mesh_tally = openmc.Tally(name="tet_flux")
mesh_tally.filters = [openmc.MeshFilter(tet_mesh)]
mesh_tally.scores = ["flux", "heating"]
mesh_tally.estimator = "tracklength"

tallies = openmc.Tallies([mesh_tally])
```

Generated `tallies.xml` entry:

```xml
<mesh id="1" type="unstructured" library="aethermc">
  <filename>tokamak_tet.h5m</filename>
  <output>true</output>
</mesh>
```

---

## Random Ray Solver (`settings.random_ray`)

OpenMC's **Random Ray (TRRM)** multigroup transport mode works natively with both `openmc.AetherMCUniverse` CAD geometries and `openmc.UnstructuredMesh(..., library="aethermc")` tetrahedral meshes (`AetherMesh`):

- `RandomRay` traces boundary-to-boundary chords directly through `AetherCell::distance` (preserving `max_dist = INFTY`), `Particle::cross_surface`, reflective boundaries, and `AetherUniverse::find_cell`.
- `source_region_meshes` accepts `openmc.AetherMCUniverse` domains alongside materials and cells, using `AetherMesh::bins_crossed` and `AetherMesh::get_bin` for fast unstructured Tet4 flat/linear source subdivision.
- MPI subdomain transfers pack and restore `aether_last_tri()` and `aether_next_cell()` when a ray crosses MPI ranks mid-cell.

> **Random Ray & Graveyards:** OpenMC Random Ray reflects rays at `VACUUM` boundaries (resetting angular flux to zero) instead of terminating them. If your CAD model uses an enclosing box graveyard around a curved or compact core, rays entering the outer `void` implicit complement travel across empty void corners to reach the graveyard walls, reducing in-core track density and subdividing void corners if you pass `[cad_univ]` directly to `source_region_meshes`. For best efficiency and minimal source-region miss rates:
> - Scope `source_region_meshes` to active materials or cells (e.g. `[(sr_mesh, [fuel, water])]`) rather than `[cad_univ]`, or
> - Assign a `VACUUM` boundary directly on the tight outer CAD surface (keeping `ray_source` strictly inside it) and/or increase `distance_active` (~1.5×) when keeping a box graveyard.

```python
import openmc

cad_univ = openmc.AetherMCUniverse("assembly.amc")
sr_mesh = openmc.UnstructuredMesh("source_regions.amsh", library="aethermc")

settings = openmc.Settings()
settings.energy_mode = "multi-group"
settings.batches = 40
settings.inactive = 10
settings.particles = 2000
settings.random_ray = {
    "source_shape": "linear",
    # Prefer active materials/cells when a box graveyard + outer void is present
    "source_region_meshes": [(sr_mesh, [fuel, water])],
    "ray_source": openmc.IndependentSource(
        space=openmc.stats.Box([-20, -20, -20], [20, 20, 20]),
        angle=openmc.stats.Isotropic(),
    ),
    "distance_inactive": 20.0,
    "distance_active": 80.0,
}
```

---

## CMake Build Flags (OpenMC Integration)

When building OpenMC manually against an installed `libaethermc` (instead of running `./scripts/build_openmc.sh`), pass the following CMake options:

| CMake Option | Value | Description |
| --- | --- | --- |
| `OPENMC_USE_AETHERMC` | `ON` | Enables `GeometryType::AETHER` and `AetherMesh` (`OPENMC_AETHERMC_ENABLED`). |
| `AETHERMC_INCLUDE_DIR` | path to `include/` | Optional explicit header path (falls back to `find_package(AetherMC)`). |
| `AETHERMC_LIBRARY` | path to `libaethermc.so` | Optional explicit library path (falls back to `AetherMC::aethermc`). |
