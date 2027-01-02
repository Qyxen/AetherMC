# Python API (`aethermc`)

The `aethermc` Python package wraps `libaethermc` via `ctypes` with zero-copy NumPy buffers and OpenMP-parallel batch queries.

```python
import aethermc
```

---

## High-Level Loaders & File I/O

### `aethermc.load`

```python
aethermc.load(
    filename: str | Path,
    *,
    config: Config | None = None,
    length_multiplier: float = 1.0,
    **kwargs,
) -> Engine
```

Auto-detects the geometry format from the file extension (`.amc`, `.h5m`, or `.stl`) and returns a built [`Engine`](#aethermcengine). Extra `**kwargs` are forwarded to [`from_stl`](#aethermcfrom_stl-aethermcload_stl_arrays) when loading `.stl` files.

---

### `aethermc.from_h5m` & `aethermc.load_h5m_arrays`

```python
aethermc.from_h5m(
    filename: str | Path,
    config: Config | None = None,
    length_multiplier: float = 1.0,
) -> Engine

aethermc.load_h5m_arrays(
    filename: str | Path,
    length_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo]]
```

Parses MOAB/DAGMC `.h5m` CAD files directly via `h5py` (zero MOAB/DAGMC dependency), extracting `Tri3` elements, `GEOM_DIMENSION`, `GLOBAL_ID`, sparse and dense `GEOM_SENSE_2`, material groups (`mat:<name>` including `_comp` implicit complement assignments), exact `graveyard` volumes, and boundary conditions (`boundary:vacuum`, `boundary:reflective`, rejecting unknown `boundary:` names).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `filename` | `str \| Path` | *required* | Path to the `.h5m` CAD file. |
| `config` | `Config \| None` | `None` | Engine acceleration & ablation settings. |
| `length_multiplier` | `float` | `1.0` | Coordinate scaling factor applied to all vertices. |

---

### `aethermc.from_stl` & `aethermc.load_stl_arrays`

```python
aethermc.from_stl(
    sources: StlSpec,
    *,
    material: str = "material_1",
    config: Config | None = None,
    length_multiplier: float = 1.0,
    merge_tol: float = 1e-7,
    auto_orient: bool = True,
    auto_graveyard: bool = False,
    graveyard_padding: float = 5.0,
) -> Engine

aethermc.load_stl_arrays(
    sources: StlSpec,
    *,
    material: str = "material_1",
    length_multiplier: float = 1.0,
    merge_tol: float = 1e-7,
    auto_orient: bool = True,
    auto_graveyard: bool = False,
    graveyard_padding: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo]]
```

Loads one or more binary or ASCII `.stl` parts, welds shared vertices within `merge_tol`, checks/corrects outward winding via signed volume, stitches touching conformal faces into two-sided topological surfaces `(fwd_vol_idx, bwd_vol_idx)`, and appends an implicit complement volume (plus an optional graveyard shell).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `sources` | `str \| Path \| dict[str, Path \| Sequence[Path]] \| Sequence[tuple[str, Path]]` | *required* | Single STL file, mapping of `{material_name: path_or_paths}`, or list of `(material_name, path)` pairs. |
| `material` | `str` | `"material_1"` | Material name used when `sources` is a single file path. |
| `config` | `Config \| None` | `None` | Engine configuration (`from_stl` only). |
| `length_multiplier` | `float` | `1.0` | Scale factor applied to vertex coordinates. |
| `merge_tol` | `float` | `1e-7` | Quantized vertex-welding tolerance (`0.0` disables welding). |
| `auto_orient` | `bool` | `True` | Flip triangle winding if a closed part has negative signed volume. |
| `auto_graveyard` | `bool` | `False` | Wrap the assembly in an automatic vacuum graveyard box. |
| `graveyard_padding` | `float` | `5.0` | Margin between the assembly bounding box and inner graveyard shell (in scaled units). |

??? example "Stitching a multi-material `.stl` assembly into `.amc`"

    ```python
    import aethermc

    eng = aethermc.from_stl(
        {"fuel": "fuel.stl", "water": "water.stl"},
        auto_graveyard=True,
        graveyard_padding=10.0,
    )
    eng.export_amc("assembly.amc")
    ```

#### Low-Level STL Helpers

```python
aethermc.read_stl_triangles(filename: str | Path) -> np.ndarray
```
Reads a binary or ASCII `.stl` file into an `(N_tris, 3, 3)` `float64` array of triangle vertices.

```python
aethermc.write_stl_binary(
    filename: str | Path,
    vertices: np.ndarray,
    triangles: np.ndarray,
    header: str = "AetherMC Binary STL",
) -> None
```
Writes `(N_verts, 3)` vertices and `(N_tris, 3)` triangle indices to a binary `.stl` file with unit face normals.

---

### `aethermc.from_amc`, `aethermc.save_amc`, & `aethermc.load_amc_arrays`

```python
aethermc.from_amc(
    filename: str | Path,
    config: Config | None = None,
    length_multiplier: float = 1.0,
) -> Engine

aethermc.save_amc(
    filename: str | Path,
    vertices: np.ndarray,
    triangles: np.ndarray,
    tri_surf_idx: np.ndarray,
    volumes: Sequence[VolumeInfo],
    surfaces: Sequence[SurfaceInfo],
    *,
    analytic_patches: Sequence[AnalyticPatch] | None = None,
) -> Path

aethermc.load_amc_arrays(
    filename: str | Path,
    length_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo]]
```

Reads and writes AetherMC's compact, zero-dependency `.amc` v1/v2 binary geometry container (`save_amc` automatically writes `.amc` v2 when `analytic_patches` is non-empty).

---

### `aethermc.from_csg` & `aethermc.compile_csg_to_mesh_input`

```python
aethermc.from_csg(
    geometry_or_universe,
    *,
    output: str | Path | None = None,
    config: Config | None = None,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    merge_lattice_cells: bool = True,
) -> Engine

aethermc.compile_csg_to_mesh_input(
    geometry_or_universe,
    *,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    merge_lattice_cells: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo], list[AnalyticPatch], list]
```

Compiles an `openmc.Geometry` or `openmc.UniverseBase` directly into AetherMC planar facets and exact `AnalyticPatch` primitives (`.amc` v2) without STL tessellation or MOAB.

- **Supported CSG constructs:** planes (`XPlane`, `YPlane`, `ZPlane`, `Plane`, `RectangularParallelepiped`, `HexagonalPrism`), spheres (`Sphere`), cylinders (`XCylinder`, `YCylinder`, `ZCylinder`, `Cylinder`, including angular sectors), Z-axisymmetric cones (`ZCone`), boolean region combinations (`&`, `|`, `~`), nested translated/rotated universes, and `RectLattice` / `HexLattice` grids (with identical outer tile moderator merging when `merge_lattice_cells=True`).
- **Unsupported shapes:** `Torus`, general `Quadric`, off-axis/rotated `ZCone`, and plane-sliced `Sphere` raise `ValueError` so those cells can remain in native OpenMC CSG via hybrid nesting (`openmc.AetherMCUniverse`).

#### Direct Analytic Primitives (`AnalyticKind` & `AnalyticPatch`)

`AnalyticKind` (`FREEFORM=0`, `SPHERE=1`, `GCYL=2`, `REVOLUTION_Z=3`, `DISK=4`) and `@dataclass class AnalyticPatch` describe exact quadric surfaces passed to `Engine.from_arrays(..., analytic_patches=...)` or serialized in `.amc` v2.

---

## CAD Geometry Engine

### `aethermc.Config`

```python
@dataclass
class Config:
    enable_csdf: bool = True
    enable_convex_fastpath: bool = True
    enable_bvh8: bool = True
    csdf_target_res: int = 64
    max_convex_planes: int = 48
    small_vol_tri_threshold: int = 16
    neg_hit_tol: float = 1e-11
    enable_analytic_surfaces: bool = False
```

Controls AetherMC's acceleration hierarchy and ablation flags.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `enable_csdf` | `bool` | `True` | Enable anisotropic $64^3$ Conservative Signed-Distance Field and inscribed safe spheres/cylinders for ~3 ns collision short-circuiting. |
| `enable_convex_fastpath` | `bool` | `True` | Compile strictly convex volumes ($\le$ `max_convex_planes`) into AVX-512 `PlanePack8` half-space solvers. |
| `enable_bvh8` | `bool` | `True` | Build 8-wide Normal-Cone BVH8 + 16-triangle `QuadPack8` leaves for non-convex volumes. |
| `csdf_target_res` | `int` | `64` | Target per-axis resolution of the anisotropic CSDF grid (up to `csdf_target_res`³ voxels). |
| `max_convex_planes` | `int` | `48` | Maximum unique planes allowed to qualify for the convex-polytope fast path. |
| `small_vol_tri_threshold` | `int` | `16` | Triangle count at or below which volumes use a direct SIMD scan with no BVH overhead. |
| `neg_hit_tol` | `float` | `1e-11` | Tiny negative-$t$ tolerance for corner/edge roundoff. |
| `enable_analytic_surfaces` | `bool` | `False` | Opt-in `Aether-ASD` analytic distillation (spheres, arbitrary-axis/split-sector cylinders `GCYL`, circular/annular `DISK` caps, and Z-axisymmetric revolutions) with 1.5% parity, overlap-clearance, and seam-closure certification. Overridable via `AETHERMC_ANALYTIC=0\|1`. |

---

### `aethermc.Engine`

```python
class Engine:
    def __init__(self, config: Config | None = None) -> None
```

Watertight AVX-512/AVX2 CAD ray-tracing engine. Supports the context-manager protocol (`with aethermc.load(...) as eng:`) to deterministically free native memory.

#### Attributes & Properties

| Name | Type | Description |
| --- | --- | --- |
| `config` | `Config` | Configuration used to construct the engine. |
| `volumes` | `list[VolumeInfo]` | Ordered list of volume metadata records (indexed by `vol_idx`). |
| `surfaces` | `list[SurfaceInfo]` | Ordered list of surface metadata records (indexed by `surf_idx`). |
| `num_volumes` | `int` *(property)* | Total number of volumes (including implicit complement / graveyard). |
| `num_surfaces` | `int` *(property)* | Total number of topological surfaces. |
| `is_watertight` | `bool` *(property)* | `True` if every volume in the model forms a closed oriented shell at load time. |

#### Construction & Export Methods

- **`Engine.from_arrays(vertices, triangles, tri_surf_idx, volumes, surfaces, config=None) -> Engine`** *(classmethod)*
  Creates and builds an `Engine` from flat NumPy arrays: `vertices` `(N_v, 3)` `float64`, `triangles` `(N_t, 3)` `int32`, `tri_surf_idx` `(N_t,)` `int32`, plus `volumes` and `surfaces` metadata lists.
- **`build_from_arrays(vertices, triangles, tri_surf_idx, volumes, surfaces) -> None`**
  Builds (or rebuilds) the acceleration hierarchy on an existing `Engine` instance.
- **`export_amc(filename) -> None`**
  Exports the welded geometry and topology to a compact `.amc` file.
- **`close() -> None`**
  Immediately releases the underlying C++ engine handle.

#### Ray-Tracing & Point-Location Methods

- **`ray_fire(vol_idx, origin, direction, max_dist=inf, exclude_tri_id=-1, ray_orientation=1) -> RayHit`**
  Traces a single ray starting at `origin` along unit vector `direction` inside volume `vol_idx` up to `max_dist`. Pass `exclude_tri_id` (from a prior `RayHit.tri_id`) to prevent self-intersection on surface crossing.
- **`ray_fire_batch(vol_indices, origins, directions, max_dists=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]`**
  OpenMP-parallel vectorized ray-fire over $N$ rays (`origins` and `directions` of shape `(N, 3)`). Returns `(dists, surf_indices, next_vol_indices, tri_ids)`.
- **`find_volume(point, direction=None) -> int`**
  Returns the 0-based `vol_idx` containing `point` (`-1` if outside all volumes). Optional `direction` breaks ties on shared surfaces.
- **`find_volume_batch(points, directions=None) -> np.ndarray`**
  OpenMP-parallel vectorized `find_volume` for `(N, 3)` coordinates, returning an `(N,)` `int32` array of volume indices.
- **`point_in_volume(vol_idx, point, direction=None) -> bool`**
  Tests whether `point` lies inside volume `vol_idx`.

#### Topology, Normals & Measurements

- **`get_normal(surf_idx, point, last_tri_id=-1) -> np.ndarray`**
  Returns the outward unit normal `(3,)` `float64` on surface `surf_idx` at `point`. When `Aether-ASD` distilled the surface, returns the exact smooth analytic normal; otherwise uses `last_tri_id` for $O(1)$ triangle normal lookup.
- **`next_volume(surf_idx, curr_vol_idx) -> int`**
  $O(1)$ topological lookup of the adjacent volume across `surf_idx` (`-1` if non-conformal or boundary).
- **`resolve_next_volume(surf_idx, curr_vol_idx, hit_pt, direction) -> int`**
  Returns `next_volume(...)` when conformal, falling back to `find_volume` nudged along `direction` for non-conformal boundaries.
- **`measure_volume(vol_idx) -> float`**
  Computes the closed volume of `vol_idx` (analytic when distilled by `Aether-ASD`, exact signed divergence theorem over triangles otherwise).
- **`measure_area(surf_idx) -> float`**
  Computes the total surface area of `surf_idx`.
- **`volume_bbox(vol_idx) -> tuple[np.ndarray, np.ndarray]`**
  Returns `(min_xyz, max_xyz)` axis-aligned bounding box of `vol_idx`.
- **`volume_is_watertight(vol_idx) -> bool`**
  Returns `True` if volume `vol_idx` passed load-time half-edge closure verification (`False` disables CSDF/convex/distance-cutoff shortcuts on that cell).
- **`stats() -> BuildStats`**
  Returns detailed hierarchy build timings, memory footprint, and CSDF/volume classification statistics.

---

### Engine Data Classes & Enums

#### `aethermc.BoundaryCondition`

| Member | Value | Meaning |
| --- | --- | --- |
| `BoundaryCondition.TRANSMISSION` | `0` | Normal interior interface between two volumes. |
| `BoundaryCondition.VACUUM` | `1` | Particle is terminated upon crossing. |
| `BoundaryCondition.REFLECTIVE` | `2` | Specular reflection using surface normal. |

#### `aethermc.RayHit`

| Field | Type | Description |
| --- | --- | --- |
| `dist` | `float` | Distance to boundary intersection (`inf` if none within `max_dist`). |
| `surf_idx` | `int` | 0-based surface index hit (`-1` if no hit / short-circuited). |
| `next_vol_idx` | `int` | 0-based volume index across the hit surface (`-1` if none). |
| `tri_id` | `int` | Global unique triangle ID hit (`-1` for analytic hits or misses). |
| `short_circuited` | `bool` | `True` if CSDF or inscribed primitive proved no boundary within `max_dist`. |

#### `aethermc.VolumeInfo` & `aethermc.SurfaceInfo`

```python
@dataclass(frozen=True)
class VolumeInfo:
    vol_idx: int
    global_id: int
    material: str
    is_implicit_complement: bool = False
    is_graveyard: bool = False

@dataclass(frozen=True)
class SurfaceInfo:
    surf_idx: int
    global_id: int
    fwd_vol_idx: int
    bwd_vol_idx: int
    boundary_condition: BoundaryCondition = BoundaryCondition.TRANSMISSION
```

#### `aethermc.BuildStats`

| Field | Type | Description |
| --- | --- | --- |
| `num_volumes` | `int` | Total number of volumes. |
| `num_surfaces` | `int` | Total number of surfaces. |
| `num_unique_tris` | `int` | Total unique triangles in the model. |
| `num_volume_tri_refs` | `int` | Total per-volume triangle references (two-sided surfaces count twice). |
| `num_convex_volumes` | `int` | Volumes compiled to the AVX-512 convex polytope fast path. |
| `num_small_volumes` | `int` | Volumes using direct SIMD scan. |
| `num_bvh_volumes` | `int` | Volumes accelerated by `NC-BVH8` + `QuadPack8`. |
| `num_inscribed_volumes` | `int` | Volumes with an exact inscribed safe sphere or Z-cylinder. |
| `csdf_shape` | `tuple[int, int, int]` | `(nx, ny, nz)` dimensions of the anisotropic CSDF grid. |
| `csdf_interior_voxels` | `int` | Number of CSDF voxels strictly inside a single volume. |
| `csdf_total_voxels` | `int` | Total voxels in the CSDF grid. |
| `build_time_bvh_ms` | `float` | Wall time to build BVHs, `QuadPack8`, and `Aether-ASD` (ms). |
| `build_time_csdf_ms` | `float` | Wall time to construct the anisotropic CSDF grid (ms). |
| `build_time_total_ms` | `float` | Total engine build wall time (ms). |
| `memory_bytes` | `int` | Resident memory footprint of all acceleration structures (bytes). |
| `num_non_watertight_volumes` | `int` | Count of volumes failing load-time half-edge watertightness checks. |

---

## Unstructured Tetrahedral Mesh (`AetherMesh`)

### `aethermc.TetMesh`

High-speed zero-MOAB tetrahedral volume mesh engine for unstructured Monte Carlo mesh tallies. Internally reorders hot stepping data along a 30-bit 3D Morton Z-order curve while keeping all external element indices strictly identical to the user's input ordering.

#### Constructors

- **`TetMesh.from_arrays(vertices, tets, *, length_multiplier=1.0) -> TetMesh`**
  Builds a `TetMesh` from `vertices` of shape `(N, 3)` (`float64`) and 0-based `tets` connectivity of shape `(M, 4)` (`int32`).
- **`TetMesh.from_file(filename, *, length_multiplier=1.0) -> TetMesh`**
  Loads a tetrahedral mesh directly from `.amsh`, legacy `.vtk` (ASCII or binary), or MOAB-compatible `.h5m` (pure HDF5, zero MOAB).
- **`TetMesh.from_box(lower_left, upper_right, shape=(10, 10, 10)) -> TetMesh`**
  Generates a conforming 6-tetrahedra-per-voxel mesh covering the axis-aligned box `[lower_left, upper_right]` with `shape = (nx, ny, nz)` voxels ($6 n_x n_y n_z$ tetrahedra).

#### Properties & Geometry Queries

| Method / Property | Returns | Description |
| --- | --- | --- |
| `num_vertices` *(property)* | `int` | Number of mesh vertices. |
| `num_tets` *(property)* | `int` | Number of tetrahedral elements. |
| `num_boundary_faces` *(property)* | `int` | Number of exterior boundary triangles. |
| `stats()` | `TetMeshStats` | Element counts, total volume, build time (ms), and memory usage (bytes). |
| `bbox()` | `(lo, hi)` | Axis-aligned mesh bounding box as two `(3,)` `float64` arrays. |
| `vertex(vert_idx)` / `vertices()` | `(3,)` / `(N, 3)` | Coordinates of one or all vertices. |
| `connectivity(tet_idx)` / `tets()` | `(4,)` / `(M, 4)` | 0-based vertex indices of one or all tetrahedra. |
| `volume(tet_idx)` / `volumes()` | `float` / `(M,)` | Exact positive volume of one or all tetrahedra. |
| `centroid(tet_idx)` / `centroids()` | `(3,)` / `(M, 3)` | Centroid of one or all tetrahedra. |

#### Point Location & Track-Length Crossing

- **`find_element(xyz, direction=None) -> int`**
  Returns the 0-based tetrahedron index containing `xyz` (`-1` if outside). Optional `direction` breaks ties on shared faces/boundaries.
- **`find_element_batch(points) -> np.ndarray`**
  OpenMP-parallel point location over `(N, 3)` coordinates, returning `(N,)` `int32` element indices.
- **`track_segments(r0, r1) -> tuple[np.ndarray, np.ndarray]`**
  Computes exact track-length crossings along the line segment $\mathbf{r}_0 \to \mathbf{r}_1$ (including non-convex exterior entry and cavity re-entry). Returns `(tet_indices, segment_lengths)` in physical length units.

#### Export Methods

- **`save_amsh(filename) -> None`**
  Writes the mesh to AetherMC's compact binary `.amsh` format.
- **`save_h5m(filename) -> None`**
  Writes a MOAB-compatible `.h5m` `Tet4` file using `h5py` (zero MOAB required).
- **`write_vtk(filename, cell_data=None) -> None`**
  Exports a legacy ASCII `.vtk` unstructured grid readable by ParaView/VisIt, with optional `cell_data: dict[str, np.ndarray]` mapping scalar field names to `(num_tets,)` arrays.

#### `aethermc.TetMeshStats`

| Field | Type | Description |
| --- | --- | --- |
| `num_vertices` | `int` | Number of vertices. |
| `num_tets` | `int` | Number of tetrahedra. |
| `num_boundary_faces` | `int` | Number of exterior boundary faces indexed in the boundary BVH8. |
| `total_volume` | `float` | Sum of all tetrahedral element volumes. |
| `build_time_ms` | `float` | Wall time for Morton reordering, plane precomputation, adjacency hashing, and BVH8 builds (ms). |
| `memory_bytes` | `int` | Total resident memory footprint of the `TetMesh` (bytes). |

??? example "Standalone `TetMesh` track-length query & VTK export"

    ```python
    import numpy as np
    import aethermc

    mesh = aethermc.TetMesh.from_box([-10, -10, -10], [10, 10, 10], shape=(8, 8, 8))
    tets, lengths = mesh.track_segments([-15.0, 0.2, 0.3], [15.0, 0.2, 0.3])
    print(f"Crossed {len(tets)} tets, total path inside box = {lengths.sum():.6f} cm")

    mesh.write_vtk("box_volumes.vtk", cell_data={"volume": mesh.volumes()})
    ```
