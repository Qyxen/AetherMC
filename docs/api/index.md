# API Reference

AetherMC exposes three clean, zero-MOAB interfaces backed by the same C++17 / OpenMP / SIMD shared library (`libaethermc`):

<div class="grid cards" markdown>

-   :material-language-python:{ .lg .middle } **Python API (`aethermc`)**

    ---

    Load `.h5m`, `.stl`, and `.amc` CAD assemblies, run single-ray or OpenMP-parallel vectorized ray tracing, and build or query `TetMesh` unstructured volume meshes.

    [:octicons-arrow-right-24: Python Reference](python.md)

-   :material-atom:{ .lg .middle } **OpenMC Integration**

    ---

    Use `openmc.AetherMCUniverse` for CAD transport and `openmc.UnstructuredMesh(..., library="aethermc")` for tetrahedral tallies, XML schemas, and runtime controls.

    [:octicons-arrow-right-24: OpenMC Reference](openmc.md)

-   :material-language-cpp:{ .lg .middle } **C++17 & C ABI (`libaethermc`)**

    ---

    Embed `aethermc::Engine` and `aethermc::TetMesh` directly in C++17 codes, or link any C / Fortran / Rust / Julia solver against `aethermc_c.h` and `tetmesh_c.h`.

    [:octicons-arrow-right-24: C++ & C ABI Reference](cpp.md)

</div>

---

## Supported File Formats

| Format | Role | Dependencies | Readers / Writers |
| --- | --- | --- | --- |
| **`.h5m`** (Tri3 CAD) | MOAB/DAGMC surface-mesh CAD geometry | Pure HDF5 (`libhdf5` / `h5py`) — **zero MOAB** | `aethermc.from_h5m`, `openmc.AetherMCUniverse`, `Engine::load_and_build` |
| **`.stl`** (Binary / ASCII) | Multi-part CAD surface meshes with vertex welding & shared-face stitching | Zero external dependencies | `aethermc.from_stl`, `aethermc.load_stl_arrays`, `write_stl_binary` |
| **`.amc`** | Compact native binary CAD container (welded vertices, surfaces, materials, BCs) | Zero external dependencies | `aethermc.save_amc`, `aethermc.from_amc`, `Engine.export_amc`, `openmc.AetherMCUniverse` |
| **`.h5m`** (Tet4 Mesh) | MOAB-compatible tetrahedral volume mesh | Pure HDF5 (`libhdf5` / `h5py`) — **zero MOAB** | `TetMesh.from_file`, `TetMesh.save_h5m`, `openmc.UnstructuredMesh(..., library="aethermc")` |
| **`.vtk`** (Legacy ASCII / Binary) | Unstructured tetrahedral mesh & ParaView tally output | Zero external dependencies | `TetMesh.from_file`, `TetMesh.write_vtk`, OpenMC `output=True` |
| **`.amsh`** | Compact native binary Tet4 mesh container | Zero external dependencies | `TetMesh.from_file`, `TetMesh.save_amsh`, `openmc.UnstructuredMesh` (auto-detected) |

---

## Runtime Environment Variables

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `AETHERMC_ANALYTIC` | `0` \| `1` | `0` (disabled) | Overrides `Config.enable_analytic_surfaces` at runtime. Faceted-mesh parity with DAGMC / Double-Down / XDG is active by default; set `AETHERMC_ANALYTIC=1` to opt into `Aether-ASD` analytic surface distillation. |
| `OMP_NUM_THREADS` | integer $\ge 1$ | system default | Controls OpenMP thread count for parallel BVH/CSDF construction, `ray_fire_batch`, `find_volume_batch`, `find_element_batch`, and OpenMC transport. |

---

## Coordinate & Indexing Conventions

- **Units:** Lengths are dimensionless in the standalone engine (typically centimeters to match OpenMC). All loaders accept a `length_multiplier` scaling factor (e.g., `0.1` to convert millimeters to centimeters).
- **Indexing:** All volume, surface, vertex, triangle, and tetrahedron indices in the Python, C++, and C APIs are **0-based** (`int32`). Original DAGMC/CAD entity IDs are preserved separately in `VolumeInfo.global_id` and `SurfaceInfo.global_id`.
- **Thread Safety:** Once built, all query methods on `Engine` and `TetMesh` (`ray_fire`, `find_volume`, `point_in_volume`, `get_normal`, `find_element`, `track_segments`) are **read-only, lock-free, and 100% thread-safe** with zero heap allocations on the hot path.
