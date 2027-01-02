# C++17 & C ABI Reference (`libaethermc`)

`libaethermc` provides a native **C++17 API** (`namespace aethermc`) and a stable **C99/C11 ABI** (`extern "C"`) for embedding CAD ray tracing and unstructured tetrahedral mesh tracking in any Monte Carlo code (C, C++, Fortran, Rust, Julia).

| Header | Interface | Scope |
| --- | --- | --- |
| `#include "aethermc/aethermc.hpp"` | C++17 | `aethermc::Engine`, `Config`, `MeshInput`, `RayHit`, `BuildStats`, I/O helpers |
| `#include "aethermc/tetmesh.hpp"` | C++17 | `aethermc::TetMesh`, `TetMeshStats` |
| `#include "aethermc/aethermc_c.h"` | C ABI | Opaque `AetherMCEngine*` handle and flat-array functions |
| `#include "aethermc/tetmesh_c.h"` | C ABI | Opaque `AetherMCTetMesh*` handle and zero-copy segment tracking |

---

## Linking `libaethermc`

=== "CMake (`find_package`)"

    ```cmake
    find_package(AetherMC REQUIRED)
    add_executable(my_solver main.cpp)
    target_link_libraries(my_solver PRIVATE AetherMC::aethermc)
    ```

=== "Direct `g++` / `gcc`"

    ```bash
    # C++17 executable
    g++ -O3 -std=c++17 -fopenmp main.cpp \
      -I/path/to/AetherMC/include \
      -L/path/to/AetherMC/build/aethermc \
      -Wl,-rpath,/path/to/AetherMC/build/aethermc \
      -laethermc -o my_solver

    # C executable
    gcc -O3 -std=c11 embed.c \
      -I/path/to/AetherMC/include \
      -L/path/to/AetherMC/build/aethermc \
      -Wl,-rpath,/path/to/AetherMC/build/aethermc \
      -laethermc -lm -o embed
    ```

---

## C++17 CAD Engine (`aethermc/aethermc.hpp`)

### `aethermc::Config` & `aethermc::RayHit`

```cpp
namespace aethermc {

struct Config {
  bool enable_csdf = true;              // Anisotropic CSDF + inscribed safe sphere/cyl
  bool enable_convex_fastpath = true;   // AVX-512 PlanePack8 convex polytope solver
  bool enable_bvh8 = true;              // 8-wide NC-BVH8 + 16-tri QuadPack8 leaves
  int csdf_target_res = 64;             // Per-axis CSDF voxel target resolution
  int max_convex_planes = 48;           // Max planes for convex-polytope fast path
  int small_vol_tri_threshold = 16;     // Direct SIMD scan threshold (no BVH)
  double neg_hit_tol = 1e-11;           // Negative-t corner roundoff tolerance
  bool enable_analytic_surfaces = false; // Pillar 5: Opt-in Aether-ASD (Config or AETHERMC_ANALYTIC=1)
};

struct RayHit {
  double dist = std::numeric_limits<double>::infinity();
  int32_t surf_idx = -1;        // 0-based surface index (-1 on miss)
  int32_t next_vol_idx = -1;    // 0-based adjacent volume across surf_idx (-1 if none)
  int32_t tri_id = -1;          // Unique triangle ID for history & normal lookup
  bool short_circuited = false; // True if CSDF/inscribed sphere proved no hit <= max_dist
};

} // namespace aethermc
```

### `aethermc::MeshInput` & Standalone File I/O

```cpp
enum class BoundaryCondition : uint8_t { TRANSMISSION = 0, VACUUM = 1, REFLECTIVE = 2 };

struct VolumeMeta {
  int32_t global_id = 0;
  std::string material;
  bool is_implicit_complement = false;
  bool is_graveyard = false;
};

struct SurfaceMeta {
  int32_t global_id = 0;
  int32_t fwd_vol_idx = -1; // Outward normal matches (v1 - v0) x (v2 - v0)
  int32_t bwd_vol_idx = -1; // Opposite-side volume (-1 if boundary/non-conformal)
  BoundaryCondition bc = BoundaryCondition::TRANSMISSION;
};

struct MeshInput {
  std::vector<double> vertices;      // 3 * N_verts
  std::vector<int32_t> triangles;    // 3 * N_tris (0-based vertex indices)
  std::vector<int32_t> tri_surf_idx; // N_tris (0-based surface index per triangle)
  std::vector<VolumeMeta> volumes;
  std::vector<SurfaceMeta> surfaces;
};

bool save_amc(const std::string& filename, const MeshInput& input);
bool load_amc(const std::string& filename, MeshInput& out, double length_multiplier = 1.0);
bool load_h5m(const std::string& filename, MeshInput& out, double length_multiplier = 1.0);
bool load_file(const std::string& filename, MeshInput& out, double length_multiplier = 1.0);
```

!!! note "Pure-HDF5 `.h5m` Reader Semantics"
    `load_h5m` reads both sparse and dense `GEOM_SENSE_2` tags, honors `mat:<name>_comp` implicit complement assignments, requires exact `graveyard` group matches, rejects invalid `boundary:` conditions, and preserves unassigned volume material strings as `""` so downstream callers (such as OpenMC) can diagnose missing materials explicitly.

### `aethermc::Engine`

| Method | Signature / Behavior |
| --- | --- |
| **Construct** | `Engine()` or `explicit Engine(const Config& cfg)` |
| **Build / Load** | `bool build(const MeshInput& input)` · `bool load_and_build(const std::string& filename, double length_multiplier = 1.0)` |
| **Single-Ray Fire** | `RayHit ray_fire(int32_t vol_idx, const double org[3], const double dir[3], double max_dist = +inf, int32_t exclude_tri_id = -1, int ray_orientation = 1) const` |
| **Batch Ray Fire** | `void ray_fire_batch(int64_t n_rays, const int32_t* vol_indices, const double* origins, const double* directions, const double* max_dists, double* out_dists, int32_t* out_surfs, int32_t* out_next_vols, int32_t* out_tri_ids = nullptr) const` |
| **Point Location** | `int point_in_volume(int32_t vol_idx, const double xyz[3], const double* uvw = nullptr) const` · `int32_t find_volume(const double xyz[3], const double* uvw = nullptr) const` · `void find_volume_batch(int64_t n_pts, const double* points, const double* dirs, int32_t* out_vols) const` |
| **Short-Circuit** | `bool can_short_circuit(int32_t vol_idx, const double xyz[3], double max_dist) const` *(inline zero-`sqrt()` isotropic safety test)* |
| **Normals & Topology** | `void get_normal(int32_t surf_idx, const double xyz[3], double normal_out[3], int32_t last_tri_id = -1) const` · `int32_t next_volume(int32_t surf_idx, int32_t curr_vol_idx) const` · `int32_t resolve_next_volume(int32_t surf_idx, int32_t curr_vol_idx, const double hit_pt[3], const double dir[3]) const` |
| **Measurements** | `double measure_volume(int32_t vol_idx) const` · `double measure_area(int32_t surf_idx) const` · `double ray_fire_surface(int32_t surf_idx, const double org[3], const double dir[3]) const` |
| **Accessors** | `num_volumes()`, `num_surfaces()`, `implicit_complement_idx()`, `volume_is_watertight(idx)`, `is_watertight()`, `volume(idx)`, `surface(idx)`, `stats()`, `config()` |

??? example "Minimal C++17 CAD Ray-Tracing Example"

    ```cpp
    #include "aethermc/aethermc.hpp"
    #include <iostream>

    int main() {
      aethermc::Engine eng;
      if (!eng.load_and_build("tokamak.h5m")) return 1;

      double pos[3] = {620.0, 0.0, 0.0};
      double dir[3] = {1.0, 0.0, 0.0};
      int32_t vol = eng.find_volume(pos, dir);
      auto hit = eng.ray_fire(vol, pos, dir, /*max_dist=*/12.0);

      std::cout << "vol=" << vol << " dist=" << hit.dist
                << " next_vol=" << hit.next_vol_idx
                << " short_circuited=" << hit.short_circuited << "\n";
      return 0;
    }
    ```

---

## C++17 Tetrahedral Mesh (`aethermc/tetmesh.hpp`)

### `aethermc::TetMesh`

| Method | Signature / Behavior |
| --- | --- |
| **Build / Load** | `bool build(int32_t n_verts, const double* vertices, int32_t n_tets, const int32_t* tets, double length_multiplier = 1.0)` · `bool load_file(const std::string& filename, double length_multiplier = 1.0)` |
| **Export** | `bool save_amsh(const std::string& filename) const` · `bool write_vtk(const std::string& filename, const std::vector<std::pair<std::string, std::vector<double>>>& cell_data = {}) const` |
| **Point Location** | `int32_t find_element(const double xyz[3], const double* dir = nullptr) const` · `void find_element_batch(int64_t n_pts, const double* points, int32_t* out_tets) const` |
| **Track Segments** | `void track_segments(const double r0[3], const double r1[3], std::vector<int32_t>& out_tets, std::vector<double>& out_lengths) const` |
| **Zero-Copy Track** | `int32_t track_segments_direct(const double r0[3], const double r1[3], bool normalize, int32_t* out_tets, double* out_lengths, int32_t max_out) const` *(returns total crossing count; when `normalize=true`, writes `seg_len / |r1 - r0|`)* |
| **Geometry Queries** | `num_vertices()`, `num_tets()`, `num_boundary_faces()`, `volume(tet_idx)`, `centroid(tet_idx, out)`, `vertex(vert_idx, out)`, `connectivity(tet_idx, out)`, `bbox(min_out, max_out)`, `stats()` |

---

## Stable C ABI (`aethermc_c.h` & `tetmesh_c.h`)

Both headers are pure C99-compatible (`extern "C"`) with opaque handles (`AetherMCEngine*`, `AetherMCTetMesh*`) and plain POD structs (`AetherMCConfig`, `AetherMCRayHit`, `AetherMCStats`, `AetherMCTetMeshStats`).

### CAD Engine C Functions (`aethermc/aethermc_c.h`)

| Group | Functions |
| --- | --- |
| **Lifecycle & Build** | `aethermc_default_config`, `aethermc_create`, `aethermc_destroy`, `aethermc_build`, `aethermc_load_file` |
| **Ray Tracing** | `aethermc_ray_fire`, `aethermc_ray_fire_batch`, `aethermc_ray_fire_surface` |
| **Point Location** | `aethermc_point_in_volume`, `aethermc_find_volume`, `aethermc_find_volume_batch` |
| **Topology & Normals** | `aethermc_get_normal`, `aethermc_next_volume`, `aethermc_resolve_next_volume` |
| **Measurements & Metadata** | `aethermc_measure_volume`, `aethermc_measure_area`, `aethermc_volume_bbox`, `aethermc_num_volumes`, `aethermc_num_surfaces`, `aethermc_implicit_complement_idx`, `aethermc_volume_global_id`, `aethermc_volume_material`, `aethermc_volume_is_implicit_complement`, `aethermc_volume_is_graveyard`, `aethermc_volume_is_watertight`, `aethermc_is_watertight`, `aethermc_surface_global_id`, `aethermc_surface_bc`, `aethermc_stats` |

### Tetrahedral Mesh C Functions (`aethermc/tetmesh_c.h`)

| Group | Functions |
| --- | --- |
| **Lifecycle & I/O** | `aethermc_tetmesh_create`, `aethermc_tetmesh_destroy`, `aethermc_tetmesh_build`, `aethermc_tetmesh_load_file`, `aethermc_tetmesh_save_amsh`, `aethermc_tetmesh_write_vtk` |
| **Queries** | `aethermc_tetmesh_find_element`, `aethermc_tetmesh_find_element_batch`, `aethermc_tetmesh_track_segments`, `aethermc_tetmesh_track_segments_norm` |
| **Accessors** | `aethermc_tetmesh_num_vertices`, `aethermc_tetmesh_num_tets`, `aethermc_tetmesh_num_boundary_faces`, `aethermc_tetmesh_volume`, `aethermc_tetmesh_centroid`, `aethermc_tetmesh_vertex`, `aethermc_tetmesh_connectivity`, `aethermc_tetmesh_bbox`, `aethermc_tetmesh_stats` |

??? example "Minimal C Embedding (`aethermc_c.h`)"

    ```c
    #include "aethermc/aethermc_c.h"
    #include <math.h>
    #include <stdio.h>

    int main(void) {
      AetherMCConfig cfg = aethermc_default_config();
      AetherMCEngine* eng = aethermc_create(&cfg);
      if (!aethermc_load_file(eng, "assembly.amc", 1.0)) {
        fprintf(stderr, "Failed to load geometry\n");
        aethermc_destroy(eng);
        return 1;
      }

      double pos[3] = {0.0, 0.0, 0.0};
      double dir[3] = {1.0, 0.0, 0.0};
      int32_t vol = aethermc_find_volume(eng, pos, dir);
      AetherMCRayHit hit = aethermc_ray_fire(eng, vol, pos, dir, INFINITY, -1, 1);

      printf("vol=%d (%s) -> hit dist=%.6f surf=%d next_vol=%d\n",
             vol, aethermc_volume_material(eng, vol),
             hit.dist, hit.surf_idx, hit.next_vol_idx);

      aethermc_destroy(eng);
      return 0;
    }
    ```
