#ifndef AETHERMC_HPP
#define AETHERMC_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "moab/Core.hpp"
#include "moab/GeomTopoTool.hpp"

namespace aethermc {

// =============================================================================
// Configuration & Ablation Controls
// =============================================================================
struct Config {
  bool enable_csdf = true;             // Pillar 2: Anisotropic CSDF + Inscribed Safe-Sphere/Cyl
  bool enable_convex_fastpath = true;  // Pillar 3: Exact AVX-512 convex polytope solver
  bool enable_bvh8 = true;             // Pillar 4: 8-wide BVH + Pure AVX-512 FP64 Woop-8
  int csdf_target_res = 64;            // Per-axis voxel resolution (anisotropic up to target^3)
  int max_convex_planes = 24;          // Max planes for convex-polytope fast path (1-3 AVX512 packs)
  int small_vol_tri_threshold = 16;    // Direct SIMD scan threshold (no BVH)
  double neg_hit_tol = 1e-11;          // Tiny negative-t tolerance for corner roundoff
};

// =============================================================================
// Ray-fire result (zero-allocation POD)
// =============================================================================
struct RayHit {
  double dist = std::numeric_limits<double>::infinity();
  int32_t surf_idx = -1;       // 0-based surface index in AetherMC Engine
  int32_t next_vol_idx = -1;   // 0-based volume index across hit surface (-1 if none)
  int32_t tri_id = -1;         // Global unique triangle ID (for exact history & normal)
  bool short_circuited = false;// True if CSDF/Inscribed proved no boundary within max_dist
};

// =============================================================================
// Engine Statistics
// =============================================================================
struct BuildStats {
  int32_t num_volumes = 0;
  int32_t num_surfaces = 0;
  int32_t num_unique_tris = 0;
  int32_t num_volume_tri_refs = 0;
  int32_t num_convex_volumes = 0;
  int32_t num_small_volumes = 0;
  int32_t num_bvh_volumes = 0;
  int32_t num_inscribed_volumes = 0;
  int32_t csdf_nx = 0, csdf_ny = 0, csdf_nz = 0;
  int32_t csdf_interior_voxels = 0;
  int32_t csdf_total_voxels = 0;
  double build_time_bvh_ms = 0.0;
  double build_time_csdf_ms = 0.0;
  double build_time_total_ms = 0.0;
  size_t memory_bytes = 0;
};

// =============================================================================
// Internal Cache-Aligned SIMD Data Structures (Single-Pass Pure FP64 Woop-8!)
// =============================================================================

// 8-triangle FP64 SoA packet (672B -> 704B aligned, ZERO indirection!)
struct alignas(64) TriPack8 {
  double v[3][3][8];     // 576B: v[vertex 0..2][axis 0..2][lane 0..7]
  int32_t surf_idx[8];   // 32B
  int32_t next_vol[8];   // 32B
  int32_t tri_id[8];     // 32B
  int32_t count;         // 4B
  int32_t pad[7];
};

// 8-triangle FP64 SoA packet for Global Surface BVH (two-sided volume lookup)
struct alignas(64) GlobalTriPack8 {
  double v[3][3][8];
  int32_t surf_idx[8];
  int32_t fwd_vol[8];
  int32_t bwd_vol[8];
  int32_t tri_id[8];
  int32_t count;
  int32_t pad[7];
};

// 8-wide conservative FP32 BVH node (256 bytes = 4 cache lines)
struct alignas(64) BVH8Node {
  float min_x[8];
  float max_x[8];
  float min_y[8];
  float max_y[8];
  float min_z[8];
  float max_z[8];
  int32_t child[8];
  int32_t pad[8];
};

// 8-plane FP64 SoA packet for AVX-512 exact convex-polytope exit solver
struct alignas(64) PlanePack8 {
  double nx[8];
  double ny[8];
  double nz[8];
  double d[8];
  int32_t surf_idx[8];
  int32_t next_vol[8];
  int32_t rep_tri_id[8];
  int32_t count;
  int32_t pad[7];
};

// Conservative Signed-Distance Field Voxel (8 bytes)
struct CSDFVoxel {
  float safe_dist;   // Conservative lower bound on dist(voxel_center, nearest tri); 0 if boundary
  int32_t vol_idx;   // >= 0 if entire voxel strictly inside vol_idx; -1 if boundary/unknown
};

enum class VolumeAccelType : uint8_t {
  EMPTY = 0,
  CONVEX_PLANES = 1,
  SMALL_DIRECT = 2,
  BVH8 = 3
};

struct VolumeData {
  moab::EntityHandle handle = 0;
  int32_t vol_idx = -1;
  int32_t global_id = -1;
  bool is_implicit_complement = false;
  bool is_graveyard = false;
  bool use_csdf = false;
  VolumeAccelType accel_type = VolumeAccelType::EMPTY;

  double bbox_min[3] = {0.0, 0.0, 0.0};
  double bbox_max[3] = {0.0, 0.0, 0.0};
  double diag_scale = 1.0;

  // Per-Volume Exact Inscribed Safe Sphere (handles small spheres/pebbles/boxes in 2 ns!)
  bool has_inscribed_sphere = false;
  double ins_center[3] = {0.0, 0.0, 0.0};
  double ins_radius = 0.0;

  // Per-Volume Exact Inscribed Z-Cylinder (handles tall thin fuel pins in 3 ns!)
  bool has_inscribed_cyl = false;
  double cyl_cx = 0.0, cyl_cy = 0.0;
  double cyl_r_in = 0.0;
  double cyl_zmin = 0.0, cyl_zmax = 0.0;

  // Convex polytope fast path
  int32_t plane_pack_offset = 0;
  int32_t plane_pack_count = 0;

  // BVH8 / Direct SIMD pack ranges
  int32_t node_offset = 0;
  int32_t node_count = 0;
  int32_t pack_offset = 0;
  int32_t pack_count = 0;
  int32_t num_tris = 0;
};

struct SurfaceData {
  moab::EntityHandle handle = 0;
  int32_t surf_idx = -1;
  int32_t global_id = -1;
  int32_t fwd_vol_idx = -1;
  int32_t bwd_vol_idx = -1;
};

struct TriNormal {
  double nx, ny, nz;
  int32_t surf_idx;
};

// =============================================================================
// aethermc::Engine: High-Performance Watertight CAD Geometry Engine
// =============================================================================
class Engine {
public:
  Engine() = default;
  explicit Engine(const Config& cfg) : cfg_(cfg) {}

  moab::ErrorCode build_from_moab(
      moab::Interface* mbi,
      moab::GeomTopoTool* gtt,
      const std::vector<moab::EntityHandle>& ordered_vols = {},
      const std::vector<moab::EntityHandle>& ordered_surfs = {},
      moab::EntityHandle graveyard_vol = 0);

  moab::ErrorCode load_and_build(const std::string& filename);

  RayHit ray_fire(
      int32_t vol_idx,
      const double org[3],
      const double dir[3],
      double max_dist = std::numeric_limits<double>::infinity(),
      int32_t exclude_tri_id = -1,
      int ray_orientation = 1) const;

  int point_in_volume(
      int32_t vol_idx,
      const double xyz[3],
      const double* uvw = nullptr) const;

  int32_t find_volume(
      const double xyz[3],
      const double* uvw = nullptr) const;

  void get_normal(
      int32_t surf_idx,
      const double xyz[3],
      double normal_out[3],
      int32_t last_tri_id = -1) const;

  inline int32_t next_volume(int32_t surf_idx, int32_t curr_vol_idx) const {
    const auto& s = surfaces_[surf_idx];
    if (s.fwd_vol_idx == curr_vol_idx) return s.bwd_vol_idx;
    if (s.bwd_vol_idx == curr_vol_idx) return s.fwd_vol_idx;
    return -1;
  }

  // Ultra-fast zero-sqrt collision short-circuit (Per-Volume Inscribed + Anisotropic CSDF!)
  inline bool can_short_circuit(
      int32_t vol_idx, const double xyz[3], double max_dist) const {
    const VolumeData& vd = volumes_[vol_idx];

    // 1. Per-volume exact inscribed sphere (2 ns!)
    if (vd.has_inscribed_sphere && max_dist < vd.ins_radius) {
      double dx = xyz[0] - vd.ins_center[0];
      double dy = xyz[1] - vd.ins_center[1];
      double dz = xyz[2] - vd.ins_center[2];
      double rem = vd.ins_radius - max_dist;
      if ((dx * dx + dy * dy + dz * dz) < (rem * rem)) return true;
    }

    // 2. Per-volume exact inscribed Z-cylinder (3 ns!)
    if (vd.has_inscribed_cyl && max_dist < vd.cyl_r_in) {
      if (xyz[2] - vd.cyl_zmin > max_dist && vd.cyl_zmax - xyz[2] > max_dist) {
        double dx = xyz[0] - vd.cyl_cx;
        double dy = xyz[1] - vd.cyl_cy;
        double rem = vd.cyl_r_in - max_dist;
        if ((dx * dx + dy * dy) < (rem * rem)) return true;
      }
    }

    // 3. Global Anisotropic CSDF Voxel Grid (3 ns, only for volumes with CSDF interior coverage!)
    if (vd.use_csdf) {
      const int ix = static_cast<int>((xyz[0] - csdf_min_[0]) * csdf_inv_dx_[0]);
      const int iy = static_cast<int>((xyz[1] - csdf_min_[1]) * csdf_inv_dx_[1]);
      const int iz = static_cast<int>((xyz[2] - csdf_min_[2]) * csdf_inv_dx_[2]);
      if (static_cast<unsigned>(ix) < static_cast<unsigned>(csdf_nx_) &&
          static_cast<unsigned>(iy) < static_cast<unsigned>(csdf_ny_) &&
          static_cast<unsigned>(iz) < static_cast<unsigned>(csdf_nz_)) {
        const CSDFVoxel v = csdf_voxels_[(iz * csdf_ny_ + iy) * csdf_nx_ + ix];
        if (v.vol_idx == vol_idx) {
          const double D = static_cast<double>(v.safe_dist);
          if (max_dist < D) {
            const double cx = csdf_min_[0] + (ix + 0.5) * csdf_dx_[0];
            const double cy = csdf_min_[1] + (iy + 0.5) * csdf_dx_[1];
            const double cz = csdf_min_[2] + (iz + 0.5) * csdf_dx_[2];
            const double dx = xyz[0] - cx;
            const double dy = xyz[1] - cy;
            const double dz = xyz[2] - cz;
            const double rem = D - max_dist;
            if ((dx * dx + dy * dy + dz * dz) < (rem * rem)) return true;
          }
        }
      }
    }
    return false;
  }

  double ray_fire_surface(
      int32_t surf_idx, const double org[3], const double dir[3]) const;

  int32_t num_volumes() const { return static_cast<int32_t>(volumes_.size()); }
  int32_t num_surfaces() const { return static_cast<int32_t>(surfaces_.size()); }
  int32_t implicit_complement_idx() const { return implicit_complement_idx_; }
  const VolumeData& volume(int32_t idx) const { return volumes_[idx]; }
  const SurfaceData& surface(int32_t idx) const { return surfaces_[idx]; }
  const BuildStats& stats() const { return stats_; }
  const Config& config() const { return cfg_; }
  int32_t vol_index_by_handle(moab::EntityHandle h) const {
    auto it = vol_handle_to_idx_.find(h);
    return it == vol_handle_to_idx_.end() ? -1 : it->second;
  }
  int32_t surf_index_by_handle(moab::EntityHandle h) const {
    auto it = surf_handle_to_idx_.find(h);
    return it == surf_handle_to_idx_.end() ? -1 : it->second;
  }
  moab::Interface* owned_moab() const { return owned_mbi_.get(); }
  moab::GeomTopoTool* owned_gtt() const { return owned_gtt_.get(); }

private:
  struct RawTri {
    double v[3][3];
    int32_t surf_idx;
    int32_t next_vol;
    int32_t bwd_vol;
    int32_t tri_id;
  };

  struct PerVolBuildResult {
    std::vector<BVH8Node> nodes;
    std::vector<TriPack8> packs;
    std::vector<PlanePack8> plane_packs;
  };

  void build_single_volume(
      VolumeData& vd, const std::vector<RawTri>& tris, PerVolBuildResult& out) const;
  bool try_build_convex(
      const VolumeData& vd, const std::vector<RawTri>& tris, std::vector<PlanePack8>& out_planes) const;
  void compute_inscribed_primitives(
      VolumeData& vd, const std::vector<RawTri>& tris) const;
  void build_global_bvh8(const std::vector<RawTri>& global_tris);
  void build_csdf_grid();

  double closest_dist2_global(const double pt[3], int32_t* nearest_tri_id = nullptr) const;
  int32_t find_volume_ray(const double xyz[3], const double dir[3]) const;

  RayHit ray_fire_convex(
      const VolumeData& vd, const double org[3], const double dir[3],
      double max_dist, int32_t exclude_tri_id, int ray_orientation) const;
  int point_in_volume_convex(const VolumeData& vd, const double xyz[3]) const;
  RayHit ray_fire_bvh8(
      const VolumeData& vd, const double org[3], const double dir[3],
      double max_dist, int32_t exclude_tri_id, int ray_orientation) const;

  Config cfg_;
  BuildStats stats_;

  std::unique_ptr<moab::Core> owned_mbi_;
  std::unique_ptr<moab::GeomTopoTool> owned_gtt_;

  std::vector<VolumeData> volumes_;
  std::vector<SurfaceData> surfaces_;
  std::unordered_map<moab::EntityHandle, int32_t> vol_handle_to_idx_;
  std::unordered_map<moab::EntityHandle, int32_t> surf_handle_to_idx_;
  int32_t implicit_complement_idx_ = -1;

  std::vector<BVH8Node> vol_nodes_;
  std::vector<TriPack8> vol_packs_;
  std::vector<PlanePack8> plane_packs_;

  std::vector<BVH8Node> global_nodes_;
  std::vector<GlobalTriPack8> global_packs_;

  std::vector<TriNormal> tri_normals_;

  bool csdf_enabled_ = false;
  double csdf_min_[3] = {0.0, 0.0, 0.0};
  double csdf_max_[3] = {0.0, 0.0, 0.0};
  double csdf_dx_[3] = {1.0, 1.0, 1.0};
  double csdf_inv_dx_[3] = {1.0, 1.0, 1.0};
  int32_t csdf_nx_ = 0, csdf_ny_ = 0, csdf_nz_ = 0;
  std::vector<CSDFVoxel> csdf_voxels_;
};

} // namespace aethermc

#endif // AETHERMC_HPP
