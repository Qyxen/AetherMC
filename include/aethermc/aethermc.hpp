#ifndef AETHERMC_HPP
#define AETHERMC_HPP

#include "aethermc/asd.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace aethermc {

// =============================================================================
// Configuration & Ablation Controls
// =============================================================================
struct Config {
  bool enable_csdf = true;              // Pillar 2: Anisotropic CSDF + Inscribed Safe-Sphere/Cyl
  bool enable_convex_fastpath = true;   // Pillar 3: Exact AVX-512 convex polytope solver
  bool enable_bvh8 = true;              // Pillar 4: 8-wide NC-BVH8 + AVX-512 FP64 QuadPack8
  int csdf_target_res = 64;             // Per-axis voxel resolution (anisotropic up to target^3)
  int max_convex_planes = 48;           // Max planes for convex-polytope fast path
  int small_vol_tri_threshold = 16;     // Direct SIMD scan threshold (no BVH)
  double neg_hit_tol = 1e-11;           // Tiny negative-t tolerance for corner roundoff
  bool enable_analytic_surfaces = false; // Pillar 5: Aether-ASD (opt-in via Config or AETHERMC_ANALYTIC=1)
};

// =============================================================================
// Zero-Dependency Geometry Input Representation
// =============================================================================
enum class BoundaryCondition : uint8_t {
  TRANSMISSION = 0,
  VACUUM = 1,
  REFLECTIVE = 2
};

struct VolumeMeta {
  int32_t global_id = 0;
  std::string material;
  bool is_implicit_complement = false;
  bool is_graveyard = false;
};

struct SurfaceMeta {
  int32_t global_id = 0;
  int32_t fwd_vol_idx = -1; // Volume whose outward normal matches (v1-v0)x(v2-v0)
  int32_t bwd_vol_idx = -1; // Volume on opposite side (-1 if boundary/non-conformal)
  BoundaryCondition bc = BoundaryCondition::TRANSMISSION;
};

struct AnalyticPatchMeta {
  int32_t surf_idx = -1;
  AnalyticKind kind = AnalyticKind::FREEFORM;
  bool has_caps = false;
  bool has_sector = false;
  double sign_fwd = 1.0; // +1 if fwd_vol is inside surface (normal fwd->bwd), -1 if outside
  double p0[3] = {0.0, 0.0, 0.0};
  double ax[3] = {0.0, 0.0, 1.0};
  double r = 0.0;
  double r_in = 0.0;
  double len = 0.0;
  double sec_n0[3] = {0.0, 0.0, 0.0};
  double sec_n1[3] = {0.0, 0.0, 0.0};
};

struct MeshInput {
  std::vector<double> vertices;      // 3 * N_verts: [x0,y0,z0, x1,y1,z1, ...]
  std::vector<int32_t> triangles;    // 3 * N_tris:  [v0,v1,v2, ...] (0-based vertex indices)
  std::vector<int32_t> tri_surf_idx; // N_tris:      0-based surface index per triangle
  std::vector<VolumeMeta> volumes;   // N_vols
  std::vector<SurfaceMeta> surfaces; // N_surfs
  std::vector<AnalyticPatchMeta> analytic_patches; // Optional exact analytic surface patches
};

// =============================================================================
// Ray-fire result (zero-allocation POD)
// =============================================================================
struct RayHit {
  double dist = std::numeric_limits<double>::infinity();
  int32_t surf_idx = -1;        // 0-based surface index in AetherMC Engine
  int32_t next_vol_idx = -1;    // 0-based volume index across hit surface (-1 if none)
  int32_t tri_id = -1;          // Global unique triangle ID (for exact history & normal)
  bool short_circuited = false; // True if CSDF/Inscribed proved no boundary within max_dist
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
  int32_t num_non_watertight_volumes = 0;
};

// =============================================================================
// Internal Cache-Aligned SIMD Data Structures (16-Tri Shared-Diagonal QuadPack8!)
// =============================================================================

struct alignas(64) QuadPack8 {
  double v[4][3][8];     // 768B: v[0=A,1=B,2=C,3=D][axis 0..2][lane 0..7] -> T1=(A,B,C), T2=(A,C,D)
  int32_t surf_idx[8];   //  32B
  int32_t next_vol[8];   //  32B
  int32_t tri_id1[8];    //  32B (T1 = A,B,C)
  int32_t tri_id2[8];    //  32B (T2 = A,C,D; -1 if unpaired lone triangle)
  int32_t count;         //   4B
  int32_t pad[15];       //  60B -> 960B (vs 1408B for 2x TriPack8 = 32% smaller!)
};

struct alignas(64) GlobalTriPack8 {
  double v[3][3][8];
  int32_t surf_idx[8];
  int32_t fwd_vol[8];
  int32_t bwd_vol[8];
  int32_t tri_id[8];
  int32_t count;
  int32_t pad[7];
};

struct alignas(64) BVH8Node {
  float min_x[8];
  float max_x[8];
  float min_y[8];
  float max_y[8];
  float min_z[8];
  float max_z[8];
  int32_t child[8];
  // Zero-overhead quantized normal cone (occupies former 32B padding, 0 extra bytes!)
  int8_t cn_x[8];
  int8_t cn_y[8];
  int8_t cn_z[8];
  int8_t cn_thresh[8]; // Cull exiting ray if (q . u < cn_thresh); -128 disables culling
};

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

struct CSDFVoxel {
  float safe_dist;   // Conservative lower bound on dist(voxel_center, nearest global tri)
  int32_t vol_idx;   // >=0: entire voxel in vol_idx; <=-2: center in -(vol_idx+2); -1: empty
};

enum class VolumeAccelType : uint8_t {
  EMPTY = 0,
  CONVEX_PLANES = 1,
  SMALL_DIRECT = 2,
  BVH8 = 3
};

struct VolumeData {
  int32_t vol_idx = -1;
  int32_t global_id = -1;
  std::string material;
  bool is_implicit_complement = false;
  bool is_graveyard = false;
  bool is_watertight = false;
  bool use_csdf = false;
  bool has_analytic = false;
  VolumeAccelType accel_type = VolumeAccelType::EMPTY;

  double bbox_min[3] = {0.0, 0.0, 0.0};
  double bbox_max[3] = {0.0, 0.0, 0.0};
  double diag_scale = 1.0;

  // Per-Volume Exact Inscribed Safe Sphere
  bool has_inscribed_sphere = false;
  double ins_center[3] = {0.0, 0.0, 0.0};
  double ins_radius = 0.0;

  // Per-Volume Exact Inscribed Z-Cylinder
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
  int32_t surf_idx = -1;
  int32_t global_id = -1;
  int32_t fwd_vol_idx = -1;
  int32_t bwd_vol_idx = -1;
  BoundaryCondition bc = BoundaryCondition::TRANSMISSION;
};

struct TriNormal {
  double nx, ny, nz;
  int32_t surf_idx;
};

// =============================================================================
// aethermc::Engine: Zero-Dependency Watertight CAD Monte Carlo Geometry Engine
// =============================================================================
class Engine {
public:
  Engine() = default;
  explicit Engine(const Config& cfg) : cfg_(cfg) {}

  // Build acceleration hierarchy directly from flat geometry/topology arrays (ZERO MOAB/DAGMC!)
  bool build(const MeshInput& input);

  // Primary ray-fire query (100% thread-safe, zero heap allocation)
  RayHit ray_fire(
      int32_t vol_idx,
      const double org[3],
      const double dir[3],
      double max_dist = std::numeric_limits<double>::infinity(),
      int32_t exclude_tri_id = -1,
      int ray_orientation = 1) const;

  // OpenMP-parallel batch ray-fire (ideal for Python/NumPy & event-based transport!)
  void ray_fire_batch(
      int64_t n_rays,
      const int32_t* vol_indices,
      const double* origins,      // 3 * n_rays
      const double* directions,   // 3 * n_rays
      const double* max_dists,    // n_rays (nullable -> INF)
      double* out_dists,          // n_rays
      int32_t* out_surfs,         // n_rays
      int32_t* out_next_vols,     // n_rays
      int32_t* out_tri_ids = nullptr) const;

  // Point-in-volume query (1 = inside, 0 = outside)
  int point_in_volume(
      int32_t vol_idx,
      const double xyz[3],
      const double* uvw = nullptr) const;

  // Global volume location query (O(1) CSDF + single Global BVH8 ray)
  int32_t find_volume(
      const double xyz[3],
      const double* uvw = nullptr) const;

  // OpenMP-parallel batch find_volume
  void find_volume_batch(
      int64_t n_pts,
      const double* points,       // 3 * n_pts
      const double* dirs,         // 3 * n_pts (nullable)
      int32_t* out_vols) const;

  // O(1) outward/surface unit normal lookup
  void get_normal(
      int32_t surf_idx,
      const double xyz[3],
      double normal_out[3],
      int32_t last_tri_id = -1) const;

  // Direct O(1) next-volume lookup (with optional non-conformal fallback via find_volume)
  inline int32_t next_volume(int32_t surf_idx, int32_t curr_vol_idx) const {
    const auto& s = surfaces_[surf_idx];
    if (s.fwd_vol_idx == curr_vol_idx) return s.bwd_vol_idx;
    if (s.bwd_vol_idx == curr_vol_idx) return s.fwd_vol_idx;
    return -1;
  }

  int32_t resolve_next_volume(
      int32_t surf_idx,
      int32_t curr_vol_idx,
      const double hit_pt[3],
      const double dir[3]) const;

  // Exact analytical volume & surface area measurement from triangle mesh
  double measure_volume(int32_t vol_idx) const;
  double measure_area(int32_t surf_idx) const;

  // Ultra-fast zero-sqrt collision short-circuit (isotropic API helper)
  inline bool can_short_circuit(
      int32_t vol_idx, const double xyz[3], double max_dist) const {
    const VolumeData& vd = volumes_[vol_idx];

    if (vd.has_inscribed_sphere && max_dist < vd.ins_radius) {
      double dx = xyz[0] - vd.ins_center[0];
      double dy = xyz[1] - vd.ins_center[1];
      double dz = xyz[2] - vd.ins_center[2];
      double rem = vd.ins_radius - max_dist;
      if ((dx * dx + dy * dy + dz * dz) < (rem * rem)) return true;
    }

    if (vd.has_inscribed_cyl && max_dist < vd.cyl_r_in) {
      if (xyz[2] - vd.cyl_zmin > max_dist && vd.cyl_zmax - xyz[2] > max_dist) {
        double dx = xyz[0] - vd.cyl_cx;
        double dy = xyz[1] - vd.cyl_cy;
        double rem = vd.cyl_r_in - max_dist;
        if ((dx * dx + dy * dy) < (rem * rem)) return true;
      }
    }

    if (vd.use_csdf) {
      const int ix = static_cast<int>((xyz[0] - csdf_min_[0]) * csdf_inv_dx_[0]);
      const int iy = static_cast<int>((xyz[1] - csdf_min_[1]) * csdf_inv_dx_[1]);
      const int iz = static_cast<int>((xyz[2] - csdf_min_[2]) * csdf_inv_dx_[2]);
      if (static_cast<unsigned>(ix) < static_cast<unsigned>(csdf_nx_) &&
          static_cast<unsigned>(iy) < static_cast<unsigned>(csdf_ny_) &&
          static_cast<unsigned>(iz) < static_cast<unsigned>(csdf_nz_)) {
        const CSDFVoxel v = csdf_voxels_[(iz * csdf_ny_ + iy) * csdf_nx_ + ix];
        const int32_t v_id = (v.vol_idx >= 0) ? v.vol_idx : ((v.vol_idx <= -2) ? -(v.vol_idx + 2) : -1);
        if (v_id == vol_idx) {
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

  // Accessors
  int32_t num_volumes() const { return static_cast<int32_t>(volumes_.size()); }
  int32_t num_surfaces() const { return static_cast<int32_t>(surfaces_.size()); }
  int32_t implicit_complement_idx() const { return implicit_complement_idx_; }
  bool volume_is_watertight(int32_t vol_idx) const {
    return (vol_idx >= 0 && vol_idx < static_cast<int32_t>(volumes_.size()))
        ? volumes_[vol_idx].is_watertight
        : false;
  }
  bool is_watertight() const {
    return !volumes_.empty() && stats_.num_non_watertight_volumes == 0;
  }
  const VolumeData& volume(int32_t idx) const { return volumes_[idx]; }
  const SurfaceData& surface(int32_t idx) const { return surfaces_[idx]; }
  const BuildStats& stats() const { return stats_; }
  const Config& config() const { return cfg_; }

  // Convenience: load .amc or .h5m directly and build acceleration hierarchy
  bool load_and_build(const std::string& filename, double length_multiplier = 1.0);

private:
  struct RawTri {
    double v[3][3];
    int32_t v_idx[3];
    int32_t surf_idx;
    int32_t next_vol;
    int32_t bwd_vol;
    int32_t tri_id;
  };

  struct PerVolBuildResult {
    std::vector<BVH8Node> nodes;
    std::vector<QuadPack8> packs;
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
      double max_dist, int32_t exclude_tri_id, int ray_orientation,
      double t_min_safe = 0.0) const;

  Config cfg_;
  BuildStats stats_;

  std::vector<VolumeData> volumes_;
  std::vector<SurfaceData> surfaces_;
  int32_t implicit_complement_idx_ = -1;

  std::vector<BVH8Node> vol_nodes_;
  std::vector<QuadPack8> vol_packs_;
  std::vector<PlanePack8> plane_packs_;

  std::vector<BVH8Node> global_nodes_;
  std::vector<GlobalTriPack8> global_packs_;

  AnalyticScene asd_;

  std::vector<TriNormal> tri_normals_;

  bool csdf_enabled_ = false;
  double csdf_min_[3] = {0.0, 0.0, 0.0};
  double csdf_max_[3] = {0.0, 0.0, 0.0};
  double csdf_dx_[3] = {1.0, 1.0, 1.0};
  double csdf_inv_dx_[3] = {1.0, 1.0, 1.0};
  int32_t csdf_nx_ = 0, csdf_ny_ = 0, csdf_nz_ = 0;
  std::vector<CSDFVoxel> csdf_voxels_;
};

// Standalone file I/O (zero MOAB / zero DAGMC!)
bool save_amc(const std::string& filename, const MeshInput& input);
bool load_amc(const std::string& filename, MeshInput& out, double length_multiplier = 1.0);
bool load_h5m(const std::string& filename, MeshInput& out, double length_multiplier = 1.0);
bool load_file(const std::string& filename, MeshInput& out, double length_multiplier = 1.0);

} // namespace aethermc

#endif // AETHERMC_HPP
