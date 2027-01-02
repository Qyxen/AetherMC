#ifndef AETHERMC_ASD_HPP
#define AETHERMC_ASD_HPP

#include <cstdint>
#include <vector>

namespace aethermc {

struct MeshInput;
struct RayHit;

enum class AnalyticKind : uint8_t {
  FREEFORM = 0,
  SPHERE = 1,
  GCYL = 2,
  REVOLUTION_Z = 3,
  DISK = 4
};

struct FrustumSeg {
  double r0, z0, r1, z1;
  double nr, nz; // outward unit 2D normal in (R, Z) for fwd_vol
  double zmin, zmax, rmin, rmax;
  double slope;
  bool is_disk;
};

struct AnalyticSurf {
  AnalyticKind kind = AnalyticKind::FREEFORM;
  int32_t surf_idx = -1;
  int32_t fwd_vol = -1;
  int32_t bwd_vol = -1;
  double sign_fwd = 1.0;

  double cx = 0.0, cy = 0.0, cz = 0.0, r = 0.0, r2 = 0.0;
  double zmin = 0.0, zmax = 0.0;
  double p0[3] = {0.0, 0.0, 0.0};
  double ax[3] = {0.0, 0.0, 1.0};
  double len = 0.0;
  double r_in = 0.0, r_in2 = 0.0;
  double sec_n0[3] = {0.0, 0.0, 0.0};
  double sec_n1[3] = {0.0, 0.0, 0.0};
  bool has_caps = true;
  bool has_sector = false;
  double area = 0.0;
  double signed_vol = 0.0;

  std::vector<FrustumSeg> segs;
  double rev_rmin = 0.0, rev_rmax = 0.0, rev_zmin = 0.0, rev_zmax = 0.0;

  double bmin[3] = {0.0, 0.0, 0.0};
  double bmax[3] = {0.0, 0.0, 0.0};
};

// Compact 8-wide BVH node for L1-resident analytic primitive hierarchies
struct alignas(64) ASDBVH8Node {
  float min_x[8], max_x[8];
  float min_y[8], max_y[8];
  float min_z[8], max_z[8];
  int32_t child[8]; // >=0 internal, <0 leaf -(pack_idx+1), INT32_MIN empty
};

struct alignas(64) SpherePack8 {
  double cx[8], cy[8], cz[8], r2[8];
  double sign[8];       // +1 exiting (ray inside), -1 entering (ray outside)
  int32_t surf_idx[8];
  int32_t next_vol[8];
  int32_t bwd_vol[8];   // used for global find_volume_ray
  int32_t count;
};

struct alignas(64) CylPack8 {
  double px[8], py[8], pz[8];
  double ux[8], uy[8], uz[8];
  double r2[8], len[8];
  double sn0x[8], sn0y[8], sn0z[8];
  double sn1x[8], sn1y[8], sn1z[8];
  double sign[8];
  int32_t surf_idx[8];
  int32_t next_vol[8];
  int32_t bwd_vol[8];
  uint8_t has_caps[8];
  uint8_t has_sector[8];
  int32_t count;
};

struct alignas(64) DiskPack8 {
  double px[8], py[8], pz[8];
  double nx[8], ny[8], nz[8];
  double r_in2[8], r_out2[8];
  int32_t surf_idx[8];
  int32_t next_vol[8];
  int32_t bwd_vol[8];
  int32_t count;
};

struct alignas(64) FrustumPack8 {
  double r0[8], z0[8], slope[8], zmin[8], zmax[8], rmin2[8], rmax2[8], nr[8], nz[8];
  int32_t surf_idx[8];
  int32_t next_vol[8];
  int32_t bwd_vol[8];
  int32_t seg_uid[8];
  uint8_t is_disk[8];
  int32_t count;
};

// Per-Surface Watertight Analytic Surface Distillation Engine (Aether-ASD)
class AnalyticScene {
public:
  AnalyticScene() = default;

  void clear();
  bool distill(const MeshInput& input, double rel_tol = 1e-4);
  bool build_direct(const MeshInput& input);

  const AnalyticSurf& surface(int32_t surf_idx) const { return surfs_[surf_idx]; }
  bool empty() const { return num_distilled_surfs_ == 0; }
  bool is_distilled(int32_t surf_idx) const {
    return surf_idx >= 0 && surf_idx < static_cast<int32_t>(surfs_.size()) &&
           surfs_[surf_idx].kind != AnalyticKind::FREEFORM;
  }
  int32_t num_distilled_surfaces() const { return num_distilled_surfs_; }
  int64_t num_distilled_tris() const { return num_distilled_tris_; }
  bool volume_has_analytic(int32_t vol_idx) const {
    return vol_idx >= 0 && vol_idx < static_cast<int32_t>(vols_.size()) && vols_[vol_idx].has_any;
  }
  bool volume_is_simple_analytic(int32_t vol_idx) const {
    if (vol_idx < 0 || vol_idx >= static_cast<int32_t>(vols_.size())) return false;
    const auto& va = vols_[vol_idx];
    return va.has_any && (va.sph_pack_cnt + va.cyl_pack_cnt + va.fr_pack_cnt + va.disk_pack_cnt <= 2);
  }

  // Intersect ray against all distilled analytic surfaces of `vol_idx`.
  // Updates `best` (and `hit_det_out` if non-null) whenever a closer hit < best.dist is found.
  void ray_fire_volume(
      int32_t vol_idx,
      const double org[3],
      const double dir[3],
      int32_t exclude_tri_id,
      int ray_orientation,
      RayHit& best,
      double* hit_det_out = nullptr) const;

  // Global closest hit across all distilled surfaces (for exact find_volume_ray!)
  void ray_fire_global(
      const double org[3],
      const double dir[3],
      double& best_dist,
      int32_t& best_vol) const;

  // Distance to a specific distilled surface (returns INF if miss or not distilled)
  double ray_fire_surface(
      int32_t surf_idx, const double org[3], const double dir[3]) const;

  // Exact squared distance from `pt` to nearest distilled surface (for exact CSDF build!)
  double closest_dist2_global(const double pt[3]) const;

  // Exact smooth outward unit normal at `xyz` for surface `surf_idx`
  bool get_normal(
      int32_t surf_idx, const double xyz[3], double normal_out[3], int32_t last_tri_id) const;

  // Exact analytic surface area (< 0 if not distilled)
  double analytic_area(int32_t surf_idx) const;

  // Exact analytic signed volume enclosed by distilled surface (with fwd_vol orientation)
  double analytic_signed_volume(int32_t surf_idx) const;

  size_t memory_bytes() const;

private:
  struct VolAnalytic {
    bool has_any = false;
    int32_t sph_node_off = 0, sph_node_cnt = 0, sph_pack_off = 0, sph_pack_cnt = 0;
    int32_t cyl_node_off = 0, cyl_node_cnt = 0, cyl_pack_off = 0, cyl_pack_cnt = 0;
    int32_t fr_node_off = 0, fr_node_cnt = 0, fr_pack_off = 0, fr_pack_cnt = 0;
    int32_t disk_node_off = 0, disk_node_cnt = 0, disk_pack_off = 0, disk_pack_cnt = 0;
  };

  std::vector<AnalyticSurf> surfs_;
  std::vector<VolAnalytic> vols_;

  std::vector<ASDBVH8Node> sph_nodes_;
  std::vector<SpherePack8> sph_packs_;

  std::vector<ASDBVH8Node> cyl_nodes_;
  std::vector<CylPack8> cyl_packs_;

  std::vector<ASDBVH8Node> fr_nodes_;
  std::vector<FrustumPack8> fr_packs_;

  std::vector<ASDBVH8Node> disk_nodes_;
  std::vector<DiskPack8> disk_packs_;

  // Global hierarchies (all distilled surfaces once, for find_volume_ray & CSDF)
  std::vector<ASDBVH8Node> g_sph_nodes_;
  std::vector<SpherePack8> g_sph_packs_;
  std::vector<ASDBVH8Node> g_cyl_nodes_;
  std::vector<CylPack8> g_cyl_packs_;
  std::vector<ASDBVH8Node> g_fr_nodes_;
  std::vector<FrustumPack8> g_fr_packs_;
  std::vector<ASDBVH8Node> g_disk_nodes_;
  std::vector<DiskPack8> g_disk_packs_;

  bool build_hierarchies(int32_t nv, int32_t ns);

  int32_t num_distilled_surfs_ = 0;
  int64_t num_distilled_tris_ = 0;
};

} // namespace aethermc

#endif // AETHERMC_ASD_HPP
