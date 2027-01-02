#include "aethermc/aethermc_c.h"
#include "aethermc/aethermc.hpp"

#include <cstring>

struct AetherMCEngine {
  aethermc::Engine impl;
  explicit AetherMCEngine(const aethermc::Config& cfg) : impl(cfg) {}
};

extern "C" {

AetherMCConfig aethermc_default_config(void) {
  aethermc::Config d;
  AetherMCConfig c{};
  c.enable_csdf = d.enable_csdf ? 1 : 0;
  c.enable_convex_fastpath = d.enable_convex_fastpath ? 1 : 0;
  c.enable_bvh8 = d.enable_bvh8 ? 1 : 0;
  c.csdf_target_res = d.csdf_target_res;
  c.max_convex_planes = d.max_convex_planes;
  c.small_vol_tri_threshold = d.small_vol_tri_threshold;
  c.neg_hit_tol = d.neg_hit_tol;
  c.enable_analytic_surfaces = d.enable_analytic_surfaces ? 1 : 0;
  return c;
}

AetherMCEngine* aethermc_create(const AetherMCConfig* cfg) {
  aethermc::Config c;
  if (cfg) {
    c.enable_csdf = cfg->enable_csdf != 0;
    c.enable_convex_fastpath = cfg->enable_convex_fastpath != 0;
    c.enable_bvh8 = cfg->enable_bvh8 != 0;
    c.csdf_target_res = cfg->csdf_target_res;
    c.max_convex_planes = cfg->max_convex_planes;
    c.small_vol_tri_threshold = cfg->small_vol_tri_threshold;
    c.neg_hit_tol = cfg->neg_hit_tol;
    c.enable_analytic_surfaces = cfg->enable_analytic_surfaces != 0;
  }
  return new AetherMCEngine(c);
}

void aethermc_destroy(AetherMCEngine* eng) {
  delete eng;
}

int32_t aethermc_build(
    AetherMCEngine* eng,
    int32_t n_verts,
    const double* vertices,
    int32_t n_tris,
    const int32_t* triangles,
    const int32_t* tri_surf_idx,
    int32_t n_vols,
    const int32_t* vol_global_ids,
    const int8_t* vol_is_ic,
    const int8_t* vol_is_graveyard,
    int32_t n_surfs,
    const int32_t* surf_global_ids,
    const int32_t* surf_fwd_vols,
    const int32_t* surf_bwd_vols,
    const uint8_t* surf_bcs) {
  if (!eng || !vertices || !triangles || !tri_surf_idx || !surf_fwd_vols || !surf_bwd_vols) {
    return 0;
  }
  aethermc::MeshInput in;
  in.vertices.assign(vertices, vertices + static_cast<size_t>(n_verts) * 3);
  in.triangles.assign(triangles, triangles + static_cast<size_t>(n_tris) * 3);
  in.tri_surf_idx.assign(tri_surf_idx, tri_surf_idx + static_cast<size_t>(n_tris));

  in.volumes.resize(n_vols);
  for (int32_t i = 0; i < n_vols; ++i) {
    in.volumes[i].global_id = vol_global_ids ? vol_global_ids[i] : (i + 1);
    in.volumes[i].is_implicit_complement = vol_is_ic ? (vol_is_ic[i] != 0) : false;
    in.volumes[i].is_graveyard = vol_is_graveyard ? (vol_is_graveyard[i] != 0) : false;
  }

  in.surfaces.resize(n_surfs);
  for (int32_t i = 0; i < n_surfs; ++i) {
    in.surfaces[i].global_id = surf_global_ids ? surf_global_ids[i] : (i + 1);
    in.surfaces[i].fwd_vol_idx = surf_fwd_vols[i];
    in.surfaces[i].bwd_vol_idx = surf_bwd_vols[i];
    in.surfaces[i].bc = surf_bcs
        ? static_cast<aethermc::BoundaryCondition>(surf_bcs[i])
        : aethermc::BoundaryCondition::TRANSMISSION;
  }
  return eng->impl.build(in) ? 1 : 0;
}

AetherMCRayHit aethermc_ray_fire(
    const AetherMCEngine* eng,
    int32_t vol_idx,
    const double org[3],
    const double dir[3],
    double max_dist,
    int32_t exclude_tri_id,
    int32_t ray_orientation) {
  auto h = eng->impl.ray_fire(vol_idx, org, dir, max_dist, exclude_tri_id, ray_orientation);
  AetherMCRayHit out{};
  out.dist = h.dist;
  out.surf_idx = h.surf_idx;
  out.next_vol_idx = h.next_vol_idx;
  out.tri_id = h.tri_id;
  out.short_circuited = h.short_circuited ? 1 : 0;
  return out;
}

void aethermc_ray_fire_batch(
    const AetherMCEngine* eng,
    int64_t n_rays,
    const int32_t* vol_indices,
    const double* origins,
    const double* directions,
    const double* max_dists,
    double* out_dists,
    int32_t* out_surfs,
    int32_t* out_next_vols,
    int32_t* out_tri_ids) {
  eng->impl.ray_fire_batch(
      n_rays, vol_indices, origins, directions, max_dists,
      out_dists, out_surfs, out_next_vols, out_tri_ids);
}

int32_t aethermc_point_in_volume(
    const AetherMCEngine* eng,
    int32_t vol_idx,
    const double xyz[3],
    const double* uvw) {
  return eng->impl.point_in_volume(vol_idx, xyz, uvw);
}

int32_t aethermc_find_volume(
    const AetherMCEngine* eng,
    const double xyz[3],
    const double* uvw) {
  return eng->impl.find_volume(xyz, uvw);
}

void aethermc_find_volume_batch(
    const AetherMCEngine* eng,
    int64_t n_pts,
    const double* points,
    const double* dirs,
    int32_t* out_vols) {
  eng->impl.find_volume_batch(n_pts, points, dirs, out_vols);
}

void aethermc_get_normal(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    const double xyz[3],
    double normal_out[3],
    int32_t last_tri_id) {
  eng->impl.get_normal(surf_idx, xyz, normal_out, last_tri_id);
}

int32_t aethermc_next_volume(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    int32_t curr_vol_idx) {
  return eng->impl.next_volume(surf_idx, curr_vol_idx);
}

int32_t aethermc_resolve_next_volume(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    int32_t curr_vol_idx,
    const double hit_pt[3],
    const double dir[3]) {
  return eng->impl.resolve_next_volume(surf_idx, curr_vol_idx, hit_pt, dir);
}

double aethermc_measure_volume(const AetherMCEngine* eng, int32_t vol_idx) {
  return eng->impl.measure_volume(vol_idx);
}

double aethermc_measure_area(const AetherMCEngine* eng, int32_t surf_idx) {
  return eng->impl.measure_area(surf_idx);
}

void aethermc_volume_bbox(
    const AetherMCEngine* eng,
    int32_t vol_idx,
    double min_out[3],
    double max_out[3]) {
  const auto& vd = eng->impl.volume(vol_idx);
  for (int i = 0; i < 3; ++i) {
    min_out[i] = vd.bbox_min[i];
    max_out[i] = vd.bbox_max[i];
  }
}

int32_t aethermc_load_file(
    AetherMCEngine* eng,
    const char* filename,
    double length_multiplier) {
  if (!eng || !filename) return 0;
  return eng->impl.load_and_build(filename, length_multiplier) ? 1 : 0;
}

int32_t aethermc_num_volumes(const AetherMCEngine* eng) {
  return eng ? eng->impl.num_volumes() : 0;
}

int32_t aethermc_num_surfaces(const AetherMCEngine* eng) {
  return eng ? eng->impl.num_surfaces() : 0;
}

int32_t aethermc_implicit_complement_idx(const AetherMCEngine* eng) {
  return eng ? eng->impl.implicit_complement_idx() : -1;
}

int32_t aethermc_volume_global_id(const AetherMCEngine* eng, int32_t vol_idx) {
  return eng->impl.volume(vol_idx).global_id;
}

const char* aethermc_volume_material(const AetherMCEngine* eng, int32_t vol_idx) {
  return eng->impl.volume(vol_idx).material.c_str();
}

int32_t aethermc_volume_is_implicit_complement(const AetherMCEngine* eng, int32_t vol_idx) {
  return eng->impl.volume(vol_idx).is_implicit_complement ? 1 : 0;
}

int32_t aethermc_volume_is_graveyard(const AetherMCEngine* eng, int32_t vol_idx) {
  return eng->impl.volume(vol_idx).is_graveyard ? 1 : 0;
}

int32_t aethermc_volume_is_watertight(const AetherMCEngine* eng, int32_t vol_idx) {
  return (eng && eng->impl.volume_is_watertight(vol_idx)) ? 1 : 0;
}

int32_t aethermc_is_watertight(const AetherMCEngine* eng) {
  return (eng && eng->impl.is_watertight()) ? 1 : 0;
}

int32_t aethermc_surface_global_id(const AetherMCEngine* eng, int32_t surf_idx) {
  return eng->impl.surface(surf_idx).global_id;
}

uint8_t aethermc_surface_bc(const AetherMCEngine* eng, int32_t surf_idx) {
  return static_cast<uint8_t>(eng->impl.surface(surf_idx).bc);
}

double aethermc_ray_fire_surface(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    const double org[3],
    const double dir[3]) {
  return eng->impl.ray_fire_surface(surf_idx, org, dir);
}

AetherMCStats aethermc_stats(const AetherMCEngine* eng) {
  const auto& s = eng->impl.stats();
  AetherMCStats out{};
  out.num_volumes = s.num_volumes;
  out.num_surfaces = s.num_surfaces;
  out.num_unique_tris = s.num_unique_tris;
  out.num_volume_tri_refs = s.num_volume_tri_refs;
  out.num_convex_volumes = s.num_convex_volumes;
  out.num_small_volumes = s.num_small_volumes;
  out.num_bvh_volumes = s.num_bvh_volumes;
  out.num_inscribed_volumes = s.num_inscribed_volumes;
  out.csdf_nx = s.csdf_nx;
  out.csdf_ny = s.csdf_ny;
  out.csdf_nz = s.csdf_nz;
  out.csdf_interior_voxels = s.csdf_interior_voxels;
  out.csdf_total_voxels = s.csdf_total_voxels;
  out.build_time_bvh_ms = s.build_time_bvh_ms;
  out.build_time_csdf_ms = s.build_time_csdf_ms;
  out.build_time_total_ms = s.build_time_total_ms;
  out.memory_bytes = static_cast<uint64_t>(s.memory_bytes);
  out.num_non_watertight_volumes = s.num_non_watertight_volumes;
  return out;
}

} // extern "C"
