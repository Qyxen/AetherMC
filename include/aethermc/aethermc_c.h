#ifndef AETHERMC_C_H
#define AETHERMC_C_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AetherMCEngine AetherMCEngine;

typedef struct AetherMCConfig {
  int32_t enable_csdf;
  int32_t enable_convex_fastpath;
  int32_t enable_bvh8;
  int32_t csdf_target_res;
  int32_t max_convex_planes;
  int32_t small_vol_tri_threshold;
  double neg_hit_tol;
  int32_t enable_analytic_surfaces;
} AetherMCConfig;

typedef struct AetherMCRayHit {
  double dist;
  int32_t surf_idx;
  int32_t next_vol_idx;
  int32_t tri_id;
  int32_t short_circuited;
} AetherMCRayHit;

typedef struct AetherMCStats {
  int32_t num_volumes;
  int32_t num_surfaces;
  int32_t num_unique_tris;
  int32_t num_volume_tri_refs;
  int32_t num_convex_volumes;
  int32_t num_small_volumes;
  int32_t num_bvh_volumes;
  int32_t num_inscribed_volumes;
  int32_t csdf_nx;
  int32_t csdf_ny;
  int32_t csdf_nz;
  int32_t csdf_interior_voxels;
  int32_t csdf_total_voxels;
  double build_time_bvh_ms;
  double build_time_csdf_ms;
  double build_time_total_ms;
  uint64_t memory_bytes;
  int32_t num_non_watertight_volumes;
} AetherMCStats;

AetherMCConfig aethermc_default_config(void);

AetherMCEngine* aethermc_create(const AetherMCConfig* cfg);
void aethermc_destroy(AetherMCEngine* eng);

typedef struct AetherMCAnalyticPatch {
  int32_t surf_idx;
  uint8_t kind;       // 1=SPHERE, 2=GCYL, 3=REVOLUTION_Z, 4=DISK
  uint8_t has_caps;
  uint8_t has_sector;
  uint8_t pad;
  double sign_fwd;
  double p0[3];
  double ax[3];
  double r;
  double r_in;
  double len;
  double sec_n0[3];
  double sec_n1[3];
} AetherMCAnalyticPatch;

// Build engine from flat geometry & topology arrays (returns 1 on success, 0 on failure)
int32_t aethermc_build(
    AetherMCEngine* eng,
    int32_t n_verts,
    const double* vertices,          // 3 * n_verts
    int32_t n_tris,
    const int32_t* triangles,        // 3 * n_tris
    const int32_t* tri_surf_idx,     // n_tris
    int32_t n_vols,
    const int32_t* vol_global_ids,   // n_vols (nullable)
    const int8_t* vol_is_ic,         // n_vols (nullable)
    const int8_t* vol_is_graveyard,  // n_vols (nullable)
    int32_t n_surfs,
    const int32_t* surf_global_ids,  // n_surfs (nullable)
    const int32_t* surf_fwd_vols,    // n_surfs
    const int32_t* surf_bwd_vols,    // n_surfs
    const uint8_t* surf_bcs);        // n_surfs (nullable: 0=trans, 1=vac, 2=refl)

// Build engine from flat geometry arrays plus explicit analytic patches (allows n_verts=0, n_tris=0)
int32_t aethermc_build_analytic(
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
    const uint8_t* surf_bcs,
    int32_t n_patches,
    const AetherMCAnalyticPatch* patches);

// Single-ray query
AetherMCRayHit aethermc_ray_fire(
    const AetherMCEngine* eng,
    int32_t vol_idx,
    const double org[3],
    const double dir[3],
    double max_dist,
    int32_t exclude_tri_id,
    int32_t ray_orientation);

// OpenMP-parallel batch ray-fire
void aethermc_ray_fire_batch(
    const AetherMCEngine* eng,
    int64_t n_rays,
    const int32_t* vol_indices,
    const double* origins,
    const double* directions,
    const double* max_dists,         // nullable
    double* out_dists,
    int32_t* out_surfs,
    int32_t* out_next_vols,
    int32_t* out_tri_ids);           // nullable

// Point containment & global volume location
int32_t aethermc_point_in_volume(
    const AetherMCEngine* eng,
    int32_t vol_idx,
    const double xyz[3],
    const double* uvw);              // nullable

int32_t aethermc_find_volume(
    const AetherMCEngine* eng,
    const double xyz[3],
    const double* uvw);              // nullable

void aethermc_find_volume_batch(
    const AetherMCEngine* eng,
    int64_t n_pts,
    const double* points,
    const double* dirs,              // nullable
    int32_t* out_vols);

// Surface normal, topology, volume & area measurement
void aethermc_get_normal(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    const double xyz[3],
    double normal_out[3],
    int32_t last_tri_id);

int32_t aethermc_next_volume(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    int32_t curr_vol_idx);

int32_t aethermc_resolve_next_volume(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    int32_t curr_vol_idx,
    const double hit_pt[3],
    const double dir[3]);

double aethermc_measure_volume(const AetherMCEngine* eng, int32_t vol_idx);
double aethermc_measure_area(const AetherMCEngine* eng, int32_t surf_idx);

void aethermc_volume_bbox(
    const AetherMCEngine* eng,
    int32_t vol_idx,
    double min_out[3],
    double max_out[3]);

// Load directly from .amc or .h5m file (returns 1 on success, 0 on failure)
int32_t aethermc_load_file(
    AetherMCEngine* eng,
    const char* filename,
    double length_multiplier);

// Geometry metadata accessors (zero MOAB/DAGMC!)
int32_t aethermc_num_volumes(const AetherMCEngine* eng);
int32_t aethermc_num_surfaces(const AetherMCEngine* eng);
int32_t aethermc_implicit_complement_idx(const AetherMCEngine* eng);

int32_t aethermc_volume_global_id(const AetherMCEngine* eng, int32_t vol_idx);
const char* aethermc_volume_material(const AetherMCEngine* eng, int32_t vol_idx);
int32_t aethermc_volume_is_implicit_complement(const AetherMCEngine* eng, int32_t vol_idx);
int32_t aethermc_volume_is_graveyard(const AetherMCEngine* eng, int32_t vol_idx);
int32_t aethermc_volume_is_watertight(const AetherMCEngine* eng, int32_t vol_idx);
int32_t aethermc_is_watertight(const AetherMCEngine* eng);

int32_t aethermc_surface_global_id(const AetherMCEngine* eng, int32_t surf_idx);
uint8_t aethermc_surface_bc(const AetherMCEngine* eng, int32_t surf_idx);
double aethermc_ray_fire_surface(
    const AetherMCEngine* eng,
    int32_t surf_idx,
    const double org[3],
    const double dir[3]);

AetherMCStats aethermc_stats(const AetherMCEngine* eng);

#ifdef __cplusplus
}
#endif

#endif // AETHERMC_C_H
