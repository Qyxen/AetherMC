#ifndef AETHERMC_TETMESH_C_H
#define AETHERMC_TETMESH_C_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AetherMCTetMesh AetherMCTetMesh;

typedef struct AetherMCTetMeshStats {
  int32_t num_vertices;
  int32_t num_tets;
  int32_t num_boundary_faces;
  double total_volume;
  double build_time_ms;
  uint64_t memory_bytes;
} AetherMCTetMeshStats;

AetherMCTetMesh* aethermc_tetmesh_create(void);
void aethermc_tetmesh_destroy(AetherMCTetMesh* mesh);

int32_t aethermc_tetmesh_build(
    AetherMCTetMesh* mesh,
    int32_t n_verts,
    const double* vertices,
    int32_t n_tets,
    const int32_t* tets,
    double length_multiplier);

int32_t aethermc_tetmesh_load_file(
    AetherMCTetMesh* mesh,
    const char* filename,
    double length_multiplier);

int32_t aethermc_tetmesh_save_amsh(
    const AetherMCTetMesh* mesh,
    const char* filename);

int32_t aethermc_tetmesh_write_vtk(
    const AetherMCTetMesh* mesh,
    const char* filename,
    int32_t n_fields,
    const char* const* field_names,
    const double* const* field_values);

int32_t aethermc_tetmesh_find_element(
    const AetherMCTetMesh* mesh,
    const double xyz[3],
    const double* dir); // nullable

void aethermc_tetmesh_find_element_batch(
    const AetherMCTetMesh* mesh,
    int64_t n_pts,
    const double* points,
    int32_t* out_tets);

// Writes up to max_out crossings into out_tets & out_lengths; returns total count
// (if return value > max_out, caller can reallocate and retry, or pass NULL/0 to query).
int32_t aethermc_tetmesh_track_segments(
    const AetherMCTetMesh* mesh,
    const double r0[3],
    const double r1[3],
    int32_t* out_tets,
    double* out_lengths,
    int32_t max_out);

// Zero-copy normalized track fractions (seg_len / |r1 - r0|) directly into caller buffers.
int32_t aethermc_tetmesh_track_segments_norm(
    const AetherMCTetMesh* mesh,
    const double r0[3],
    const double r1[3],
    int32_t* out_tets,
    double* out_fracs,
    int32_t max_out);

int32_t aethermc_tetmesh_num_vertices(const AetherMCTetMesh* mesh);
int32_t aethermc_tetmesh_num_tets(const AetherMCTetMesh* mesh);
int32_t aethermc_tetmesh_num_boundary_faces(const AetherMCTetMesh* mesh);
double aethermc_tetmesh_volume(const AetherMCTetMesh* mesh, int32_t tet_idx);
void aethermc_tetmesh_centroid(const AetherMCTetMesh* mesh, int32_t tet_idx, double out[3]);
void aethermc_tetmesh_vertex(const AetherMCTetMesh* mesh, int32_t vert_idx, double out[3]);
void aethermc_tetmesh_connectivity(const AetherMCTetMesh* mesh, int32_t tet_idx, int32_t out[4]);
void aethermc_tetmesh_bbox(const AetherMCTetMesh* mesh, double min_out[3], double max_out[3]);
AetherMCTetMeshStats aethermc_tetmesh_stats(const AetherMCTetMesh* mesh);

#ifdef __cplusplus
}
#endif

#endif // AETHERMC_TETMESH_C_H
