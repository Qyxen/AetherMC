#include "aethermc/tetmesh_c.h"
#include "aethermc/tetmesh.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

struct AetherMCTetMesh {
  aethermc::TetMesh impl;
};

extern "C" {

AetherMCTetMesh* aethermc_tetmesh_create(void) {
  return new AetherMCTetMesh();
}

void aethermc_tetmesh_destroy(AetherMCTetMesh* mesh) {
  delete mesh;
}

int32_t aethermc_tetmesh_build(
    AetherMCTetMesh* mesh,
    int32_t n_verts,
    const double* vertices,
    int32_t n_tets,
    const int32_t* tets,
    double length_multiplier) {
  if (!mesh) return 0;
  return mesh->impl.build(n_verts, vertices, n_tets, tets, length_multiplier) ? 1 : 0;
}

int32_t aethermc_tetmesh_load_file(
    AetherMCTetMesh* mesh,
    const char* filename,
    double length_multiplier) {
  if (!mesh || !filename) return 0;
  return mesh->impl.load_file(filename, length_multiplier) ? 1 : 0;
}

int32_t aethermc_tetmesh_save_amsh(
    const AetherMCTetMesh* mesh,
    const char* filename) {
  if (!mesh || !filename) return 0;
  return mesh->impl.save_amsh(filename) ? 1 : 0;
}

int32_t aethermc_tetmesh_write_vtk(
    const AetherMCTetMesh* mesh,
    const char* filename,
    int32_t n_fields,
    const char* const* field_names,
    const double* const* field_values) {
  if (!mesh || !filename) return 0;
  std::vector<std::pair<std::string, std::vector<double>>> data;
  const int32_t nt = mesh->impl.num_tets();
  if (n_fields > 0 && field_names && field_values) {
    data.reserve(static_cast<size_t>(n_fields));
    for (int32_t i = 0; i < n_fields; ++i) {
      if (!field_names[i] || !field_values[i]) continue;
      data.emplace_back(field_names[i], std::vector<double>(field_values[i], field_values[i] + nt));
    }
  }
  return mesh->impl.write_vtk(filename, data) ? 1 : 0;
}

int32_t aethermc_tetmesh_find_element(
    const AetherMCTetMesh* mesh,
    const double xyz[3],
    const double* dir) {
  if (!mesh || !xyz) return -1;
  return mesh->impl.find_element(xyz, dir);
}

void aethermc_tetmesh_find_element_batch(
    const AetherMCTetMesh* mesh,
    int64_t n_pts,
    const double* points,
    int32_t* out_tets) {
  if (!mesh || !points || !out_tets || n_pts <= 0) return;
  mesh->impl.find_element_batch(n_pts, points, out_tets);
}

int32_t aethermc_tetmesh_track_segments(
    const AetherMCTetMesh* mesh,
    const double r0[3],
    const double r1[3],
    int32_t* out_tets,
    double* out_lengths,
    int32_t max_out) {
  if (!mesh || !r0 || !r1) return 0;
  thread_local std::vector<int32_t> tl_tets;
  thread_local std::vector<double> tl_lens;
  mesh->impl.track_segments(r0, r1, tl_tets, tl_lens);
  int32_t n = static_cast<int32_t>(tl_tets.size());
  if (out_tets && out_lengths && max_out > 0) {
    int32_t copy_n = std::min(n, max_out);
    for (int32_t i = 0; i < copy_n; ++i) {
      out_tets[i] = tl_tets[i];
      out_lengths[i] = tl_lens[i];
    }
  }
  return n;
}

int32_t aethermc_tetmesh_num_vertices(const AetherMCTetMesh* mesh) {
  return mesh ? mesh->impl.num_vertices() : 0;
}

int32_t aethermc_tetmesh_num_tets(const AetherMCTetMesh* mesh) {
  return mesh ? mesh->impl.num_tets() : 0;
}

int32_t aethermc_tetmesh_num_boundary_faces(const AetherMCTetMesh* mesh) {
  return mesh ? mesh->impl.num_boundary_faces() : 0;
}

double aethermc_tetmesh_volume(const AetherMCTetMesh* mesh, int32_t tet_idx) {
  return mesh ? mesh->impl.volume(tet_idx) : 0.0;
}

void aethermc_tetmesh_centroid(const AetherMCTetMesh* mesh, int32_t tet_idx, double out[3]) {
  if (mesh && out) mesh->impl.centroid(tet_idx, out);
}

void aethermc_tetmesh_vertex(const AetherMCTetMesh* mesh, int32_t vert_idx, double out[3]) {
  if (mesh && out) mesh->impl.vertex(vert_idx, out);
}

void aethermc_tetmesh_connectivity(const AetherMCTetMesh* mesh, int32_t tet_idx, int32_t out[4]) {
  if (mesh && out) mesh->impl.connectivity(tet_idx, out);
}

void aethermc_tetmesh_bbox(const AetherMCTetMesh* mesh, double min_out[3], double max_out[3]) {
  if (mesh && min_out && max_out) mesh->impl.bbox(min_out, max_out);
}

AetherMCTetMeshStats aethermc_tetmesh_stats(const AetherMCTetMesh* mesh) {
  AetherMCTetMeshStats out{};
  if (!mesh) return out;
  const auto& s = mesh->impl.stats();
  out.num_vertices = s.num_vertices;
  out.num_tets = s.num_tets;
  out.num_boundary_faces = s.num_boundary_faces;
  out.total_volume = s.total_volume;
  out.build_time_ms = s.build_time_ms;
  out.memory_bytes = s.memory_bytes;
  return out;
}

} // extern "C"
