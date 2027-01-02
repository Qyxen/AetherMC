#include "aethermc/tetmesh_c.h"
#include "aethermc/tetmesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

struct AetherMCTetMesh {
  aethermc::TetMesh impl;
};

namespace {

inline bool valid_tet(const AetherMCTetMesh* mesh, int32_t tet_idx) {
  return mesh != nullptr && tet_idx >= 0 && tet_idx < mesh->impl.num_tets();
}

inline bool valid_vert(const AetherMCTetMesh* mesh, int32_t vert_idx) {
  return mesh != nullptr && vert_idx >= 0 && vert_idx < mesh->impl.num_vertices();
}

} // namespace

extern "C" {

AetherMCTetMesh* aethermc_tetmesh_create(void) {
  try {
    return new AetherMCTetMesh();
  } catch (...) {
    return nullptr;
  }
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
  constexpr int32_t MAX_VERTS = (std::numeric_limits<int32_t>::max)() / 3;
  constexpr int32_t MAX_TETS = (std::numeric_limits<int32_t>::max)() / 4;
  if (!mesh || !vertices || !tets || n_verts < 4 || n_tets < 1 ||
      n_verts > MAX_VERTS || n_tets > MAX_TETS ||
      !std::isfinite(length_multiplier) || length_multiplier <= 0.0) {
    return 0;
  }
  try {
    return mesh->impl.build(n_verts, vertices, n_tets, tets, length_multiplier) ? 1 : 0;
  } catch (...) {
    return 0;
  }
}

int32_t aethermc_tetmesh_load_file(
    AetherMCTetMesh* mesh,
    const char* filename,
    double length_multiplier) {
  if (!mesh || !filename || !std::isfinite(length_multiplier) || length_multiplier <= 0.0) {
    return 0;
  }
  try {
    return mesh->impl.load_file(filename, length_multiplier) ? 1 : 0;
  } catch (...) {
    return 0;
  }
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
  return mesh->impl.track_segments_direct(r0, r1, false, out_tets, out_lengths, max_out);
}

int32_t aethermc_tetmesh_track_segments_norm(
    const AetherMCTetMesh* mesh,
    const double r0[3],
    const double r1[3],
    int32_t* out_tets,
    double* out_fracs,
    int32_t max_out) {
  if (!mesh || !r0 || !r1) return 0;
  return mesh->impl.track_segments_direct(r0, r1, true, out_tets, out_fracs, max_out);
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
  return valid_tet(mesh, tet_idx) ? mesh->impl.volume(tet_idx) : 0.0;
}

void aethermc_tetmesh_centroid(const AetherMCTetMesh* mesh, int32_t tet_idx, double out[3]) {
  if (!out) return;
  if (!valid_tet(mesh, tet_idx)) {
    out[0] = out[1] = out[2] = 0.0;
    return;
  }
  mesh->impl.centroid(tet_idx, out);
}

void aethermc_tetmesh_vertex(const AetherMCTetMesh* mesh, int32_t vert_idx, double out[3]) {
  if (!out) return;
  if (!valid_vert(mesh, vert_idx)) {
    out[0] = out[1] = out[2] = 0.0;
    return;
  }
  mesh->impl.vertex(vert_idx, out);
}

void aethermc_tetmesh_connectivity(const AetherMCTetMesh* mesh, int32_t tet_idx, int32_t out[4]) {
  if (!out) return;
  if (!valid_tet(mesh, tet_idx)) {
    out[0] = out[1] = out[2] = out[3] = -1;
    return;
  }
  mesh->impl.connectivity(tet_idx, out);
}

void aethermc_tetmesh_bbox(const AetherMCTetMesh* mesh, double min_out[3], double max_out[3]) {
  if (!min_out || !max_out) return;
  if (!mesh) {
    for (int i = 0; i < 3; ++i) { min_out[i] = 0.0; max_out[i] = 0.0; }
    return;
  }
  mesh->impl.bbox(min_out, max_out);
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
