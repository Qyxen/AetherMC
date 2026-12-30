#ifdef OPENMC_AETHERMC_ENABLED

#include "openmc/aether_mesh.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "openmc/error.h"
#include "openmc/message_passing.h"
#include "openmc/output.h"

namespace openmc {

const std::string AetherMesh::mesh_lib_type = "aethermc";

AetherMesh::AetherMesh(pugi::xml_node node) : UnstructuredMesh(node)
{
  initialize();
}

AetherMesh::AetherMesh(hid_t group) : UnstructuredMesh(group)
{
  initialize();
}

AetherMesh::AetherMesh(const std::string& filename, double length_multiplier,
  const std::string& options)
  : UnstructuredMesh()
{
  n_dimension_ = 3;
  filename_ = filename;
  options_ = options;
  set_length_multiplier(length_multiplier);
  initialize();
}

AetherMesh::~AetherMesh()
{
  if (mesh_) {
    aethermc_tetmesh_destroy(mesh_);
    mesh_ = nullptr;
  }
}

void AetherMesh::initialize()
{
  n_dimension_ = 3;
  if (mesh_) {
    aethermc_tetmesh_destroy(mesh_);
    mesh_ = nullptr;
  }

  mesh_ = aethermc_tetmesh_create();
  if (!mesh_) {
    fatal_error("Failed to allocate AetherMC TetMesh instance.");
  }

  double lm = (length_multiplier_ > 0.0) ? length_multiplier_ : 1.0;
  if (!aethermc_tetmesh_load_file(mesh_, filename_.c_str(), lm)) {
    fatal_error(fmt::format(
      "AetherMC failed to load unstructured tetrahedral mesh '{}'. "
      "Supported formats: .amsh, .vtk, .h5m (Tet4).",
      filename_));
  }

  auto st = aethermc_tetmesh_stats(mesh_);
  write_message(6,
    "Loaded AetherMC TetMesh '{}' ({} tets, {} vertices, {} boundary faces, "
    "build={:.1f} ms, {:.2f} MB)",
    filename_, st.num_tets, st.num_vertices, st.num_boundary_faces,
    st.build_time_ms, static_cast<double>(st.memory_bytes) / (1024.0 * 1024.0));

  double lo[3], hi[3];
  aethermc_tetmesh_bbox(mesh_, lo, hi);
  lower_left_ = {lo[0], lo[1], lo[2]};
  upper_right_ = {hi[0], hi[1], hi[2]};
}

void AetherMesh::prepare_for_point_location()
{
  // BVH8, adjacency table, and 4-plane descriptors are already built in initialize()
}

Position AetherMesh::sample_element(int32_t bin, uint64_t* seed) const
{
  int32_t conn[4];
  aethermc_tetmesh_connectivity(mesh_, bin, conn);
  std::array<Position, 4> coords;
  for (int i = 0; i < 4; ++i) {
    double p[3];
    aethermc_tetmesh_vertex(mesh_, conn[i], p);
    coords[i] = {p[0], p[1], p[2]};
  }
  return sample_tet<Position>({coords.data(), coords.size()}, seed);
}

void AetherMesh::bins_crossed(Position r0, Position r1, const Direction& /*u*/,
  vector<int>& bins, vector<double>& lengths) const
{
  bins.clear();
  lengths.clear();

  double track_len = (r1 - r0).norm();
  if (track_len <= 0.0)
    return;

  const double p0[3] = {r0.x, r0.y, r0.z};
  const double p1[3] = {r1.x, r1.y, r1.z};

  constexpr int32_t STACK_CAP = 256;
  int32_t stack_tids[STACK_CAP];
  double stack_lens[STACK_CAP];

  int32_t n = aethermc_tetmesh_track_segments(
    mesh_, p0, p1, stack_tids, stack_lens, STACK_CAP);
  if (n <= 0)
    return;

  const double inv_len = 1.0 / track_len;
  bins.resize(static_cast<size_t>(n));
  lengths.resize(static_cast<size_t>(n));

  if (n <= STACK_CAP) {
    for (int32_t i = 0; i < n; ++i) {
      bins[i] = stack_tids[i];
      lengths[i] = stack_lens[i] * inv_len;
    }
  } else {
    std::vector<int32_t> heap_tids(static_cast<size_t>(n));
    std::vector<double> heap_lens(static_cast<size_t>(n));
    aethermc_tetmesh_track_segments(
      mesh_, p0, p1, heap_tids.data(), heap_lens.data(), n);
    for (int32_t i = 0; i < n; ++i) {
      bins[i] = heap_tids[i];
      lengths[i] = heap_lens[i] * inv_len;
    }
  }
}

int AetherMesh::get_bin(Position r) const
{
  const double p[3] = {r.x, r.y, r.z};
  return aethermc_tetmesh_find_element(mesh_, p, nullptr);
}

int AetherMesh::n_bins() const
{
  return aethermc_tetmesh_num_tets(mesh_);
}

int AetherMesh::n_surface_bins() const
{
  return 4 * aethermc_tetmesh_num_tets(mesh_);
}

std::pair<vector<double>, vector<double>> AetherMesh::plot(
  Position /*plot_ll*/, Position /*plot_ur*/) const
{
  return {};
}

std::string AetherMesh::library() const
{
  return mesh_lib_type;
}

void AetherMesh::add_score(const std::string& /*score*/)
{
  // Score vectors are stored dynamically in set_score_data()
}

void AetherMesh::remove_scores()
{
  score_fields_.clear();
}

void AetherMesh::set_score_data(const std::string& score,
  const vector<double>& values, const vector<double>& std_dev)
{
  score_fields_.emplace_back(
    score, std::vector<double>(values.begin(), values.end()));
  score_fields_.emplace_back(
    score + "_error", std::vector<double>(std_dev.begin(), std_dev.end()));
}

void AetherMesh::write(const std::string& base_filename) const
{
  if (!mpi::master)
    return;

  std::string out_file = base_filename + ".vtk";
  std::vector<const char*> names;
  std::vector<const double*> ptrs;
  names.reserve(score_fields_.size());
  ptrs.reserve(score_fields_.size());
  for (const auto& kv : score_fields_) {
    names.push_back(kv.first.c_str());
    ptrs.push_back(kv.second.data());
  }

  if (!aethermc_tetmesh_write_vtk(mesh_, out_file.c_str(),
        static_cast<int32_t>(names.size()),
        names.empty() ? nullptr : names.data(),
        ptrs.empty() ? nullptr : ptrs.data())) {
    warning(fmt::format("AetherMC failed to write mesh tally VTK '{}'.", out_file));
  }
}

Position AetherMesh::centroid(int bin) const
{
  double c[3];
  aethermc_tetmesh_centroid(mesh_, bin, c);
  return {c[0], c[1], c[2]};
}

int AetherMesh::n_vertices() const
{
  return aethermc_tetmesh_num_vertices(mesh_);
}

Position AetherMesh::vertex(int id) const
{
  double p[3];
  aethermc_tetmesh_vertex(mesh_, id, p);
  return {p[0], p[1], p[2]};
}

std::vector<int> AetherMesh::connectivity(int id) const
{
  int32_t conn[4];
  aethermc_tetmesh_connectivity(mesh_, id, conn);
  return {conn[0], conn[1], conn[2], conn[3]};
}

double AetherMesh::volume(int bin) const
{
  return aethermc_tetmesh_volume(mesh_, bin);
}

} // namespace openmc

#endif // OPENMC_AETHERMC_ENABLED
