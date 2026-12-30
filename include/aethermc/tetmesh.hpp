#ifndef AETHERMC_TETMESH_HPP
#define AETHERMC_TETMESH_HPP

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace aethermc {

struct TetMeshStats {
  int32_t num_vertices = 0;
  int32_t num_tets = 0;
  int32_t num_boundary_faces = 0;
  double total_volume = 0.0;
  double build_time_ms = 0.0;
  uint64_t memory_bytes = 0;
};

struct TetCrossing {
  int32_t tet_idx;
  double length;
};

// Hot cache-aligned 128-byte (exact 2 cache lines) 4-plane tetrahedron descriptor
struct alignas(64) TetPlanes {
  double nx[4];
  double ny[4];
  double nz[4];
  double d[4];
};

// Compact 20-byte hot topology record (Morton-ordered neighbors + original user element ID)
struct TetTopo {
  int32_t nbr[4];
  int32_t orig_id;
};

// Cold geometry descriptor (indexed by original user element ID; never touched during stepping!)
struct TetGeom {
  int32_t v[4];
  double volume;
  float bmin[3];
  float bmax[3];
};

// 8-wide conservative FP32 BVH node (shared layout for element & boundary BVHs)
struct alignas(64) TetBVH8Node {
  float min_x[8], max_x[8];
  float min_y[8], max_y[8];
  float min_z[8], max_z[8];
  int32_t child[8]; // >=0 internal node, <0 leaf -(idx+1), INT32_MIN empty
};

// 8-triangle SoA packet for exterior boundary faces (used for ray entry / re-entry)
struct alignas(64) BndTriPack8 {
  double v[3][3][8]; // [vert 0..2][axis 0..2][lane 0..7]
  double nx[8], ny[8], nz[8];
  int32_t tet_idx[8];
  int32_t face_idx[8];
  int32_t count;
};

class TetMesh {
public:
  TetMesh() = default;

  // Build from flat arrays: vertices (3 * n_verts), tets (4 * n_tets)
  bool build(
      int32_t n_verts,
      const double* vertices,
      int32_t n_tets,
      const int32_t* tets,
      double length_multiplier = 1.0);

  // Load directly from .amsh, .vtk (ASCII/binary), or .h5m (pure HDF5)
  bool load_file(const std::string& filename, double length_multiplier = 1.0);

  // Save compact binary .amsh container
  bool save_amsh(const std::string& filename) const;

  // Export legacy VTK unstructured grid with optional per-tet cell data arrays
  bool write_vtk(
      const std::string& filename,
      const std::vector<std::pair<std::string, std::vector<double>>>& cell_data = {}) const;

  // Point location: returns 0-based tet index, or -1 if outside mesh.
  // Optional direction `dir` breaks ties on shared faces/boundaries.
  int32_t find_element(const double xyz[3], const double* dir = nullptr) const;

  // OpenMP-parallel batch point location
  void find_element_batch(
      int64_t n_pts,
      const double* points,
      int32_t* out_tets) const;

  // Exact track-length crossing: returns list of (tet_idx, segment_length) along [r0, r1].
  // Note: segment lengths are physical lengths in [0, |r1 - r0|] (not normalized).
  void track_segments(
      const double r0[3],
      const double r1[3],
      std::vector<int32_t>& out_tets,
      std::vector<double>& out_lengths) const;

  // Zero-copy direct-write track crossings (returns total crossing count; if > max_out,
  // caller can retry with a larger buffer). When normalize=true, writes seg_len / |r1 - r0|.
  int32_t track_segments_direct(
      const double r0[3],
      const double r1[3],
      bool normalize,
      int32_t* out_tets,
      double* out_lengths,
      int32_t max_out) const;

  // Geometry queries
  int32_t num_vertices() const { return static_cast<int32_t>(vertices_.size() / 3); }
  int32_t num_tets() const { return static_cast<int32_t>(geom_.size()); }
  int32_t num_boundary_faces() const { return stats_.num_boundary_faces; }
  double volume(int32_t tet_idx) const { return geom_[tet_idx].volume; }
  void centroid(int32_t tet_idx, double out[3]) const;
  void vertex(int32_t vert_idx, double out[3]) const;
  void connectivity(int32_t tet_idx, int32_t out[4]) const;
  void bbox(double min_out[3], double max_out[3]) const;

  const TetMeshStats& stats() const { return stats_; }

private:
  bool point_in_tet_morton(int32_t m_idx, const double xyz[3], double tol) const;
  int32_t find_element_bvh_morton(const double xyz[3], const double* dir) const;
  int32_t find_element_morton(const double xyz[3], const double* dir) const;
  bool find_boundary_entry(
      const double org[3],
      const double dir[3],
      double t_min,
      double t_max,
      int32_t exclude_morton_tet,
      double& out_t,
      int32_t& out_morton_tet) const;

  void build_elem_bvh8();
  void build_boundary_bvh8();

  std::vector<double> vertices_; // 3 * n_verts (already scaled by length_multiplier)
  // Hot Morton Z-order stepping arrays (indexed by internal Morton index m_idx)
  std::vector<TetPlanes> planes_;
  std::vector<TetTopo> topo_;
  // Cold geometry array (indexed by original user tet_idx)
  std::vector<TetGeom> geom_;

  // Element AABB BVH8 (leaves store slices into elem_leaf_ids_)
  std::vector<TetBVH8Node> elem_nodes_;
  std::vector<int32_t> elem_leaf_offsets_;
  std::vector<int32_t> elem_leaf_counts_;
  std::vector<int32_t> elem_leaf_ids_;

  // Exterior boundary face watertight BVH8
  std::vector<TetBVH8Node> bnd_nodes_;
  std::vector<BndTriPack8> bnd_packs_;

  double bbox_min_[3] = {0.0, 0.0, 0.0};
  double bbox_max_[3] = {0.0, 0.0, 0.0};
  double diag_scale_ = 1.0;
  uint64_t mesh_uid_ = 0;
  TetMeshStats stats_{};
};

} // namespace aethermc

#endif // AETHERMC_TETMESH_HPP
