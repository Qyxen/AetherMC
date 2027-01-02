#include "aethermc/tetmesh.hpp"
#include "aethermc/binary_io.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef AETHERMC_HAS_HDF5
#include <hdf5.h>
#endif

namespace aethermc {

namespace {

constexpr int32_t EMPTY_CHILD = std::numeric_limits<int32_t>::min();
constexpr double INF_D = std::numeric_limits<double>::infinity();
constexpr float INF_F = std::numeric_limits<float>::infinity();
constexpr int32_t MAX_ELEM_LEAF = 8;

std::atomic<uint64_t> g_tetmesh_uid_counter{1};

struct AABB64 {
  double lo[3] = {INF_D, INF_D, INF_D};
  double hi[3] = {-INF_D, -INF_D, -INF_D};

  void expand(const double p[3]) {
    for (int a = 0; a < 3; ++a) {
      if (p[a] < lo[a]) lo[a] = p[a];
      if (p[a] > hi[a]) hi[a] = p[a];
    }
  }
  void expand(const AABB64& o) {
    for (int a = 0; a < 3; ++a) {
      if (o.lo[a] < lo[a]) lo[a] = o.lo[a];
      if (o.hi[a] > hi[a]) hi[a] = o.hi[a];
    }
  }
  double area() const {
    double dx = std::max(0.0, hi[0] - lo[0]);
    double dy = std::max(0.0, hi[1] - lo[1]);
    double dz = std::max(0.0, hi[2] - lo[2]);
    return 2.0 * (dx * dy + dy * dz + dz * dx);
  }
};

struct PrimInfo {
  AABB64 bbox;
  double centroid[3];
  int32_t orig_idx;
};

struct BinNode {
  AABB64 bbox;
  int32_t left = -1;
  int32_t right = -1;
  int32_t first = 0;
  int32_t count = 0;
  bool is_leaf() const { return count > 0; }
};

int32_t build_bin_bvh(
    std::vector<BinNode>& nodes,
    std::vector<PrimInfo>& prims,
    int32_t first,
    int32_t count,
    int32_t max_leaf) {
  int32_t idx = static_cast<int32_t>(nodes.size());
  nodes.emplace_back();

  AABB64 bounds, cb;
  for (int32_t i = first; i < first + count; ++i) {
    bounds.expand(prims[i].bbox);
    cb.expand(prims[i].centroid);
  }
  nodes[idx].bbox = bounds;

  if (count <= max_leaf) {
    nodes[idx].first = first;
    nodes[idx].count = count;
    return idx;
  }

  constexpr int NBINS = 12;
  int best_axis = -1;
  int best_split = -1;
  double best_cost = INF_D;
  double parent_area = bounds.area();

  for (int ax = 0; ax < 3; ++ax) {
    double cmin = cb.lo[ax], cmax = cb.hi[ax];
    if (cmax - cmin <= 1e-15) continue;
    double scale = NBINS / (cmax - cmin);

    AABB64 bin_bb[NBINS];
    int bin_cnt[NBINS] = {};
    for (int32_t i = first; i < first + count; ++i) {
      int b = static_cast<int>((prims[i].centroid[ax] - cmin) * scale);
      if (b < 0) b = 0;
      if (b >= NBINS) b = NBINS - 1;
      bin_bb[b].expand(prims[i].bbox);
      bin_cnt[b]++;
    }

    AABB64 r_bb[NBINS];
    int r_cnt[NBINS];
    AABB64 cur_bb;
    int cur_cnt = 0;
    for (int b = NBINS - 1; b >= 1; --b) {
      cur_bb.expand(bin_bb[b]);
      cur_cnt += bin_cnt[b];
      r_bb[b] = cur_bb;
      r_cnt[b] = cur_cnt;
    }

    AABB64 l_bb;
    int l_cnt = 0;
    for (int b = 0; b < NBINS - 1; ++b) {
      l_bb.expand(bin_bb[b]);
      l_cnt += bin_cnt[b];
      if (l_cnt == 0 || r_cnt[b + 1] == 0) continue;
      double cost = (l_bb.area() * l_cnt + r_bb[b + 1].area() * r_cnt[b + 1]);
      if (cost < best_cost) {
        best_cost = cost;
        best_axis = ax;
        best_split = b;
      }
    }
  }

  int32_t mid = first + count / 2;
  if (best_axis >= 0 && (parent_area <= 0.0 || best_cost < parent_area * count * 1.1)) {
    double cmin = cb.lo[best_axis], cmax = cb.hi[best_axis];
    double scale = NBINS / (cmax - cmin);
    auto it = std::partition(
        prims.begin() + first, prims.begin() + first + count,
        [&](const PrimInfo& p) {
          int b = static_cast<int>((p.centroid[best_axis] - cmin) * scale);
          if (b < 0) b = 0;
          if (b >= NBINS) b = NBINS - 1;
          return b <= best_split;
        });
    mid = static_cast<int32_t>(it - prims.begin());
    if (mid == first || mid == first + count) mid = first + count / 2;
  } else {
    int ax = 0;
    double ex = cb.hi[0] - cb.lo[0], ey = cb.hi[1] - cb.lo[1], ez = cb.hi[2] - cb.lo[2];
    if (ey > ex && ey >= ez) ax = 1;
    else if (ez > ex && ez >= ey) ax = 2;
    std::nth_element(
        prims.begin() + first, prims.begin() + mid, prims.begin() + first + count,
        [ax](const PrimInfo& a, const PrimInfo& b) { return a.centroid[ax] < b.centroid[ax]; });
  }

  int32_t l = build_bin_bvh(nodes, prims, first, mid - first, max_leaf);
  int32_t r = build_bin_bvh(nodes, prims, mid, first + count - mid, max_leaf);
  nodes[idx].left = l;
  nodes[idx].right = r;
  return idx;
}

template <typename MakeLeafFn>
int32_t collapse_bvh8(
    const std::vector<BinNode>& bnodes,
    int32_t root_idx,
    std::vector<TetBVH8Node>& out_nodes,
    double aabb_pad,
    MakeLeafFn&& make_leaf) {
  int32_t out_idx = static_cast<int32_t>(out_nodes.size());
  out_nodes.emplace_back();
  TetBVH8Node& dst = out_nodes[out_idx];
  for (int k = 0; k < 8; ++k) {
    dst.min_x[k] = INF_F; dst.max_x[k] = -INF_F;
    dst.min_y[k] = INF_F; dst.max_y[k] = -INF_F;
    dst.min_z[k] = INF_F; dst.max_z[k] = -INF_F;
    dst.child[k] = EMPTY_CHILD;
  }

  int32_t ch[8];
  int n_ch = 0;
  if (bnodes[root_idx].is_leaf()) {
    ch[n_ch++] = root_idx;
  } else {
    ch[n_ch++] = bnodes[root_idx].left;
    ch[n_ch++] = bnodes[root_idx].right;
    while (n_ch < 8) {
      int best_k = -1;
      double best_area = -1.0;
      for (int k = 0; k < n_ch; ++k) {
        if (!bnodes[ch[k]].is_leaf()) {
          double a = bnodes[ch[k]].bbox.area();
          if (a > best_area) { best_area = a; best_k = k; }
        }
      }
      if (best_k < 0) break;
      int32_t split = ch[best_k];
      ch[best_k] = bnodes[split].left;
      ch[n_ch++] = bnodes[split].right;
    }
  }

  for (int k = 0; k < n_ch; ++k) {
    const BinNode& bn = bnodes[ch[k]];
    float lx = std::nextafter(static_cast<float>(bn.bbox.lo[0] - aabb_pad), -INF_F);
    float ly = std::nextafter(static_cast<float>(bn.bbox.lo[1] - aabb_pad), -INF_F);
    float lz = std::nextafter(static_cast<float>(bn.bbox.lo[2] - aabb_pad), -INF_F);
    float hx = std::nextafter(static_cast<float>(bn.bbox.hi[0] + aabb_pad), INF_F);
    float hy = std::nextafter(static_cast<float>(bn.bbox.hi[1] + aabb_pad), INF_F);
    float hz = std::nextafter(static_cast<float>(bn.bbox.hi[2] + aabb_pad), INF_F);

    int32_t child_ref;
    if (bn.is_leaf()) {
      child_ref = -(make_leaf(bn.first, bn.count) + 1);
    } else {
      child_ref = collapse_bvh8(bnodes, ch[k], out_nodes, aabb_pad, make_leaf);
    }
    TetBVH8Node& cur = out_nodes[out_idx];
    cur.min_x[k] = lx; cur.max_x[k] = hx;
    cur.min_y[k] = ly; cur.max_y[k] = hy;
    cur.min_z[k] = lz; cur.max_z[k] = hz;
    cur.child[k] = child_ref;
  }
  return out_idx;
}

struct Ray8 {
  double org[3], dir[3];
  int kx, ky, kz;
  double Sx, Sy, Sz;
  float org_f[3], inv_dir_f[3];

  void init(const double o[3], const double d[3]) {
    org[0] = o[0]; org[1] = o[1]; org[2] = o[2];
    dir[0] = d[0]; dir[1] = d[1]; dir[2] = d[2];
    double ax = std::abs(d[0]), ay = std::abs(d[1]), az = std::abs(d[2]);
    if (ax >= ay && ax >= az) kz = 0;
    else if (ay >= az) kz = 1;
    else kz = 2;
    kx = (kz + 1) % 3;
    ky = (kx + 1) % 3;
    if (d[kz] < 0.0) std::swap(kx, ky);
    double inv_dz = 1.0 / d[kz];
    Sx = d[kx] * inv_dz;
    Sy = d[ky] * inv_dz;
    Sz = inv_dz;
    for (int a = 0; a < 3; ++a) {
      org_f[a] = static_cast<float>(o[a]);
      inv_dir_f[a] = (d[a] != 0.0) ? static_cast<float>(1.0 / d[a]) : (d[a] >= 0.0 ? INF_F : -INF_F);
    }
  }
};

inline uint32_t intersect_bvh8_ray(
    const TetBVH8Node& node, const Ray8& r, float t_min_f, float t_max_f, float tnear_out[8]) {
#if defined(__AVX2__)
  const __m256 ox = _mm256_set1_ps(r.org_f[0]);
  const __m256 oy = _mm256_set1_ps(r.org_f[1]);
  const __m256 oz = _mm256_set1_ps(r.org_f[2]);
  const __m256 ix = _mm256_set1_ps(r.inv_dir_f[0]);
  const __m256 iy = _mm256_set1_ps(r.inv_dir_f[1]);
  const __m256 iz = _mm256_set1_ps(r.inv_dir_f[2]);

  __m256 tx0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.min_x), ox), ix);
  __m256 tx1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.max_x), ox), ix);
  __m256 ty0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.min_y), oy), iy);
  __m256 ty1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.max_y), oy), iy);
  __m256 tz0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.min_z), oz), iz);
  __m256 tz1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.max_z), oz), iz);

  __m256 tmin = _mm256_max_ps(
      _mm256_set1_ps(t_min_f),
      _mm256_max_ps(_mm256_min_ps(tx0, tx1), _mm256_max_ps(_mm256_min_ps(ty0, ty1), _mm256_min_ps(tz0, tz1))));
  __m256 tmax = _mm256_min_ps(
      _mm256_set1_ps(t_max_f),
      _mm256_min_ps(_mm256_max_ps(tx0, tx1), _mm256_min_ps(_mm256_max_ps(ty0, ty1), _mm256_max_ps(tz0, tz1))));

  // Conservative FP32 slab slack (Ize 2013)
  tmax = _mm256_mul_ps(tmax, _mm256_set1_ps(1.000001f));
  _mm256_store_ps(tnear_out, tmin);
  __m256 hit = _mm256_cmp_ps(tmin, tmax, _CMP_LE_OQ);
  return static_cast<uint32_t>(_mm256_movemask_ps(hit));
#else
  uint32_t mask = 0;
  for (int k = 0; k < 8; ++k) {
    float tx0 = (node.min_x[k] - r.org_f[0]) * r.inv_dir_f[0];
    float tx1 = (node.max_x[k] - r.org_f[0]) * r.inv_dir_f[0];
    float ty0 = (node.min_y[k] - r.org_f[1]) * r.inv_dir_f[1];
    float ty1 = (node.max_y[k] - r.org_f[1]) * r.inv_dir_f[1];
    float tz0 = (node.min_z[k] - r.org_f[2]) * r.inv_dir_f[2];
    float tz1 = (node.max_z[k] - r.org_f[2]) * r.inv_dir_f[2];
    float tmin = std::max({t_min_f, std::min(tx0, tx1), std::min(ty0, ty1), std::min(tz0, tz1)});
    float tmax = std::min({t_max_f, std::max(tx0, tx1), std::max(ty0, ty1), std::max(tz0, tz1)}) * 1.000001f;
    tnear_out[k] = tmin;
    if (tmin <= tmax) mask |= (1u << k);
  }
  return mask;
#endif
}

inline uint32_t point_in_bvh8(const TetBVH8Node& node, float px, float py, float pz) {
#if defined(__AVX2__)
  __m256 x = _mm256_set1_ps(px), y = _mm256_set1_ps(py), z = _mm256_set1_ps(pz);
  __m256 mx = _mm256_and_ps(_mm256_cmp_ps(x, _mm256_load_ps(node.min_x), _CMP_GE_OQ),
                            _mm256_cmp_ps(x, _mm256_load_ps(node.max_x), _CMP_LE_OQ));
  __m256 my = _mm256_and_ps(_mm256_cmp_ps(y, _mm256_load_ps(node.min_y), _CMP_GE_OQ),
                            _mm256_cmp_ps(y, _mm256_load_ps(node.max_y), _CMP_LE_OQ));
  __m256 mz = _mm256_and_ps(_mm256_cmp_ps(z, _mm256_load_ps(node.min_z), _CMP_GE_OQ),
                            _mm256_cmp_ps(z, _mm256_load_ps(node.max_z), _CMP_LE_OQ));
  return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_and_ps(mx, _mm256_and_ps(my, mz))));
#else
  uint32_t mask = 0;
  for (int k = 0; k < 8; ++k) {
    if (px >= node.min_x[k] && px <= node.max_x[k] &&
        py >= node.min_y[k] && py <= node.max_y[k] &&
        pz >= node.min_z[k] && pz <= node.max_z[k]) {
      mask |= (1u << k);
    }
  }
  return mask;
#endif
}

// Strictly non-contracted IEEE-754 watertight Woop ray-triangle intersection (entering faces)
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void intersect_bnd_pack_entering(
    const BndTriPack8& pk,
    const Ray8& ray,
    double t_min,
    double& t_best,
    int32_t& best_tet,
    int32_t exclude_tet,
    float& t_best_f) {
  const double ox = ray.org[ray.kx], oy = ray.org[ray.ky], oz = ray.org[ray.kz];
  const double dx = ray.dir[0], dy = ray.dir[1], dz = ray.dir[2];
  for (int i = 0; i < pk.count; ++i) {
    if (pk.tet_idx[i] == exclude_tet) continue;
    // Entering boundary face: ray direction points inward (dot with outward normal < 0)
    double ndot = pk.nx[i] * dx + pk.ny[i] * dy + pk.nz[i] * dz;
    if (ndot >= 0.0) continue;

    double Az = pk.v[0][ray.kz][i] - oz;
    double Bz = pk.v[1][ray.kz][i] - oz;
    double Cz = pk.v[2][ray.kz][i] - oz;
    double Ax = (pk.v[0][ray.kx][i] - ox) - ray.Sx * Az;
    double Ay = (pk.v[0][ray.ky][i] - oy) - ray.Sy * Az;
    double Bx = (pk.v[1][ray.kx][i] - ox) - ray.Sx * Bz;
    double By = (pk.v[1][ray.ky][i] - oy) - ray.Sy * Bz;
    double Cx = (pk.v[2][ray.kx][i] - ox) - ray.Sx * Cz;
    double Cy = (pk.v[2][ray.ky][i] - oy) - ray.Sy * Cz;

    double U = Cx * By - Cy * Bx;
    double V = Ax * Cy - Ay * Cx;
    double W = Bx * Ay - By * Ax;
    if ((U < 0.0 || V < 0.0 || W < 0.0) && (U > 0.0 || V > 0.0 || W > 0.0)) continue;
    double det = U + V + W;
    if (det == 0.0) continue;

    double T = U * Az + V * Bz + W * Cz;
    double t = (T * ray.Sz) / det;
    if (t >= t_min && t < t_best) {
      t_best = t;
      best_tet = pk.tet_idx[i];
      t_best_f = std::nextafter(static_cast<float>(t), INF_F);
    }
  }
}

static inline uint32_t bswap32(uint32_t x) {
  return ((x & 0xFF000000u) >> 24) | ((x & 0x00FF0000u) >> 8) |
         ((x & 0x0000FF00u) << 8) | ((x & 0x000000FFu) << 24);
}
static inline uint64_t bswap64(uint64_t x) {
  return ((x & 0xFF00000000000000ULL) >> 56) | ((x & 0x00FF000000000000ULL) >> 40) |
         ((x & 0x0000FF0000000000ULL) >> 24) | ((x & 0x000000FF00000000ULL) >> 8) |
         ((x & 0x00000000FF000000ULL) << 8)  | ((x & 0x0000000000FF0000ULL) << 24) |
         ((x & 0x000000000000FF00ULL) << 40) | ((x & 0x00000000000000FFULL) << 56);
}

static std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

// Expand 10-bit integer into 30-bit Morton code component (interleaved by 2 zero bits)
static inline uint32_t expand_bits_10(uint32_t v) {
  v = (v * 0x00010001u) & 0xFF0000FFu;
  v = (v * 0x00000101u) & 0x0F00F00Fu;
  v = (v * 0x00000011u) & 0xC30C30C3u;
  v = (v * 0x00000005u) & 0x49249249u;
  return v;
}

static inline uint32_t morton_3d(double nx, double ny, double nz) {
  uint32_t x = static_cast<uint32_t>(std::clamp(nx * 1023.0, 0.0, 1023.0));
  uint32_t y = static_cast<uint32_t>(std::clamp(ny * 1023.0, 0.0, 1023.0));
  uint32_t z = static_cast<uint32_t>(std::clamp(nz * 1023.0, 0.0, 1023.0));
  return (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z);
}

// Per-thread last-hit cache for O(1) continuous-transport point location (stores Morton index!)
struct ThreadTetHint {
  uint64_t uid = 0;
  int32_t tet = -1;
};
thread_local ThreadTetHint tl_hint;

} // namespace

//==============================================================================
// TetMesh::build
//==============================================================================

bool TetMesh::build(
    int32_t n_verts,
    const double* vertices,
    int32_t n_tets,
    const int32_t* tets,
    double length_multiplier) {
  constexpr int32_t MAX_VERTS = (std::numeric_limits<int32_t>::max)() / 3;
  constexpr int32_t MAX_TETS = (std::numeric_limits<int32_t>::max)() / 4;
  if (n_verts < 4 || n_tets < 1 || n_verts > MAX_VERTS || n_tets > MAX_TETS ||
      !vertices || !tets) {
    return false;
  }
  if (!std::isfinite(length_multiplier) || length_multiplier <= 0.0) {
    return false;
  }
  for (int32_t i = 0; i < n_verts; ++i) {
    if (!std::isfinite(vertices[3 * i + 0]) ||
        !std::isfinite(vertices[3 * i + 1]) ||
        !std::isfinite(vertices[3 * i + 2])) {
      return false;
    }
  }
  for (int32_t i = 0; i < n_tets; ++i) {
    for (int k = 0; k < 4; ++k) {
      int32_t vi = tets[4 * i + k];
      if (vi < 0 || vi >= n_verts) return false;
    }
  }
  auto t_start = std::chrono::steady_clock::now();

  double lm = length_multiplier;
  vertices_.resize(static_cast<size_t>(n_verts) * 3);
  bbox_min_[0] = bbox_min_[1] = bbox_min_[2] = INF_D;
  bbox_max_[0] = bbox_max_[1] = bbox_max_[2] = -INF_D;

  for (int32_t i = 0; i < n_verts; ++i) {
    double x = vertices[3 * i + 0] * lm;
    double y = vertices[3 * i + 1] * lm;
    double z = vertices[3 * i + 2] * lm;
    vertices_[3 * i + 0] = x;
    vertices_[3 * i + 1] = y;
    vertices_[3 * i + 2] = z;
    if (x < bbox_min_[0]) bbox_min_[0] = x;
    if (y < bbox_min_[1]) bbox_min_[1] = y;
    if (z < bbox_min_[2]) bbox_min_[2] = z;
    if (x > bbox_max_[0]) bbox_max_[0] = x;
    if (y > bbox_max_[1]) bbox_max_[1] = y;
    if (z > bbox_max_[2]) bbox_max_[2] = z;
  }

  double dx = bbox_max_[0] - bbox_min_[0];
  double dy = bbox_max_[1] - bbox_min_[1];
  double dz = bbox_max_[2] - bbox_min_[2];
  diag_scale_ = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1.0);

  // Face f is opposite local vertex f
  static constexpr int FACE_VERTS[4][3] = {
      {1, 2, 3},
      {0, 3, 2},
      {0, 1, 3},
      {0, 2, 1},
  };

  // Compute 3D Morton Z-order permutation of tet centroids for L1/L2 spatial locality!
  double inv_dx = (dx > 1e-15) ? (1.0 / dx) : 0.0;
  double inv_dy = (dy > 1e-15) ? (1.0 / dy) : 0.0;
  double inv_dz = (dz > 1e-15) ? (1.0 / dz) : 0.0;

  struct MortonPair {
    uint32_t code;
    int32_t orig_id;
    bool operator<(const MortonPair& o) const {
      return (code != o.code) ? (code < o.code) : (orig_id < o.orig_id);
    }
  };
  std::vector<MortonPair> mpairs(static_cast<size_t>(n_tets));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int32_t i = 0; i < n_tets; ++i) {
    double cx = 0.0, cy = 0.0, cz = 0.0;
    for (int k = 0; k < 4; ++k) {
      const double* p = &vertices_[3 * tets[4 * i + k]];
      cx += p[0]; cy += p[1]; cz += p[2];
    }
    cx = (0.25 * cx - bbox_min_[0]) * inv_dx;
    cy = (0.25 * cy - bbox_min_[1]) * inv_dy;
    cz = (0.25 * cz - bbox_min_[2]) * inv_dz;
    mpairs[i] = {morton_3d(cx, cy, cz), i};
  }
  std::sort(mpairs.begin(), mpairs.end());

  planes_.resize(static_cast<size_t>(n_tets));
  topo_.resize(static_cast<size_t>(n_tets));
  geom_.resize(static_cast<size_t>(n_tets));
  double total_vol = 0.0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : total_vol) schedule(static)
#endif
  for (int32_t m_idx = 0; m_idx < n_tets; ++m_idx) {
    int32_t oid = mpairs[m_idx].orig_id;
    TetPlanes& tp = planes_[m_idx];
    TetTopo& tt = topo_[m_idx];
    TetGeom& tg = geom_[oid];

    int32_t v0 = tets[4 * oid + 0];
    int32_t v1 = tets[4 * oid + 1];
    int32_t v2 = tets[4 * oid + 2];
    int32_t v3 = tets[4 * oid + 3];
    tg.v[0] = v0; tg.v[1] = v1; tg.v[2] = v2; tg.v[3] = v3;
    tt.nbr[0] = tt.nbr[1] = tt.nbr[2] = tt.nbr[3] = -1;
    tt.orig_id = oid;

    const double* p[4] = {
        &vertices_[3 * v0], &vertices_[3 * v1],
        &vertices_[3 * v2], &vertices_[3 * v3],
    };

    double e1[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
    double e2[3] = {p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]};
    double e3[3] = {p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]};
    double cx = e2[1] * e3[2] - e2[2] * e3[1];
    double cy = e2[2] * e3[0] - e2[0] * e3[2];
    double cz = e2[0] * e3[1] - e2[1] * e3[0];
    double vol6 = e1[0] * cx + e1[1] * cy + e1[2] * cz;
    tg.volume = std::abs(vol6) * (1.0 / 6.0);
    total_vol += tg.volume;

    // Tight conservative FP32 AABB
    double lo[3] = {p[0][0], p[0][1], p[0][2]};
    double hi[3] = {p[0][0], p[0][1], p[0][2]};
    for (int k = 1; k < 4; ++k) {
      for (int a = 0; a < 3; ++a) {
        if (p[k][a] < lo[a]) lo[a] = p[k][a];
        if (p[k][a] > hi[a]) hi[a] = p[k][a];
      }
    }
    double pad = std::max(1e-7 * diag_scale_, 1e-10);
    for (int a = 0; a < 3; ++a) {
      tg.bmin[a] = std::nextafter(static_cast<float>(lo[a] - pad), -INF_F);
      tg.bmax[a] = std::nextafter(static_cast<float>(hi[a] + pad), INF_F);
    }

    // Compute 4 strictly outward unit face planes (n_f . x <= d_f inside tet)
    for (int f = 0; f < 4; ++f) {
      const double* pa = p[FACE_VERTS[f][0]];
      const double* pb = p[FACE_VERTS[f][1]];
      const double* pc = p[FACE_VERTS[f][2]];
      const double* popp = p[f];

      double ab[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
      double ac[3] = {pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
      double nx = ab[1] * ac[2] - ab[2] * ac[1];
      double ny = ab[2] * ac[0] - ab[0] * ac[2];
      double nz = ab[0] * ac[1] - ab[1] * ac[0];
      double nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
      if (nlen > 0.0) {
        double inv = 1.0 / nlen;
        nx *= inv; ny *= inv; nz *= inv;
      }
      double dot_opp = nx * (popp[0] - pa[0]) + ny * (popp[1] - pa[1]) + nz * (popp[2] - pa[2]);
      if (dot_opp > 0.0) {
        nx = -nx; ny = -ny; nz = -nz;
      }
      tp.nx[f] = nx;
      tp.ny[f] = ny;
      tp.nz[f] = nz;
      tp.d[f] = nx * pa[0] + ny * pa[1] + nz * pa[2];
    }
  }

  // Build O(N log N) face-adjacency neighbor table in Morton index space!
  struct FaceKey {
    int32_t a, b, c;
    int32_t m_tet;
    int8_t face;
    bool operator<(const FaceKey& o) const {
      if (a != o.a) return a < o.a;
      if (b != o.b) return b < o.b;
      return c < o.c;
    }
  };
  std::vector<FaceKey> fkeys(static_cast<size_t>(n_tets) * 4);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int32_t m_idx = 0; m_idx < n_tets; ++m_idx) {
    const TetGeom& tg = geom_[topo_[m_idx].orig_id];
    for (int f = 0; f < 4; ++f) {
      int32_t v[3] = {tg.v[FACE_VERTS[f][0]], tg.v[FACE_VERTS[f][1]], tg.v[FACE_VERTS[f][2]]};
      if (v[0] > v[1]) std::swap(v[0], v[1]);
      if (v[1] > v[2]) std::swap(v[1], v[2]);
      if (v[0] > v[1]) std::swap(v[0], v[1]);
      fkeys[static_cast<size_t>(m_idx) * 4 + f] = {v[0], v[1], v[2], m_idx, static_cast<int8_t>(f)};
    }
  }
  std::sort(fkeys.begin(), fkeys.end());

  int32_t n_bnd = 0;
  for (size_t k = 0; k < fkeys.size(); ) {
    if (k + 1 < fkeys.size() &&
        fkeys[k].a == fkeys[k + 1].a &&
        fkeys[k].b == fkeys[k + 1].b &&
        fkeys[k].c == fkeys[k + 1].c) {
      topo_[fkeys[k].m_tet].nbr[fkeys[k].face] = fkeys[k + 1].m_tet;
      topo_[fkeys[k + 1].m_tet].nbr[fkeys[k + 1].face] = fkeys[k].m_tet;
      k += 2;
    } else {
      ++n_bnd;
      ++k;
    }
  }

  build_elem_bvh8();
  build_boundary_bvh8();

  mesh_uid_ = g_tetmesh_uid_counter.fetch_add(1, std::memory_order_relaxed);
  auto t_end = std::chrono::steady_clock::now();

  stats_.num_vertices = n_verts;
  stats_.num_tets = n_tets;
  stats_.num_boundary_faces = n_bnd;
  stats_.total_volume = total_vol;
  stats_.build_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
  stats_.memory_bytes =
      vertices_.size() * sizeof(double) +
      planes_.size() * sizeof(TetPlanes) +
      topo_.size() * sizeof(TetTopo) +
      geom_.size() * sizeof(TetGeom) +
      elem_nodes_.size() * sizeof(TetBVH8Node) +
      elem_leaf_ids_.size() * sizeof(int32_t) +
      bnd_nodes_.size() * sizeof(TetBVH8Node) +
      bnd_packs_.size() * sizeof(BndTriPack8);
  return true;
}

void TetMesh::build_elem_bvh8() {
  elem_nodes_.clear();
  elem_leaf_offsets_.clear();
  elem_leaf_counts_.clear();
  elem_leaf_ids_.clear();
  if (planes_.empty()) return;

  const int32_t n = static_cast<int32_t>(planes_.size());
  std::vector<PrimInfo> prims(n);
  for (int32_t m_idx = 0; m_idx < n; ++m_idx) {
    prims[m_idx].orig_idx = m_idx; // stores Morton index!
    const TetGeom& tg = geom_[topo_[m_idx].orig_id];
    for (int k = 0; k < 4; ++k) {
      prims[m_idx].bbox.expand(&vertices_[3 * tg.v[k]]);
    }
    for (int a = 0; a < 3; ++a) {
      prims[m_idx].centroid[a] = 0.5 * (prims[m_idx].bbox.lo[a] + prims[m_idx].bbox.hi[a]);
    }
  }

  std::vector<BinNode> bnodes;
  bnodes.reserve(static_cast<size_t>(n) * 2);
  int32_t root = build_bin_bvh(bnodes, prims, 0, n, MAX_ELEM_LEAF);

  double pad = std::max(1e-6 * diag_scale_, 1e-9);
  elem_leaf_ids_.reserve(n);
  collapse_bvh8(bnodes, root, elem_nodes_, pad, [&](int32_t first, int32_t count) -> int32_t {
    int32_t leaf_idx = static_cast<int32_t>(elem_leaf_offsets_.size());
    elem_leaf_offsets_.push_back(static_cast<int32_t>(elem_leaf_ids_.size()));
    elem_leaf_counts_.push_back(count);
    for (int32_t k = 0; k < count; ++k) {
      elem_leaf_ids_.push_back(prims[first + k].orig_idx);
    }
    return leaf_idx;
  });
}

void TetMesh::build_boundary_bvh8() {
  bnd_nodes_.clear();
  bnd_packs_.clear();

  static constexpr int FACE_VERTS[4][3] = {
      {1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1},
  };

  struct BndFace {
    double v[3][3];
    double nx, ny, nz;
    int32_t m_tet_idx;
    int32_t face_idx;
  };
  std::vector<BndFace> bfaces;
  bfaces.reserve(static_cast<size_t>(stats_.num_boundary_faces + 64));

  for (int32_t m_idx = 0; m_idx < static_cast<int32_t>(planes_.size()); ++m_idx) {
    const TetPlanes& tp = planes_[m_idx];
    const TetTopo& tt = topo_[m_idx];
    const TetGeom& tg = geom_[tt.orig_id];
    for (int f = 0; f < 4; ++f) {
      if (tt.nbr[f] >= 0) continue;
      BndFace bf;
      bf.m_tet_idx = m_idx;
      bf.face_idx = f;
      bf.nx = tp.nx[f]; bf.ny = tp.ny[f]; bf.nz = tp.nz[f];
      for (int k = 0; k < 3; ++k) {
        const double* p = &vertices_[3 * tg.v[FACE_VERTS[f][k]]];
        bf.v[k][0] = p[0]; bf.v[k][1] = p[1]; bf.v[k][2] = p[2];
      }
      bfaces.push_back(bf);
    }
  }
  if (bfaces.empty()) return;

  const int32_t nb = static_cast<int32_t>(bfaces.size());
  std::vector<PrimInfo> prims(nb);
  for (int32_t i = 0; i < nb; ++i) {
    prims[i].orig_idx = i;
    for (int k = 0; k < 3; ++k) prims[i].bbox.expand(bfaces[i].v[k]);
    for (int a = 0; a < 3; ++a) {
      prims[i].centroid[a] = (bfaces[i].v[0][a] + bfaces[i].v[1][a] + bfaces[i].v[2][a]) * (1.0 / 3.0);
    }
  }

  std::vector<BinNode> bnodes;
  bnodes.reserve(static_cast<size_t>(nb) * 2);
  int32_t root = build_bin_bvh(bnodes, prims, 0, nb, 8);

  double pad = std::max(1e-6 * diag_scale_, 1e-9);
  collapse_bvh8(bnodes, root, bnd_nodes_, pad, [&](int32_t first, int32_t count) -> int32_t {
    int32_t pidx = static_cast<int32_t>(bnd_packs_.size());
    BndTriPack8 pk{};
    pk.count = count;
    for (int lane = 0; lane < 8; ++lane) {
      if (lane < count) {
        const BndFace& bf = bfaces[prims[first + lane].orig_idx];
        for (int k = 0; k < 3; ++k)
          for (int a = 0; a < 3; ++a)
            pk.v[k][a][lane] = bf.v[k][a];
        pk.nx[lane] = bf.nx; pk.ny[lane] = bf.ny; pk.nz[lane] = bf.nz;
        pk.tet_idx[lane] = bf.m_tet_idx;
        pk.face_idx[lane] = bf.face_idx;
      } else {
        pk.tet_idx[lane] = -1; pk.face_idx[lane] = -1;
      }
    }
    bnd_packs_.push_back(pk);
    return pidx;
  });
}

//==============================================================================
// Point Location & Pure-AVX2 Morton-Ordered Adjacency-Walking Track Segments
//==============================================================================

bool TetMesh::point_in_tet_morton(int32_t m_idx, const double xyz[3], double tol) const {
  const TetPlanes& tp = planes_[m_idx];
#if defined(__AVX2__)
  __m256d px = _mm256_set1_pd(xyz[0]);
  __m256d py = _mm256_set1_pd(xyz[1]);
  __m256d pz = _mm256_set1_pd(xyz[2]);
  __m256d dot = _mm256_fmadd_pd(_mm256_load_pd(tp.nx), px,
                _mm256_fmadd_pd(_mm256_load_pd(tp.ny), py,
                                _mm256_mul_pd(_mm256_load_pd(tp.nz), pz)));
  __m256d rhs = _mm256_add_pd(_mm256_load_pd(tp.d), _mm256_set1_pd(tol));
  __m256d cmp = _mm256_cmp_pd(dot, rhs, _CMP_LE_OQ);
  return _mm256_movemask_pd(cmp) == 0xF;
#else
  for (int f = 0; f < 4; ++f) {
    double s = tp.nx[f] * xyz[0] + tp.ny[f] * xyz[1] + tp.nz[f] * xyz[2] - tp.d[f];
    if (s > tol) return false;
  }
  return true;
#endif
}

int32_t TetMesh::find_element_bvh_morton(const double xyz[3], const double* dir) const {
  if (elem_nodes_.empty()) return -1;
  const double tol = std::max(1e-10 * diag_scale_, 1e-12);
  const float px = static_cast<float>(xyz[0]);
  const float py = static_cast<float>(xyz[1]);
  const float pz = static_cast<float>(xyz[2]);

  int32_t stack[64];
  int sp = 0;
  int32_t cur = 0;
  int32_t fallback_tet = -1;

  while (true) {
    const TetBVH8Node& node = elem_nodes_[cur];
    uint32_t mask = point_in_bvh8(node, px, py, pz);
    int32_t next_node = -1;

    while (mask) {
      int k = __builtin_ctz(mask);
      mask &= (mask - 1);
      int32_t ch = node.child[k];
      if (ch == EMPTY_CHILD) continue;
      if (ch < 0) {
        int32_t leaf = -(ch + 1);
        int32_t off = elem_leaf_offsets_[leaf];
        int32_t cnt = elem_leaf_counts_[leaf];
        for (int32_t i = 0; i < cnt; ++i) {
          int32_t mid = elem_leaf_ids_[off + i];
          const TetGeom& tg = geom_[topo_[mid].orig_id];
          if (px < tg.bmin[0] || px > tg.bmax[0] ||
              py < tg.bmin[1] || py > tg.bmax[1] ||
              pz < tg.bmin[2] || pz > tg.bmax[2]) {
            continue;
          }
          if (!point_in_tet_morton(mid, xyz, tol)) continue;
          if (!dir) return mid;
          const TetPlanes& tp = planes_[mid];
          bool entering_ok = true;
          for (int f = 0; f < 4; ++f) {
            double s = tp.nx[f] * xyz[0] + tp.ny[f] * xyz[1] + tp.nz[f] * xyz[2] - tp.d[f];
            if (std::abs(s) <= tol) {
              double nd = tp.nx[f] * dir[0] + tp.ny[f] * dir[1] + tp.nz[f] * dir[2];
              if (nd > 0.0) { entering_ok = false; break; }
            }
          }
          if (entering_ok) return mid;
          fallback_tet = mid;
        }
      } else if (next_node < 0) {
        next_node = ch;
      } else if (sp < 64) {
        stack[sp++] = ch;
      }
    }

    if (next_node >= 0) { cur = next_node; continue; }
    if (sp == 0) break;
    cur = stack[--sp];
  }
  return fallback_tet;
}

int32_t TetMesh::find_element_morton(const double xyz[3], const double* dir) const {
  if (planes_.empty()) return -1;
  const double pad = std::max(1e-7 * diag_scale_, 1e-10);
  if (xyz[0] < bbox_min_[0] - pad || xyz[0] > bbox_max_[0] + pad ||
      xyz[1] < bbox_min_[1] - pad || xyz[1] > bbox_max_[1] + pad ||
      xyz[2] < bbox_min_[2] - pad || xyz[2] > bbox_max_[2] + pad) {
    return -1;
  }

  const double tol = std::max(1e-10 * diag_scale_, 1e-12);
  if (tl_hint.uid == mesh_uid_ && tl_hint.tet >= 0 &&
      tl_hint.tet < static_cast<int32_t>(planes_.size())) {
    int32_t h = tl_hint.tet;
    if (!dir && point_in_tet_morton(h, xyz, tol)) return h;
    if (dir && point_in_tet_morton(h, xyz, -tol)) return h;
    const TetTopo& tt = topo_[h];
    for (int f = 0; f < 4; ++f) {
      int32_t nb = tt.nbr[f];
      if (nb >= 0 && point_in_tet_morton(nb, xyz, dir ? -tol : tol)) {
        tl_hint.tet = nb;
        return nb;
      }
    }
  }

  int32_t found = find_element_bvh_morton(xyz, dir);
  if (found >= 0) {
    tl_hint.uid = mesh_uid_;
    tl_hint.tet = found;
  }
  return found;
}

int32_t TetMesh::find_element(const double xyz[3], const double* dir) const {
  int32_t m_idx = find_element_morton(xyz, dir);
  return (m_idx >= 0) ? topo_[m_idx].orig_id : -1;
}

void TetMesh::find_element_batch(
    int64_t n_pts, const double* points, int32_t* out_tets) const {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < n_pts; ++i) {
    out_tets[i] = find_element(&points[3 * i], nullptr);
  }
}

bool TetMesh::find_boundary_entry(
    const double org[3],
    const double dir[3],
    double t_min,
    double t_max,
    int32_t exclude_tet,
    double& out_t,
    int32_t& out_tet) const {
  if (bnd_nodes_.empty()) return false;

  Ray8 ray;
  ray.init(org, dir);
  double t_best = t_max;
  int32_t best_tet = -1;
  float t_min_f = std::nextafter(static_cast<float>(std::max(0.0, t_min)), -INF_F);
  float t_best_f = std::nextafter(static_cast<float>(t_max), INF_F);

  int32_t stack_node[64];
  float stack_dist[64];
  int sp = 0, cur = 0;

  while (true) {
    const TetBVH8Node& node = bnd_nodes_[cur];
    alignas(32) float tnear[8];
    uint32_t mask = intersect_bvh8_ray(node, ray, t_min_f, t_best_f, tnear);
    int32_t next_node = -1;

    if (mask) {
      int32_t hit_ch[8];
      float hit_tn[8];
      int n = 0;
      while (mask) {
        int k = __builtin_ctz(mask);
        mask &= (mask - 1);
        int32_t ch = node.child[k];
        if (ch == EMPTY_CHILD) continue;
        hit_ch[n] = ch;
        hit_tn[n] = tnear[k];
        ++n;
      }
      for (int i = 1; i < n; ++i) {
        int32_t kc = hit_ch[i];
        float kt = hit_tn[i];
        int j = i - 1;
        while (j >= 0 && hit_tn[j] < kt) {
          hit_ch[j + 1] = hit_ch[j];
          hit_tn[j + 1] = hit_tn[j];
          --j;
        }
        hit_ch[j + 1] = kc;
        hit_tn[j + 1] = kt;
      }
      for (int i = n - 1; i >= 0; --i) {
        if (hit_tn[i] > t_best_f) continue;
        int32_t ch = hit_ch[i];
        if (ch < 0 && next_node < 0) {
          intersect_bnd_pack_entering(
              bnd_packs_[-(ch + 1)], ray, t_min, t_best, best_tet, exclude_tet, t_best_f);
        } else if (ch >= 0 && next_node < 0) {
          next_node = ch;
        } else if (sp < 64) {
          stack_node[sp] = ch;
          stack_dist[sp] = hit_tn[i];
          ++sp;
        }
      }
    }

    if (next_node >= 0) { cur = next_node; continue; }
    bool popped = false;
    while (sp > 0) {
      --sp;
      if (stack_dist[sp] > t_best_f) continue;
      int32_t ch = stack_node[sp];
      if (ch < 0) {
        intersect_bnd_pack_entering(
            bnd_packs_[-(ch + 1)], ray, t_min, t_best, best_tet, exclude_tet, t_best_f);
      } else {
        cur = ch;
        popped = true;
        break;
      }
    }
    if (!popped) break;
  }

  if (best_tet >= 0) {
    out_t = t_best;
    out_tet = best_tet;
    return true;
  }
  return false;
}

int32_t TetMesh::track_segments_direct(
    const double r0[3],
    const double r1[3],
    bool normalize,
    int32_t* out_tets,
    double* out_lengths,
    int32_t max_out) const {
  if (planes_.empty()) return 0;

  double dx = r1[0] - r0[0];
  double dy = r1[1] - r0[1];
  double dz = r1[2] - r0[2];
  double L = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (L <= 0.0) return 0;

  double inv_L = 1.0 / L;
  double dir[3] = {dx * inv_L, dy * inv_L, dz * inv_L};

  // Fast global AABB early-out (~2 ns when track is outside mesh)
  const double pad = std::max(1e-6 * diag_scale_, 1e-9);
  double t_box_min = 0.0, t_box_max = L;
  for (int a = 0; a < 3; ++a) {
    double lo = bbox_min_[a] - pad, hi = bbox_max_[a] + pad;
    if (std::abs(dir[a]) < 1e-30) {
      if (r0[a] < lo || r0[a] > hi) return 0;
    } else {
      double inv = 1.0 / dir[a];
      double t0 = (lo - r0[a]) * inv;
      double t1 = (hi - r0[a]) * inv;
      if (t0 > t1) std::swap(t0, t1);
      if (t0 > t_box_min) t_box_min = t0;
      if (t1 < t_box_max) t_box_max = t1;
      if (t_box_min > t_box_max) return 0;
    }
  }

  const double eps_len = std::max(1e-12 * L, 1e-13 * diag_scale_);
  const double nudge = std::max(1e-9 * diag_scale_, 1e-11);
  const double out_scale = normalize ? inv_L : 1.0;

  int32_t out_n = 0;
  int32_t last_oid = -1;
  auto emit = [&](int32_t m_tet, double seg) {
    int32_t oid = topo_[m_tet].orig_id;
    double val = seg * out_scale;
    if (out_n > 0 && last_oid == oid) {
      if (out_lengths && out_n <= max_out) out_lengths[out_n - 1] += val;
    } else {
      if (out_tets && out_lengths && out_n < max_out) {
        out_tets[out_n] = oid;
        out_lengths[out_n] = val;
      }
      last_oid = oid;
      ++out_n;
    }
  };

#if defined(__AVX2__)
  const __m256d vox = _mm256_set1_pd(r0[0]), voy = _mm256_set1_pd(r0[1]), voz = _mm256_set1_pd(r0[2]);
  const __m256d vux = _mm256_set1_pd(dir[0]), vuy = _mm256_set1_pd(dir[1]), vuz = _mm256_set1_pd(dir[2]);
  const __m256d veps = _mm256_set1_pd(1e-15);
  const __m256d vinf = _mm256_set1_pd(INF_D);
#endif

  double t = 0.0;
  int32_t tet = find_element_morton(r0, dir);
  int32_t prev_tet = -1;
  int32_t last_exited_bnd_tet = -1;
  int zero_steps = 0;
  const int max_steps = static_cast<int>(planes_.size()) * 2 + 64;

  for (int step = 0; step < max_steps && t < L - eps_len; ++step) {
    if (tet < 0) {
      double t_enter = 0.0;
      int32_t enter_tet = -1;
      double t_search_min = std::max(0.0, t - 1e-10 * diag_scale_);
      if (!find_boundary_entry(r0, dir, t_search_min, L, last_exited_bnd_tet, t_enter, enter_tet)) {
        break;
      }
      if (t_enter >= L - eps_len) break;
      t = std::max(t, t_enter);
      tet = enter_tet;
      prev_tet = -1;
      last_exited_bnd_tet = -1;
      zero_steps = 0;
    }

    const TetPlanes& tp = planes_[tet];
    double t_exit = INF_D;
    int exit_f = -1;

    // Pure-AVX2 branchless 4-plane convex exit solver (zero stack spills, 1 vdivpd!)
#if defined(__AVX2__)
    __m256d nx = _mm256_load_pd(tp.nx);
    __m256d ny = _mm256_load_pd(tp.ny);
    __m256d nz = _mm256_load_pd(tp.nz);
    __m256d dv = _mm256_load_pd(tp.d);
    __m256d den = _mm256_fmadd_pd(nx, vux, _mm256_fmadd_pd(ny, vuy, _mm256_mul_pd(nz, vuz)));
    __m256d dot0 = _mm256_fmadd_pd(nx, vox, _mm256_fmadd_pd(ny, voy, _mm256_mul_pd(nz, voz)));
    __m256d num = _mm256_sub_pd(dv, dot0);
    __m256d pos = _mm256_cmp_pd(den, veps, _CMP_GT_OQ);
    __m256d tf = _mm256_blendv_pd(vinf, _mm256_div_pd(num, den), pos);
    __m256d sw1 = _mm256_permute_pd(tf, 0x5);
    __m256d m1 = _mm256_min_pd(tf, sw1);
    __m256d sw2 = _mm256_permute2f128_pd(m1, m1, 1);
    __m256d m2 = _mm256_min_pd(m1, sw2);
    t_exit = _mm256_cvtsd_f64(m2);
    if (t_exit < INF_D) {
      int eq_mask = _mm256_movemask_pd(_mm256_cmp_pd(tf, m2, _CMP_EQ_OQ));
      exit_f = eq_mask ? __builtin_ctz(eq_mask) : -1;
    }
#else
    for (int f = 0; f < 4; ++f) {
      double den = tp.nx[f] * dir[0] + tp.ny[f] * dir[1] + tp.nz[f] * dir[2];
      if (den > 1e-15) {
        double tf = (tp.d[f] - (tp.nx[f] * r0[0] + tp.ny[f] * r0[1] + tp.nz[f] * r0[2])) / den;
        if (tf < t_exit) { t_exit = tf; exit_f = f; }
      }
    }
#endif

    if (exit_f < 0) {
      double t_nudge = t + nudge;
      if (t_nudge >= L) break;
      double pt[3] = {r0[0] + t_nudge * dir[0], r0[1] + t_nudge * dir[1], r0[2] + t_nudge * dir[2]};
      t = t_nudge;
      tet = find_element_bvh_morton(pt, dir);
      continue;
    }

    int32_t nxt = topo_[tet].nbr[exit_f];
#if defined(__SSE__)
    if (nxt >= 0) {
      _mm_prefetch(reinterpret_cast<const char*>(&planes_[nxt]), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(&planes_[nxt]) + 64, _MM_HINT_T0);
    }
#endif

    if (t_exit < t) t_exit = t;
    double t_next = (t_exit < L) ? t_exit : L;
    double seg = t_next - t;

    if (seg > eps_len) {
      emit(tet, seg);
      zero_steps = 0;
    } else {
      ++zero_steps;
    }

    t = t_next;
    if (t >= L - eps_len) {
      tl_hint.uid = mesh_uid_;
      tl_hint.tet = tet;
      break;
    }

    if (zero_steps >= 6 || (seg <= eps_len && nxt == prev_tet)) {
      double t_nudge = t + nudge;
      if (t_nudge >= L - eps_len) break;
      double pt[3] = {r0[0] + t_nudge * dir[0], r0[1] + t_nudge * dir[1], r0[2] + t_nudge * dir[2]};
      int32_t reloc = find_element_bvh_morton(pt, dir);
      if (reloc >= 0) emit(reloc, nudge);
      t = t_nudge;
      prev_tet = tet;
      tet = reloc;
      zero_steps = 0;
      continue;
    }

    if (nxt < 0) last_exited_bnd_tet = tet;
    prev_tet = tet;
    tet = nxt;
  }
  return out_n;
}

void TetMesh::track_segments(
    const double r0[3],
    const double r1[3],
    std::vector<int32_t>& out_tets,
    std::vector<double>& out_lengths) const {
  constexpr int32_t CAP = 256;
  int32_t st[CAP];
  double sl[CAP];
  int32_t n = track_segments_direct(r0, r1, false, st, sl, CAP);
  out_tets.resize(static_cast<size_t>(n));
  out_lengths.resize(static_cast<size_t>(n));
  if (n <= 0) return;
  if (n <= CAP) {
    std::memcpy(out_tets.data(), st, static_cast<size_t>(n) * sizeof(int32_t));
    std::memcpy(out_lengths.data(), sl, static_cast<size_t>(n) * sizeof(double));
  } else {
    track_segments_direct(r0, r1, false, out_tets.data(), out_lengths.data(), n);
  }
}

//==============================================================================
// Geometry Accessors (O(1) Direct Lookup by Original User Element ID)
//==============================================================================

void TetMesh::centroid(int32_t tet_idx, double out[3]) const {
  const TetGeom& tg = geom_[tet_idx];
  out[0] = out[1] = out[2] = 0.0;
  for (int k = 0; k < 4; ++k) {
    const double* p = &vertices_[3 * tg.v[k]];
    out[0] += p[0]; out[1] += p[1]; out[2] += p[2];
  }
  out[0] *= 0.25; out[1] *= 0.25; out[2] *= 0.25;
}

void TetMesh::vertex(int32_t vert_idx, double out[3]) const {
  out[0] = vertices_[3 * vert_idx + 0];
  out[1] = vertices_[3 * vert_idx + 1];
  out[2] = vertices_[3 * vert_idx + 2];
}

void TetMesh::connectivity(int32_t tet_idx, int32_t out[4]) const {
  const TetGeom& tg = geom_[tet_idx];
  out[0] = tg.v[0]; out[1] = tg.v[1]; out[2] = tg.v[2]; out[3] = tg.v[3];
}

void TetMesh::bbox(double min_out[3], double max_out[3]) const {
  for (int a = 0; a < 3; ++a) {
    min_out[a] = bbox_min_[a];
    max_out[a] = bbox_max_[a];
  }
}

//==============================================================================
// Pure-C++ File I/O: .amsh, Legacy .vtk (ASCII/Binary), Pure-HDF5 .h5m
//==============================================================================

bool TetMesh::save_amsh(const std::string& filename) const {
  if (num_vertices() < 4 || num_tets() < 1) return false;
  std::ofstream out(filename, std::ios::binary);
  if (!out) return false;
  const char magic[8] = {'A', 'E', 'T', 'H', 'M', 'S', 'H', '1'};
  uint32_t nv = static_cast<uint32_t>(num_vertices());
  uint32_t nt = static_cast<uint32_t>(num_tets());
  out.write(magic, 8);
  detail::write_u32_le(out, nv);
  detail::write_u32_le(out, nt);
  if (!out) return false;
  if (!detail::write_f64_le_array(out, vertices_.data(), vertices_.size())) return false;
  std::vector<int32_t> conn(static_cast<size_t>(nt) * 4);
  for (uint32_t i = 0; i < nt; ++i) {
    conn[4 * i + 0] = geom_[i].v[0];
    conn[4 * i + 1] = geom_[i].v[1];
    conn[4 * i + 2] = geom_[i].v[2];
    conn[4 * i + 3] = geom_[i].v[3];
  }
  if (!detail::write_i32_le_array(out, conn.data(), conn.size())) return false;
  return out.good();
}

bool TetMesh::write_vtk(
    const std::string& filename,
    const std::vector<std::pair<std::string, std::vector<double>>>& cell_data) const {
  std::ofstream out(filename);
  if (!out) return false;
  const int32_t nv = num_vertices();
  const int32_t nt = num_tets();
  out << "# vtk DataFile Version 3.0\n";
  out << "AetherMC Unstructured Tetrahedral Mesh\n";
  out << "ASCII\n";
  out << "DATASET UNSTRUCTURED_GRID\n";
  out << "POINTS " << nv << " double\n";
  out.precision(12);
  for (int32_t i = 0; i < nv; ++i) {
    out << vertices_[3 * i + 0] << ' ' << vertices_[3 * i + 1] << ' ' << vertices_[3 * i + 2] << '\n';
  }
  out << "CELLS " << nt << ' ' << (static_cast<int64_t>(nt) * 5) << '\n';
  for (int32_t i = 0; i < nt; ++i) {
    const TetGeom& tg = geom_[i];
    out << "4 " << tg.v[0] << ' ' << tg.v[1] << ' ' << tg.v[2] << ' ' << tg.v[3] << '\n';
  }
  out << "CELL_TYPES " << nt << '\n';
  for (int32_t i = 0; i < nt; ++i) out << "10\n";

  if (!cell_data.empty()) {
    out << "CELL_DATA " << nt << '\n';
    for (const auto& kv : cell_data) {
      if (static_cast<int32_t>(kv.second.size()) != nt) continue;
      std::string safe_name = kv.first;
      for (char& c : safe_name) {
        if (c == ' ' || c == '\t') c = '_';
      }
      out << "SCALARS " << safe_name << " double 1\n";
      out << "LOOKUP_TABLE default\n";
      for (int32_t i = 0; i < nt; ++i) out << kv.second[i] << '\n';
    }
  }
  return out.good();
}

namespace {

bool load_amsh_raw(const std::string& filename, std::vector<double>& verts, std::vector<int32_t>& tets) {
  std::ifstream in(filename, std::ios::binary);
  if (!in) return false;

  uint64_t file_size = 0;
  if (!detail::stream_file_size(in, file_size) || file_size < 16) return false;

  char magic[8];
  in.read(magic, 8);
  if (!in || std::memcmp(magic, "AETHMSH1", 8) != 0) return false;

  uint32_t nv = 0, nt = 0;
  if (!detail::read_u32_le(in, nv) || !detail::read_u32_le(in, nt)) return false;

  constexpr uint32_t MAX_VERTS = static_cast<uint32_t>((std::numeric_limits<int32_t>::max)() / 3);
  constexpr uint32_t MAX_TETS = static_cast<uint32_t>((std::numeric_limits<int32_t>::max)() / 4);
  if (nv < 4 || nt < 1 || nv > MAX_VERTS || nt > MAX_TETS) return false;

  uint64_t v_bytes = 0, t_bytes = 0, expected = 16;
  if (!detail::checked_mul_u64(nv, 24, v_bytes) ||
      !detail::checked_mul_u64(nt, 16, t_bytes) ||
      !detail::checked_add_u64(expected, v_bytes, expected) ||
      !detail::checked_add_u64(expected, t_bytes, expected) ||
      expected != file_size) {
    return false;
  }

  verts.resize(static_cast<size_t>(nv) * 3);
  tets.resize(static_cast<size_t>(nt) * 4);
  if (!detail::read_f64_le_array(in, verts.data(), verts.size()) ||
      !detail::read_i32_le_array(in, tets.data(), tets.size())) {
    verts.clear();
    tets.clear();
    return false;
  }
  return true;
}

bool load_vtk_raw(const std::string& filename, std::vector<double>& verts, std::vector<int32_t>& tets) {
  std::ifstream in(filename, std::ios::binary);
  if (!in) return false;

  std::string line;
  if (!std::getline(in, line)) return false; // header
  if (!std::getline(in, line)) return false; // title
  if (!std::getline(in, line)) return false; // ASCII or BINARY
  bool is_binary = (to_lower_ascii(line).find("binary") != std::string::npos);

  int32_t n_pts = 0;
  std::vector<int32_t> raw_cells;
  std::vector<int32_t> cell_offsets;
  std::vector<int32_t> cell_types;
  int32_t n_cells = 0;

  while (std::getline(in, line)) {
    std::istringstream iss(line);
    std::string kw;
    iss >> kw;
    std::string kwl = to_lower_ascii(kw);

    if (kwl == "points") {
      std::string dtype;
      iss >> n_pts >> dtype;
      std::string dtl = to_lower_ascii(dtype);
      verts.resize(static_cast<size_t>(n_pts) * 3);
      if (!is_binary) {
        for (size_t i = 0; i < verts.size(); ++i) in >> verts[i];
      } else if (dtl == "float") {
        std::vector<uint32_t> buf(verts.size());
        in.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(uint32_t));
        for (size_t i = 0; i < verts.size(); ++i) {
          uint32_t w = bswap32(buf[i]);
          float f;
          std::memcpy(&f, &w, sizeof(float));
          verts[i] = static_cast<double>(f);
        }
      } else {
        std::vector<uint64_t> buf(verts.size());
        in.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(uint64_t));
        for (size_t i = 0; i < verts.size(); ++i) {
          uint64_t w = bswap64(buf[i]);
          double d;
          std::memcpy(&d, &w, sizeof(double));
          verts[i] = d;
        }
      }
    } else if (kwl == "cells") {
      int64_t total_size = 0;
      iss >> n_cells >> total_size;
      // Check if VTK 5.1 OFFSETS / CONNECTIVITY follows
      std::streampos pos = in.tellg();
      std::string peek_line;
      if (std::getline(in, peek_line) && to_lower_ascii(peek_line).find("offsets") != std::string::npos) {
        cell_offsets.resize(static_cast<size_t>(n_cells));
        if (!is_binary) {
          for (int32_t i = 0; i < n_cells; ++i) in >> cell_offsets[i];
        } else {
          // Skip VTK 5.1 binary fallback (rare)
          return false;
        }
        while (std::getline(in, peek_line)) {
          if (to_lower_ascii(peek_line).find("connectivity") != std::string::npos) break;
        }
        raw_cells.resize(static_cast<size_t>(total_size));
        for (int64_t i = 0; i < total_size; ++i) in >> raw_cells[i];
      } else {
        in.seekg(pos);
        raw_cells.resize(static_cast<size_t>(total_size));
        if (!is_binary) {
          for (int64_t i = 0; i < total_size; ++i) in >> raw_cells[i];
        } else {
          std::vector<uint32_t> buf(static_cast<size_t>(total_size));
          in.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(uint32_t));
          for (size_t i = 0; i < buf.size(); ++i) raw_cells[i] = static_cast<int32_t>(bswap32(buf[i]));
        }
      }
    } else if (kwl == "cell_types") {
      int32_t nc = 0;
      iss >> nc;
      cell_types.resize(static_cast<size_t>(nc));
      if (!is_binary) {
        for (int32_t i = 0; i < nc; ++i) in >> cell_types[i];
      } else {
        std::vector<uint32_t> buf(static_cast<size_t>(nc));
        in.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(uint32_t));
        for (size_t i = 0; i < buf.size(); ++i) cell_types[i] = static_cast<int32_t>(bswap32(buf[i]));
      }
      break;
    }
  }

  if (verts.empty() || raw_cells.empty()) return false;
  tets.clear();

  if (!cell_offsets.empty()) {
    int32_t n_elems = static_cast<int32_t>(cell_offsets.size()) - 1;
    for (int32_t c = 0; c < n_elems; ++c) {
      int32_t o0 = cell_offsets[c], o1 = cell_offsets[c + 1];
      bool is_tet = (o1 - o0 == 4) && (cell_types.empty() || cell_types[c] == 10);
      if (is_tet) {
        for (int k = 0; k < 4; ++k) tets.push_back(raw_cells[o0 + k]);
      }
    }
  } else {
    size_t idx = 0;
    for (int32_t c = 0; c < n_cells && idx < raw_cells.size(); ++c) {
      int32_t k = raw_cells[idx++];
      if (idx + static_cast<size_t>(k) > raw_cells.size()) break;
      bool is_tet = (k == 4) && (cell_types.empty() || cell_types[c] == 10);
      if (is_tet) {
        for (int j = 0; j < 4; ++j) tets.push_back(raw_cells[idx + j]);
      }
      idx += static_cast<size_t>(k);
    }
  }
  return !tets.empty();
}

#ifdef AETHERMC_HAS_HDF5
bool load_h5m_tet4_raw(const std::string& filename, std::vector<double>& verts, std::vector<int32_t>& tets) {
  hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file < 0) return false;

  // Read /tstt/nodes/coordinates and its start_id attribute
  hid_t d_coords = H5Dopen2(file, "/tstt/nodes/coordinates", H5P_DEFAULT);
  if (d_coords < 0) { H5Fclose(file); return false; }

  uint64_t node_start_id = 1;
  if (H5Aexists(d_coords, "start_id") > 0) {
    hid_t attr = H5Aopen(d_coords, "start_id", H5P_DEFAULT);
    H5Aread(attr, H5T_NATIVE_UINT64, &node_start_id);
    H5Aclose(attr);
  }
  hid_t sp_c = H5Dget_space(d_coords);
  int nd_c = H5Sget_simple_extent_ndims(sp_c);
  hsize_t dims_c[2] = {0, 0};
  if (nd_c == 2) H5Sget_simple_extent_dims(sp_c, dims_c, nullptr);
  H5Sclose(sp_c);
  constexpr hsize_t MAX_VERTS_H5 = static_cast<hsize_t>((std::numeric_limits<int32_t>::max)() / 3);
  if (nd_c != 2 || dims_c[1] != 3 || dims_c[0] < 4 || dims_c[0] > MAX_VERTS_H5) {
    H5Dclose(d_coords);
    H5Fclose(file);
    return false;
  }
  verts.resize(static_cast<size_t>(dims_c[0]) * 3);
  herr_t r_c = H5Dread(d_coords, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, verts.data());
  H5Dclose(d_coords);
  if (r_c < 0) {
    H5Fclose(file);
    return false;
  }

  // Locate Tet4 connectivity dataset (/tstt/elements/Tet4/connectivity or any 4-col element group)
  const char* tet_paths[] = {"/tstt/elements/Tet4/connectivity", "/tstt/elements/Tet/connectivity"};
  hid_t d_conn = -1;
  for (const char* p : tet_paths) {
    if (H5Lexists(file, p, H5P_DEFAULT) > 0) {
      d_conn = H5Dopen2(file, p, H5P_DEFAULT);
      if (d_conn >= 0) break;
    }
  }
  if (d_conn < 0 && H5Lexists(file, "/tstt/elements", H5P_DEFAULT) > 0) {
    hid_t grp = H5Gopen2(file, "/tstt/elements", H5P_DEFAULT);
    if (grp >= 0) {
      hsize_t n_obj = 0;
      H5Gget_num_objs(grp, &n_obj);
      for (hsize_t i = 0; i < n_obj; ++i) {
        char name[256] = {};
        H5Gget_objname_by_idx(grp, i, name, sizeof(name));
        std::string cpath = std::string("/tstt/elements/") + name + "/connectivity";
        if (H5Lexists(file, cpath.c_str(), H5P_DEFAULT) > 0) {
          hid_t cand = H5Dopen2(file, cpath.c_str(), H5P_DEFAULT);
          if (cand >= 0) {
            hid_t sp = H5Dget_space(cand);
            hsize_t dims[2] = {0, 0};
            int nd = H5Sget_simple_extent_ndims(sp);
            if (nd == 2) H5Sget_simple_extent_dims(sp, dims, nullptr);
            H5Sclose(sp);
            if (nd == 2 && dims[1] == 4 && dims[0] > 0) {
              d_conn = cand;
              break;
            }
            H5Dclose(cand);
          }
        }
      }
      H5Gclose(grp);
    }
  }
  if (d_conn < 0) { H5Fclose(file); return false; }

  hid_t sp_t = H5Dget_space(d_conn);
  int nd_t = H5Sget_simple_extent_ndims(sp_t);
  hsize_t dims_t[2] = {0, 0};
  if (nd_t == 2) H5Sget_simple_extent_dims(sp_t, dims_t, nullptr);
  H5Sclose(sp_t);
  constexpr hsize_t MAX_TETS_H5 = static_cast<hsize_t>((std::numeric_limits<int32_t>::max)() / 4);
  if (nd_t != 2 || dims_t[1] != 4 || dims_t[0] == 0 || dims_t[0] > MAX_TETS_H5) {
    H5Dclose(d_conn);
    H5Fclose(file);
    return false;
  }

  std::vector<uint64_t> conn64(static_cast<size_t>(dims_t[0]) * 4);
  herr_t r_t = H5Dread(d_conn, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, conn64.data());
  H5Dclose(d_conn);
  H5Fclose(file);
  if (r_t < 0) return false;

  tets.resize(conn64.size());
  for (size_t i = 0; i < conn64.size(); ++i) {
    if (conn64[i] < node_start_id) {
      verts.clear();
      tets.clear();
      return false;
    }
    uint64_t idx = conn64[i] - node_start_id;
    if (idx >= static_cast<uint64_t>(dims_c[0])) {
      verts.clear();
      tets.clear();
      return false;
    }
    tets[i] = static_cast<int32_t>(idx);
  }
  return true;
}
#endif

} // namespace

bool TetMesh::load_file(const std::string& filename, double length_multiplier) {
  std::string low = to_lower_ascii(filename);
  std::vector<double> verts;
  std::vector<int32_t> tets;
  bool ok = false;

  if (low.size() >= 5 && low.substr(low.size() - 5) == ".amsh") {
    ok = load_amsh_raw(filename, verts, tets);
  } else if (low.size() >= 4 && low.substr(low.size() - 4) == ".vtk") {
    ok = load_vtk_raw(filename, verts, tets);
  } else if (low.size() >= 4 && (low.substr(low.size() - 4) == ".h5m" || low.substr(low.size() - 3) == ".h5")) {
#ifdef AETHERMC_HAS_HDF5
    ok = load_h5m_tet4_raw(filename, verts, tets);
#else
    return false;
#endif
  } else {
    // Fallback: try magic bytes (.amsh -> .vtk -> .h5m)
    ok = load_amsh_raw(filename, verts, tets) || load_vtk_raw(filename, verts, tets);
#ifdef AETHERMC_HAS_HDF5
    if (!ok) ok = load_h5m_tet4_raw(filename, verts, tets);
#endif
  }

  if (!ok || verts.empty() || tets.empty()) return false;
  return build(
      static_cast<int32_t>(verts.size() / 3),
      verts.data(),
      static_cast<int32_t>(tets.size() / 4),
      tets.data(),
      length_multiplier);
}

} // namespace aethermc
