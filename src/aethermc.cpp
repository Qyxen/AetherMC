#include "aethermc/aethermc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <numeric>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace aethermc {

namespace {

constexpr double INF_D = std::numeric_limits<double>::infinity();
constexpr float INF_F = std::numeric_limits<float>::infinity();
constexpr int32_t EMPTY_CHILD = std::numeric_limits<int32_t>::min();

inline float conserv_min_f32(double v, double pad) {
  double vp = v - pad;
  float f = static_cast<float>(vp);
  if (static_cast<double>(f) > vp) f = std::nextafter(f, -INF_F);
  for (int i = 0; i < 4; ++i) f = std::nextafter(f, -INF_F);
  return f;
}

inline float conserv_max_f32(double v, double pad) {
  double vp = v + pad;
  float f = static_cast<float>(vp);
  if (static_cast<double>(f) < vp) f = std::nextafter(f, INF_F);
  for (int i = 0; i < 4; ++i) f = std::nextafter(f, INF_F);
  return f;
}

struct AABB64 {
  double min[3] = {INF_D, INF_D, INF_D};
  double max[3] = {-INF_D, -INF_D, -INF_D};

  inline void expand(const double p[3]) {
    min[0] = std::min(min[0], p[0]);
    min[1] = std::min(min[1], p[1]);
    min[2] = std::min(min[2], p[2]);
    max[0] = std::max(max[0], p[0]);
    max[1] = std::max(max[1], p[1]);
    max[2] = std::max(max[2], p[2]);
  }

  inline void expand(const AABB64& b) {
    min[0] = std::min(min[0], b.min[0]);
    min[1] = std::min(min[1], b.min[1]);
    min[2] = std::min(min[2], b.min[2]);
    max[0] = std::max(max[0], b.max[0]);
    max[1] = std::max(max[1], b.max[1]);
    max[2] = std::max(max[2], b.max[2]);
  }

  inline double half_area() const {
    double dx = std::max(0.0, max[0] - min[0]);
    double dy = std::max(0.0, max[1] - min[1]);
    double dz = std::max(0.0, max[2] - min[2]);
    return dx * dy + dy * dz + dz * dx;
  }

  inline double diag() const {
    double dx = std::max(0.0, max[0] - min[0]);
    double dy = std::max(0.0, max[1] - min[1]);
    double dz = std::max(0.0, max[2] - min[2]);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }
};

struct RayPrecomp {
  double ox_p, oy_p, oz_p;
  double sx, sy, sz;
  int kx, ky, kz;
  float ox_f, oy_f, oz_f;
  float inv_dx_f, inv_dy_f, inv_dz_f;

  inline void init(const double org[3], const double dir[3]) {
    double ax = std::abs(dir[0]);
    double ay = std::abs(dir[1]);
    double az = std::abs(dir[2]);
    if (ax >= ay && ax >= az) kz = 0;
    else if (ay >= az) kz = 1;
    else kz = 2;

    kx = (kz + 1) % 3;
    ky = (kz + 2) % 3;
    if (dir[kz] < 0.0) std::swap(kx, ky);

    sz = 1.0 / dir[kz];
    sx = dir[kx] * sz;
    sy = dir[ky] * sz;
    ox_p = org[kx];
    oy_p = org[ky];
    oz_p = org[kz];

    ox_f = static_cast<float>(org[0]);
    oy_f = static_cast<float>(org[1]);
    oz_f = static_cast<float>(org[2]);
    auto safe_inv = [](double d) -> float {
      if (std::abs(d) < 1e-30) return d < 0.0 ? -1e30f : 1e30f;
      return static_cast<float>(1.0 / d);
    };
    inv_dx_f = safe_inv(dir[0]);
    inv_dy_f = safe_inv(dir[1]);
    inv_dz_f = safe_inv(dir[2]);
  }
};

// =============================================================================
// Binned SAH Binary BVH -> Greedy Surface-Area Collapse to BVH8
// =============================================================================
struct BinBVHNode {
  AABB64 bbox;
  int32_t left = -1;
  int32_t right = -1;
  int32_t first = 0;
  int32_t count = 0;
  inline bool is_leaf() const { return count > 0; }
};

struct TriBuildInfo {
  AABB64 bbox;
  double centroid[3];
  int32_t orig_idx;
};

static int32_t build_binary_bvh_recursive(
    std::vector<BinBVHNode>& nodes,
    std::vector<TriBuildInfo>& infos,
    int32_t first,
    int32_t count) {
  int32_t node_idx = static_cast<int32_t>(nodes.size());
  nodes.emplace_back();

  AABB64 bbox;
  AABB64 cent_bbox;
  for (int32_t i = first; i < first + count; ++i) {
    bbox.expand(infos[i].bbox);
    cent_bbox.expand(infos[i].centroid);
  }
  nodes[node_idx].bbox = bbox;

  if (count <= 8) {
    nodes[node_idx].first = first;
    nodes[node_idx].count = count;
    return node_idx;
  }

  constexpr int NBINS = 16;
  double best_cost = INF_D;
  int best_axis = -1;
  int best_split = -1;
  double parent_area = bbox.half_area();

  if (parent_area > 0.0) {
    for (int axis = 0; axis < 3; ++axis) {
      double cmin = cent_bbox.min[axis];
      double cmax = cent_bbox.max[axis];
      double extent = cmax - cmin;
      if (extent <= 1e-15) continue;

      AABB64 bin_bbox[NBINS];
      int bin_count[NBINS] = {0};
      double scale = static_cast<double>(NBINS) / extent;

      for (int32_t i = first; i < first + count; ++i) {
        int b = static_cast<int>((infos[i].centroid[axis] - cmin) * scale);
        b = std::clamp(b, 0, NBINS - 1);
        bin_count[b]++;
        bin_bbox[b].expand(infos[i].bbox);
      }

      double left_area[NBINS - 1];
      int left_cnt[NBINS - 1];
      AABB64 cur_box;
      int cur_cnt = 0;
      for (int b = 0; b < NBINS - 1; ++b) {
        cur_cnt += bin_count[b];
        if (bin_count[b] > 0) cur_box.expand(bin_bbox[b]);
        left_cnt[b] = cur_cnt;
        left_area[b] = cur_box.half_area();
      }

      cur_box = AABB64{};
      cur_cnt = 0;
      for (int b = NBINS - 1; b > 0; --b) {
        cur_cnt += bin_count[b];
        if (bin_count[b] > 0) cur_box.expand(bin_bbox[b]);
        int lc = left_cnt[b - 1];
        int rc = cur_cnt;
        if (lc == 0 || rc == 0) continue;
        double cost = left_area[b - 1] * ((lc + 7) / 8) +
                      cur_box.half_area() * ((rc + 7) / 8);
        if (cost < best_cost) {
          best_cost = cost;
          best_axis = axis;
          best_split = b;
        }
      }
    }
  }

  int32_t mid = first + count / 2;
  if (best_axis >= 0) {
    double cmin = cent_bbox.min[best_axis];
    double extent = cent_bbox.max[best_axis] - cmin;
    double scale = static_cast<double>(NBINS) / extent;
    auto it = std::partition(
        infos.begin() + first,
        infos.begin() + first + count,
        [best_axis, cmin, scale, best_split](const TriBuildInfo& t) {
          int b = static_cast<int>((t.centroid[best_axis] - cmin) * scale);
          b = std::clamp(b, 0, NBINS - 1);
          return b < best_split;
        });
    mid = static_cast<int32_t>(it - infos.begin());
    if (mid == first || mid == first + count) mid = first + count / 2;
  } else {
    int axis = 0;
    double ex0 = cent_bbox.max[0] - cent_bbox.min[0];
    double ex1 = cent_bbox.max[1] - cent_bbox.min[1];
    double ex2 = cent_bbox.max[2] - cent_bbox.min[2];
    if (ex1 > ex0 && ex1 >= ex2) axis = 1;
    else if (ex2 > ex0 && ex2 > ex1) axis = 2;
    std::nth_element(
        infos.begin() + first,
        infos.begin() + mid,
        infos.begin() + first + count,
        [axis](const TriBuildInfo& a, const TriBuildInfo& b) {
          return a.centroid[axis] < b.centroid[axis];
        });
  }

  int32_t left_idx = build_binary_bvh_recursive(nodes, infos, first, mid - first);
  int32_t right_idx = build_binary_bvh_recursive(nodes, infos, mid, first + count - mid);
  nodes[node_idx].left = left_idx;
  nodes[node_idx].right = right_idx;
  nodes[node_idx].count = 0;
  return node_idx;
}

template <typename PackBuilderFn>
static int32_t collapse_to_bvh8(
    const std::vector<BinBVHNode>& bin_nodes,
    int32_t bin_root,
    std::vector<BVH8Node>& out_nodes,
    double aabb_pad,
    PackBuilderFn&& emit_leaf_pack) {
  int32_t my_idx = static_cast<int32_t>(out_nodes.size());
  out_nodes.emplace_back();

  std::vector<int32_t> children;
  children.reserve(8);
  if (bin_nodes[bin_root].is_leaf()) {
    children.push_back(bin_root);
  } else {
    children.push_back(bin_nodes[bin_root].left);
    children.push_back(bin_nodes[bin_root].right);
    while (children.size() < 8) {
      int best_pos = -1;
      double best_area = -1.0;
      for (size_t i = 0; i < children.size(); ++i) {
        const auto& cn = bin_nodes[children[i]];
        if (!cn.is_leaf()) {
          double area = cn.bbox.half_area();
          if (area > best_area) {
            best_area = area;
            best_pos = static_cast<int>(i);
          }
        }
      }
      if (best_pos < 0) break;
      int32_t exp_node = children[best_pos];
      children[best_pos] = bin_nodes[exp_node].left;
      children.push_back(bin_nodes[exp_node].right);
    }
  }

  BVH8Node tmp{};
  for (int k = 0; k < 8; ++k) {
    tmp.min_x[k] = INF_F; tmp.max_x[k] = -INF_F;
    tmp.min_y[k] = INF_F; tmp.max_y[k] = -INF_F;
    tmp.min_z[k] = INF_F; tmp.max_z[k] = -INF_F;
    tmp.child[k] = EMPTY_CHILD;
    tmp.pad[k] = 0;
  }

  for (size_t k = 0; k < children.size(); ++k) {
    const auto& cn = bin_nodes[children[k]];
    double pad_x = std::max(aabb_pad, 1e-6 * (std::abs(cn.bbox.min[0]) + std::abs(cn.bbox.max[0])));
    double pad_y = std::max(aabb_pad, 1e-6 * (std::abs(cn.bbox.min[1]) + std::abs(cn.bbox.max[1])));
    double pad_z = std::max(aabb_pad, 1e-6 * (std::abs(cn.bbox.min[2]) + std::abs(cn.bbox.max[2])));
    tmp.min_x[k] = conserv_min_f32(cn.bbox.min[0], pad_x);
    tmp.max_x[k] = conserv_max_f32(cn.bbox.max[0], pad_x);
    tmp.min_y[k] = conserv_min_f32(cn.bbox.min[1], pad_y);
    tmp.max_y[k] = conserv_max_f32(cn.bbox.max[1], pad_y);
    tmp.min_z[k] = conserv_min_f32(cn.bbox.min[2], pad_z);
    tmp.max_z[k] = conserv_max_f32(cn.bbox.max[2], pad_z);

    if (cn.is_leaf()) {
      int32_t local_pack_idx = emit_leaf_pack(cn.first, cn.count);
      tmp.child[k] = -(local_pack_idx + 1);
    } else {
      int32_t child_node = collapse_to_bvh8(
          bin_nodes, children[k], out_nodes, aabb_pad, emit_leaf_pack);
      tmp.child[k] = child_node;
    }
  }

  out_nodes[my_idx] = tmp;
  return my_idx;
}

static inline double point_tri_dist2(
    const double p[3], const double a[3], const double b[3], const double c[3]) {
  double abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
  double acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
  double apx = p[0] - a[0], apy = p[1] - a[1], apz = p[2] - a[2];

  double d1 = abx * apx + aby * apy + abz * apz;
  double d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0.0 && d2 <= 0.0) return apx * apx + apy * apy + apz * apz;

  double bpx = p[0] - b[0], bpy = p[1] - b[1], bpz = p[2] - b[2];
  double d3 = abx * bpx + aby * bpy + abz * bpz;
  double d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0.0 && d4 <= d3) return bpx * bpx + bpy * bpy + bpz * bpz;

  double vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    double v = d1 / (d1 - d3);
    double dx = apx - v * abx, dy = apy - v * aby, dz = apz - v * abz;
    return dx * dx + dy * dy + dz * dz;
  }

  double cpx = p[0] - c[0], cpy = p[1] - c[1], cpz = p[2] - c[2];
  double d5 = abx * cpx + aby * cpy + abz * cpz;
  double d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0.0 && d5 <= d6) return cpx * cpx + cpy * cpy + cpz * cpz;

  double vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    double w = d2 / (d2 - d6);
    double dx = apx - w * acx, dy = apy - w * acy, dz = apz - w * acz;
    return dx * dx + dy * dy + dz * dz;
  }

  double va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
    double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    double dx = bpx - w * (c[0] - b[0]), dy = bpy - w * (c[1] - b[1]), dz = bpz - w * (c[2] - b[2]);
    return dx * dx + dy * dy + dz * dz;
  }

  double denom = 1.0 / (va + vb + vc);
  double v = vb * denom, w = vc * denom;
  double dx = apx - v * abx - w * acx;
  double dy = apy - v * aby - w * acy;
  double dz = apz - v * abz - w * acz;
  return dx * dx + dy * dy + dz * dz;
}

static inline uint32_t intersect_bvh8_node(
    const BVH8Node& node,
    const RayPrecomp& ray,
    float t_best_f,
    float tnear_out[8]) {
#if defined(__AVX2__)
  const __m256 vox = _mm256_set1_ps(ray.ox_f);
  const __m256 voy = _mm256_set1_ps(ray.oy_f);
  const __m256 voz = _mm256_set1_ps(ray.oz_f);
  const __m256 vix = _mm256_set1_ps(ray.inv_dx_f);
  const __m256 viy = _mm256_set1_ps(ray.inv_dy_f);
  const __m256 viz = _mm256_set1_ps(ray.inv_dz_f);

  __m256 tx0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.min_x), vox), vix);
  __m256 tx1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.max_x), vox), vix);
  __m256 tmin_x = _mm256_min_ps(tx0, tx1);
  __m256 tmax_x = _mm256_max_ps(tx0, tx1);

  __m256 ty0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.min_y), voy), viy);
  __m256 ty1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.max_y), voy), viy);
  __m256 tmin_y = _mm256_min_ps(ty0, ty1);
  __m256 tmax_y = _mm256_max_ps(ty0, ty1);

  __m256 tz0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.min_z), voz), viz);
  __m256 tz1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(node.max_z), voz), viz);
  __m256 tmin_z = _mm256_min_ps(tz0, tz1);
  __m256 tmax_z = _mm256_max_ps(tz0, tz1);

  __m256 tnear = _mm256_max_ps(_mm256_max_ps(tmin_x, tmin_y), _mm256_max_ps(tmin_z, _mm256_set1_ps(-1e-4f)));
  __m256 tfar_raw = _mm256_min_ps(_mm256_min_ps(tmax_x, tmax_y), tmax_z);
  __m256 tfar_pad = _mm256_add_ps(_mm256_mul_ps(tfar_raw, _mm256_set1_ps(1.00001f)), _mm256_set1_ps(1e-4f));
  __m256 tfar = _mm256_min_ps(tfar_pad, _mm256_set1_ps(t_best_f));

  _mm256_storeu_ps(tnear_out, tnear);
  __m256 cmp = _mm256_cmp_ps(tnear, tfar, _CMP_LE_OQ);
  return static_cast<uint32_t>(_mm256_movemask_ps(cmp));
#else
  uint32_t mask = 0;
  for (int k = 0; k < 8; ++k) {
    float tx0 = (node.min_x[k] - ray.ox_f) * ray.inv_dx_f;
    float tx1 = (node.max_x[k] - ray.ox_f) * ray.inv_dx_f;
    float ty0 = (node.min_y[k] - ray.oy_f) * ray.inv_dy_f;
    float ty1 = (node.max_y[k] - ray.oy_f) * ray.inv_dy_f;
    float tz0 = (node.min_z[k] - ray.oz_f) * ray.inv_dz_f;
    float tz1 = (node.max_z[k] - ray.oz_f) * ray.inv_dz_f;
    float tn = std::max({std::min(tx0, tx1), std::min(ty0, ty1), std::min(tz0, tz1), -1e-4f});
    float tf_raw = std::min({std::max(tx0, tx1), std::max(ty0, ty1), std::max(tz0, tz1)});
    float tf = std::min(tf_raw * 1.00001f + 1e-4f, t_best_f);
    tnear_out[k] = tn;
    if (tn <= tf) mask |= (1u << k);
  }
  return mask;
#endif
}

// =============================================================================
// SINGLE-PASS PURE AVX-512 FP64 WATERTIGHT WOOP-8 KERNEL!
// - Explicit FMA for vertex shearing (identical per shared vertex -> 100% watertight!)
// - Strictly non-FMA mul+sub (fp-contract=off) for U,V,W -> bit-exact antisymmetry!
// - ZERO indirection, ZERO error-bound overhead, ZERO divisions until hit!
// =============================================================================
__attribute__((optimize("fp-contract=off")))
static inline void intersect_tripack8_exiting(
    const TriPack8& pack,
    const RayPrecomp& ray,
    int32_t exclude_tri_id,
    double neg_tol,
    RayHit& best,
    float& t_best_f) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  const __m512d vox = _mm512_set1_pd(ray.ox_p);
  const __m512d voy = _mm512_set1_pd(ray.oy_p);
  const __m512d voz = _mm512_set1_pd(ray.oz_p);
  const __m512d vsx = _mm512_set1_pd(ray.sx);
  const __m512d vsy = _mm512_set1_pd(ray.sy);

  const int kx = ray.kx, ky = ray.ky, kz = ray.kz;

  // Vertex shears using explicit FMA (vertex-invariant -> 100% watertight, saves 6 instructions!)
  __m512d az = _mm512_sub_pd(_mm512_load_pd(pack.v[0][kz]), voz);
  __m512d ax = _mm512_fnmadd_pd(vsx, az, _mm512_sub_pd(_mm512_load_pd(pack.v[0][kx]), vox));
  __m512d ay = _mm512_fnmadd_pd(vsy, az, _mm512_sub_pd(_mm512_load_pd(pack.v[0][ky]), voy));

  __m512d bz = _mm512_sub_pd(_mm512_load_pd(pack.v[1][kz]), voz);
  __m512d bx = _mm512_fnmadd_pd(vsx, bz, _mm512_sub_pd(_mm512_load_pd(pack.v[1][kx]), vox));
  __m512d by = _mm512_fnmadd_pd(vsy, bz, _mm512_sub_pd(_mm512_load_pd(pack.v[1][ky]), voy));

  __m512d cz = _mm512_sub_pd(_mm512_load_pd(pack.v[2][kz]), voz);
  __m512d cx = _mm512_fnmadd_pd(vsx, cz, _mm512_sub_pd(_mm512_load_pd(pack.v[2][kx]), vox));
  __m512d cy = _mm512_fnmadd_pd(vsy, cz, _mm512_sub_pd(_mm512_load_pd(pack.v[2][ky]), voy));

  // Strictly antisymmetric IEEE-754 edge functions (NO FMA contraction -> ZERO cracks!)
  __m512d U = _mm512_sub_pd(_mm512_mul_pd(bx, cy), _mm512_mul_pd(by, cx));
  __m512d V = _mm512_sub_pd(_mm512_mul_pd(cx, ay), _mm512_mul_pd(cy, ax));
  __m512d W = _mm512_sub_pd(_mm512_mul_pd(ax, by), _mm512_mul_pd(ay, bx));

  const __m512d zero = _mm512_setzero_pd();
  __mmask8 m = _mm512_cmp_pd_mask(U, zero, _CMP_GE_OQ);
  m &= _mm512_cmp_pd_mask(V, zero, _CMP_GE_OQ);
  m &= _mm512_cmp_pd_mask(W, zero, _CMP_GE_OQ);

  if (__builtin_expect(m == 0, 1)) return;

  __m512d det = _mm512_add_pd(_mm512_add_pd(U, V), W);
  m &= _mm512_cmp_pd_mask(det, zero, _CMP_GT_OQ);
  if (m == 0) return;

  __m512d T = _mm512_mul_pd(
      _mm512_fmadd_pd(U, az, _mm512_fmadd_pd(V, bz, _mm512_mul_pd(W, cz))),
      _mm512_set1_pd(ray.sz));

  __m512d t_min_bound = _mm512_mul_pd(_mm512_set1_pd(-neg_tol), det);
  m &= _mm512_cmp_pd_mask(T, t_min_bound, _CMP_GE_OQ);
  if (best.dist < INF_D) {
    __m512d t_max_bound = _mm512_mul_pd(_mm512_set1_pd(best.dist), det);
    m &= _mm512_cmp_pd_mask(T, t_max_bound, _CMP_LT_OQ);
  }
  if (m == 0) return;

  alignas(64) double T_arr[8], det_arr[8];
  _mm512_store_pd(T_arr, T);
  _mm512_store_pd(det_arr, det);

  uint32_t bits = static_cast<uint32_t>(m);
  while (bits) {
    int i = __builtin_ctz(bits);
    bits &= (bits - 1);
    int32_t tid = pack.tri_id[i];
    if (tid == exclude_tri_id || tid < 0) continue;
    double t = T_arr[i] / det_arr[i];
    if (t < 0.0) t = 0.0;
    if (t < best.dist) {
      best.dist = t;
      best.surf_idx = pack.surf_idx[i];
      best.next_vol_idx = pack.next_vol[i];
      best.tri_id = tid;
      t_best_f = std::nextafter(static_cast<float>(t), INF_F);
    }
  }
#else
  const int kx = ray.kx, ky = ray.ky, kz = ray.kz;
  for (int i = 0; i < pack.count; ++i) {
    int32_t tid = pack.tri_id[i];
    if (tid == exclude_tri_id || tid < 0) continue;
    double az = pack.v[0][kz][i] - ray.oz_p;
    double ax = std::fma(-ray.sx, az, pack.v[0][kx][i] - ray.ox_p);
    double ay = std::fma(-ray.sy, az, pack.v[0][ky][i] - ray.oy_p);
    double bz = pack.v[1][kz][i] - ray.oz_p;
    double bx = std::fma(-ray.sx, bz, pack.v[1][kx][i] - ray.ox_p);
    double by = std::fma(-ray.sy, bz, pack.v[1][ky][i] - ray.oy_p);
    double cz = pack.v[2][kz][i] - ray.oz_p;
    double cx = std::fma(-ray.sx, cz, pack.v[2][kx][i] - ray.ox_p);
    double cy = std::fma(-ray.sy, cz, pack.v[2][ky][i] - ray.oy_p);
    double U = (bx * cy) - (by * cx);
    double V = (cx * ay) - (cy * ax);
    double W = (ax * by) - (ay * bx);
    if (U < 0.0 || V < 0.0 || W < 0.0) continue;
    double det = U + V + W;
    if (det <= 0.0) continue;
    double T = (U * az + V * bz + W * cz) * ray.sz;
    if (T < -neg_tol * det) continue;
    if (best.dist < INF_D && T >= best.dist * det) continue;
    double t = T / det;
    if (t < 0.0) t = 0.0;
    if (t < best.dist) {
      best.dist = t; best.surf_idx = pack.surf_idx[i]; best.next_vol_idx = pack.next_vol[i]; best.tri_id = tid;
      t_best_f = std::nextafter(static_cast<float>(t), INF_F);
    }
  }
#endif
}

__attribute__((optimize("fp-contract=off")))
static inline void intersect_tripack8_general(
    const TriPack8& pack,
    const RayPrecomp& ray,
    int32_t exclude_tri_id,
    int ray_orientation,
    double neg_tol,
    RayHit& best,
    double& hit_det_out,
    float& t_best_f) {
  const int kx = ray.kx, ky = ray.ky, kz = ray.kz;
  for (int i = 0; i < pack.count; ++i) {
    int32_t tid = pack.tri_id[i];
    if (tid == exclude_tri_id || tid < 0) continue;
    double az = pack.v[0][kz][i] - ray.oz_p;
    double ax = std::fma(-ray.sx, az, pack.v[0][kx][i] - ray.ox_p);
    double ay = std::fma(-ray.sy, az, pack.v[0][ky][i] - ray.oy_p);
    double bz = pack.v[1][kz][i] - ray.oz_p;
    double bx = std::fma(-ray.sx, bz, pack.v[1][kx][i] - ray.ox_p);
    double by = std::fma(-ray.sy, bz, pack.v[1][ky][i] - ray.oy_p);
    double cz = pack.v[2][kz][i] - ray.oz_p;
    double cx = std::fma(-ray.sx, cz, pack.v[2][kx][i] - ray.ox_p);
    double cy = std::fma(-ray.sy, cz, pack.v[2][ky][i] - ray.oy_p);
    double U = (bx * cy) - (by * cx);
    double V = (cx * ay) - (cy * ax);
    double W = (ax * by) - (ay * bx);
    bool pos = (U >= 0.0 && V >= 0.0 && W >= 0.0);
    bool neg = (U <= 0.0 && V <= 0.0 && W <= 0.0);
    if (ray_orientation > 0 && !pos) continue;
    if (ray_orientation < 0 && !neg) continue;
    if (!pos && !neg) continue;
    double det = U + V + W;
    if (det == 0.0) continue;
    if (ray_orientation > 0 && det <= 0.0) continue;
    if (ray_orientation < 0 && det >= 0.0) continue;
    double T = (U * az + V * bz + W * cz) * ray.sz;
    double t = T / det;
    if (t < -neg_tol) continue;
    if (t < 0.0) t = 0.0;
    if (t < best.dist) {
      best.dist = t; best.surf_idx = pack.surf_idx[i]; best.next_vol_idx = pack.next_vol[i]; best.tri_id = tid;
      hit_det_out = det;
      t_best_f = std::nextafter(static_cast<float>(t), INF_F);
    }
  }
}

__attribute__((optimize("fp-contract=off")))
static inline void intersect_global_pack8(
    const GlobalTriPack8& pack,
    const RayPrecomp& ray,
    double& best_dist,
    int32_t& best_vol,
    float& t_best_f) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  const __m512d vox = _mm512_set1_pd(ray.ox_p);
  const __m512d voy = _mm512_set1_pd(ray.oy_p);
  const __m512d voz = _mm512_set1_pd(ray.oz_p);
  const __m512d vsx = _mm512_set1_pd(ray.sx);
  const __m512d vsy = _mm512_set1_pd(ray.sy);

  const int kx = ray.kx, ky = ray.ky, kz = ray.kz;

  __m512d az = _mm512_sub_pd(_mm512_load_pd(pack.v[0][kz]), voz);
  __m512d ax = _mm512_fnmadd_pd(vsx, az, _mm512_sub_pd(_mm512_load_pd(pack.v[0][kx]), vox));
  __m512d ay = _mm512_fnmadd_pd(vsy, az, _mm512_sub_pd(_mm512_load_pd(pack.v[0][ky]), voy));

  __m512d bz = _mm512_sub_pd(_mm512_load_pd(pack.v[1][kz]), voz);
  __m512d bx = _mm512_fnmadd_pd(vsx, bz, _mm512_sub_pd(_mm512_load_pd(pack.v[1][kx]), vox));
  __m512d by = _mm512_fnmadd_pd(vsy, bz, _mm512_sub_pd(_mm512_load_pd(pack.v[1][ky]), voy));

  __m512d cz = _mm512_sub_pd(_mm512_load_pd(pack.v[2][kz]), voz);
  __m512d cx = _mm512_fnmadd_pd(vsx, cz, _mm512_sub_pd(_mm512_load_pd(pack.v[2][kx]), vox));
  __m512d cy = _mm512_fnmadd_pd(vsy, cz, _mm512_sub_pd(_mm512_load_pd(pack.v[2][ky]), voy));

  __m512d U = _mm512_sub_pd(_mm512_mul_pd(bx, cy), _mm512_mul_pd(by, cx));
  __m512d V = _mm512_sub_pd(_mm512_mul_pd(cx, ay), _mm512_mul_pd(cy, ax));
  __m512d W = _mm512_sub_pd(_mm512_mul_pd(ax, by), _mm512_mul_pd(ay, bx));

  const __m512d zero = _mm512_setzero_pd();
  __mmask8 m_pos = _mm512_cmp_pd_mask(U, zero, _CMP_GE_OQ) &
                   _mm512_cmp_pd_mask(V, zero, _CMP_GE_OQ) &
                   _mm512_cmp_pd_mask(W, zero, _CMP_GE_OQ);
  __mmask8 m_neg = _mm512_cmp_pd_mask(U, zero, _CMP_LE_OQ) &
                   _mm512_cmp_pd_mask(V, zero, _CMP_LE_OQ) &
                   _mm512_cmp_pd_mask(W, zero, _CMP_LE_OQ);
  __mmask8 m = m_pos | m_neg;
  if (__builtin_expect(m == 0, 1)) return;

  __m512d det = _mm512_add_pd(_mm512_add_pd(U, V), W);
  m &= _mm512_cmp_pd_mask(det, zero, _CMP_NEQ_OQ);
  if (m == 0) return;

  __m512d T = _mm512_mul_pd(
      _mm512_fmadd_pd(U, az, _mm512_fmadd_pd(V, bz, _mm512_mul_pd(W, cz))),
      _mm512_set1_pd(ray.sz));

  alignas(64) double T_arr[8], det_arr[8];
  _mm512_store_pd(T_arr, T);
  _mm512_store_pd(det_arr, det);

  uint32_t bits = static_cast<uint32_t>(m);
  while (bits) {
    int i = __builtin_ctz(bits);
    bits &= (bits - 1);
    if (pack.tri_id[i] < 0) continue;
    double d = det_arr[i];
    double t = T_arr[i] / d;
    if (t < 0.0 || t >= best_dist) continue;
    best_dist = t;
    best_vol = (d > 0.0) ? pack.fwd_vol[i] : pack.bwd_vol[i];
    t_best_f = std::nextafter(static_cast<float>(t), INF_F);
  }
#else
  const int kx = ray.kx, ky = ray.ky, kz = ray.kz;
  for (int i = 0; i < pack.count; ++i) {
    if (pack.tri_id[i] < 0) continue;
    double az = pack.v[0][kz][i] - ray.oz_p;
    double ax = std::fma(-ray.sx, az, pack.v[0][kx][i] - ray.ox_p);
    double ay = std::fma(-ray.sy, az, pack.v[0][ky][i] - ray.oy_p);
    double bz = pack.v[1][kz][i] - ray.oz_p;
    double bx = std::fma(-ray.sx, bz, pack.v[1][kx][i] - ray.ox_p);
    double by = std::fma(-ray.sy, bz, pack.v[1][ky][i] - ray.oy_p);
    double cz = pack.v[2][kz][i] - ray.oz_p;
    double cx = std::fma(-ray.sx, cz, pack.v[2][kx][i] - ray.ox_p);
    double cy = std::fma(-ray.sy, cz, pack.v[2][ky][i] - ray.oy_p);
    double U = (bx * cy) - (by * cx);
    double V = (cx * ay) - (cy * ax);
    double W = (ax * by) - (ay * bx);
    if (!((U >= 0.0 && V >= 0.0 && W >= 0.0) || (U <= 0.0 && V <= 0.0 && W <= 0.0))) continue;
    double det = U + V + W;
    if (det == 0.0) continue;
    double t = ((U * az + V * bz + W * cz) * ray.sz) / det;
    if (t < 0.0 || t >= best_dist) continue;
    best_dist = t;
    best_vol = (det > 0.0) ? pack.fwd_vol[i] : pack.bwd_vol[i];
    t_best_f = std::nextafter(static_cast<float>(t), INF_F);
  }
#endif
}

} // anonymous namespace

// =============================================================================
// Loading & Parallel Building of AetherMC Engine (ZERO MOAB / ZERO DAGMC!)
// =============================================================================

bool Engine::load_and_build(const std::string& filename, double length_multiplier) {
  MeshInput input;
  if (!load_file(filename, input, length_multiplier)) return false;
  return build(input);
}

bool Engine::build(const MeshInput& input) {
  auto t_total_start = std::chrono::high_resolution_clock::now();

  volumes_.clear();
  surfaces_.clear();
  vol_nodes_.clear();
  vol_packs_.clear();
  plane_packs_.clear();
  global_nodes_.clear();
  global_packs_.clear();
  tri_normals_.clear();
  csdf_voxels_.clear();
  csdf_enabled_ = false;
  implicit_complement_idx_ = -1;
  stats_ = BuildStats{};

  const int32_t n_vols = static_cast<int32_t>(input.volumes.size());
  const int32_t n_surfs = static_cast<int32_t>(input.surfaces.size());
  const int32_t n_verts = static_cast<int32_t>(input.vertices.size() / 3);
  const int32_t n_tris = static_cast<int32_t>(input.triangles.size() / 3);

  if (n_vols <= 0 || n_surfs <= 0 || n_verts <= 0 || n_tris <= 0 ||
      static_cast<int32_t>(input.tri_surf_idx.size()) != n_tris) {
    return false;
  }

  volumes_.resize(n_vols);
  for (int32_t i = 0; i < n_vols; ++i) {
    auto& vd = volumes_[i];
    vd.vol_idx = i;
    vd.global_id = input.volumes[i].global_id > 0 ? input.volumes[i].global_id : (i + 1);
    vd.material = input.volumes[i].material;
    vd.is_implicit_complement = input.volumes[i].is_implicit_complement;
    vd.is_graveyard = input.volumes[i].is_graveyard;
    if (vd.is_implicit_complement) implicit_complement_idx_ = i;
  }

  surfaces_.resize(n_surfs);
  for (int32_t i = 0; i < n_surfs; ++i) {
    auto& sd = surfaces_[i];
    sd.surf_idx = i;
    sd.global_id = input.surfaces[i].global_id > 0 ? input.surfaces[i].global_id : (i + 1);
    sd.fwd_vol_idx = input.surfaces[i].fwd_vol_idx;
    sd.bwd_vol_idx = input.surfaces[i].bwd_vol_idx;
    sd.bc = input.surfaces[i].bc;
  }

  std::vector<RawTri> global_tris;
  global_tris.reserve(n_tris);
  std::vector<std::vector<RawTri>> per_vol_tris(n_vols);
  tri_normals_.reserve(n_tris);

  int32_t next_tri_id = 0;
  for (int32_t t = 0; t < n_tris; ++t) {
    int32_t s_idx = input.tri_surf_idx[t];
    if (s_idx < 0 || s_idx >= n_surfs) continue;
    int32_t i0 = input.triangles[3 * t + 0];
    int32_t i1 = input.triangles[3 * t + 1];
    int32_t i2 = input.triangles[3 * t + 2];
    if (i0 < 0 || i0 >= n_verts || i1 < 0 || i1 >= n_verts || i2 < 0 || i2 >= n_verts) continue;

    const double* p0 = &input.vertices[3 * i0];
    const double* p1 = &input.vertices[3 * i1];
    const double* p2 = &input.vertices[3 * i2];

    int32_t tid = next_tri_id++;
    double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
    double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
    double nx = e1y * e2z - e1z * e2y;
    double ny = e1z * e2x - e1x * e2z;
    double nz = e1x * e2y - e1y * e2x;
    double nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen > 0.0) { nx /= nlen; ny /= nlen; nz /= nlen; }
    tri_normals_.push_back({nx, ny, nz, s_idx});

    const auto& sd = surfaces_[s_idx];
    int32_t fwd_v = sd.fwd_vol_idx;
    int32_t bwd_v = sd.bwd_vol_idx;

    RawTri gt{};
    gt.v[0][0] = p0[0]; gt.v[0][1] = p0[1]; gt.v[0][2] = p0[2];
    gt.v[1][0] = p1[0]; gt.v[1][1] = p1[1]; gt.v[1][2] = p1[2];
    gt.v[2][0] = p2[0]; gt.v[2][1] = p2[1]; gt.v[2][2] = p2[2];
    gt.surf_idx = s_idx;
    gt.next_vol = fwd_v;
    gt.bwd_vol = bwd_v;
    gt.tri_id = tid;
    global_tris.push_back(gt);

    if (fwd_v >= 0 && fwd_v < n_vols) {
      RawTri vt = gt;
      vt.next_vol = bwd_v;
      per_vol_tris[fwd_v].push_back(vt);
    }
    if (bwd_v >= 0 && bwd_v < n_vols && bwd_v != fwd_v) {
      RawTri vt = gt;
      std::swap(vt.v[1][0], vt.v[2][0]);
      std::swap(vt.v[1][1], vt.v[2][1]);
      std::swap(vt.v[1][2], vt.v[2][2]);
      vt.next_vol = fwd_v;
      per_vol_tris[bwd_v].push_back(vt);
    }
  }

  stats_.num_volumes = n_vols;
  stats_.num_surfaces = n_surfs;
  stats_.num_unique_tris = static_cast<int32_t>(global_tris.size());

  auto t_bvh_start = std::chrono::high_resolution_clock::now();
  std::vector<PerVolBuildResult> results(n_vols);

#pragma omp parallel for schedule(dynamic, 1)
  for (int v = 0; v < n_vols; ++v) {
    build_single_volume(volumes_[v], per_vol_tris[v], results[v]);
  }

  for (int v = 0; v < n_vols; ++v) {
    auto& vd = volumes_[v];
    auto& res = results[v];
    stats_.num_volume_tri_refs += vd.num_tris;
    if (vd.accel_type == VolumeAccelType::CONVEX_PLANES) stats_.num_convex_volumes++;
    else if (vd.accel_type == VolumeAccelType::SMALL_DIRECT) stats_.num_small_volumes++;
    else if (vd.accel_type == VolumeAccelType::BVH8) stats_.num_bvh_volumes++;

    vd.node_offset = static_cast<int32_t>(vol_nodes_.size());
    vd.node_count = static_cast<int32_t>(res.nodes.size());
    vol_nodes_.insert(vol_nodes_.end(), res.nodes.begin(), res.nodes.end());

    vd.pack_offset = static_cast<int32_t>(vol_packs_.size());
    vd.pack_count = static_cast<int32_t>(res.packs.size());
    vol_packs_.insert(vol_packs_.end(), res.packs.begin(), res.packs.end());

    vd.plane_pack_offset = static_cast<int32_t>(plane_packs_.size());
    vd.plane_pack_count = static_cast<int32_t>(res.plane_packs.size());
    plane_packs_.insert(plane_packs_.end(), res.plane_packs.begin(), res.plane_packs.end());
  }

  build_global_bvh8(global_tris);
  auto t_bvh_end = std::chrono::high_resolution_clock::now();
  stats_.build_time_bvh_ms =
      std::chrono::duration<double, std::milli>(t_bvh_end - t_bvh_start).count();

  if (cfg_.enable_csdf) {
    auto t_csdf_start = std::chrono::high_resolution_clock::now();
    int ins_cnt = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : ins_cnt)
    for (int v = 0; v < n_vols; ++v) {
      if (volumes_[v].num_tris == 0 || volumes_[v].is_implicit_complement || volumes_[v].is_graveyard)
        continue;
      compute_inscribed_primitives(volumes_[v], per_vol_tris[v]);
      if (volumes_[v].has_inscribed_sphere || volumes_[v].has_inscribed_cyl) ins_cnt++;
    }
    stats_.num_inscribed_volumes = ins_cnt;

    if (!global_tris.empty()) {
      build_csdf_grid();
    }
    auto t_csdf_end = std::chrono::high_resolution_clock::now();
    stats_.build_time_csdf_ms =
        std::chrono::duration<double, std::milli>(t_csdf_end - t_csdf_start).count();
  }

  auto t_total_end = std::chrono::high_resolution_clock::now();
  stats_.build_time_total_ms =
      std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();

  stats_.memory_bytes =
      vol_nodes_.size() * sizeof(BVH8Node) +
      vol_packs_.size() * sizeof(TriPack8) +
      plane_packs_.size() * sizeof(PlanePack8) +
      global_nodes_.size() * sizeof(BVH8Node) +
      global_packs_.size() * sizeof(GlobalTriPack8) +
      tri_normals_.size() * sizeof(TriNormal) +
      csdf_voxels_.size() * sizeof(CSDFVoxel);

  return true;
}

void Engine::build_single_volume(
    VolumeData& vd, const std::vector<RawTri>& tris, PerVolBuildResult& out) const {
  vd.num_tris = static_cast<int32_t>(tris.size());
  if (tris.empty()) {
    vd.accel_type = VolumeAccelType::EMPTY;
    return;
  }

  AABB64 vbbox;
  for (const auto& t : tris) {
    vbbox.expand(t.v[0]);
    vbbox.expand(t.v[1]);
    vbbox.expand(t.v[2]);
  }
  for (int a = 0; a < 3; ++a) {
    vd.bbox_min[a] = vbbox.min[a];
    vd.bbox_max[a] = vbbox.max[a];
  }
  vd.diag_scale = std::max(vbbox.diag(), 1e-6);

  auto emit_pack = [&](const std::vector<const RawTri*>& list) -> int32_t {
    int32_t local_idx = static_cast<int32_t>(out.packs.size());
    TriPack8 pk{};
    pk.count = static_cast<int32_t>(list.size());
    for (int i = 0; i < 8; ++i) {
      if (i < pk.count) {
        const RawTri* t = list[i];
        for (int vert = 0; vert < 3; ++vert)
          for (int ax = 0; ax < 3; ++ax)
            pk.v[vert][ax][i] = t->v[vert][ax];
        pk.surf_idx[i] = t->surf_idx;
        pk.next_vol[i] = t->next_vol;
        pk.tri_id[i] = t->tri_id;
      } else {
        for (int vert = 0; vert < 3; ++vert)
          for (int ax = 0; ax < 3; ++ax)
            pk.v[vert][ax][i] = 0.0;
        pk.surf_idx[i] = -1;
        pk.next_vol[i] = -1;
        pk.tri_id[i] = -1;
      }
    }
    out.packs.push_back(pk);
    return local_idx;
  };

  if (!cfg_.enable_bvh8 || static_cast<int>(tris.size()) <= cfg_.small_vol_tri_threshold) {
    for (size_t i = 0; i < tris.size(); i += 8) {
      std::vector<const RawTri*> chunk;
      for (size_t j = i; j < std::min(tris.size(), i + 8); ++j) chunk.push_back(&tris[j]);
      emit_pack(chunk);
    }
    vd.accel_type = VolumeAccelType::SMALL_DIRECT;
  } else {
    std::vector<TriBuildInfo> infos(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
      infos[i].orig_idx = static_cast<int32_t>(i);
      infos[i].bbox.expand(tris[i].v[0]);
      infos[i].bbox.expand(tris[i].v[1]);
      infos[i].bbox.expand(tris[i].v[2]);
      for (int a = 0; a < 3; ++a) {
        infos[i].centroid[a] = (tris[i].v[0][a] + tris[i].v[1][a] + tris[i].v[2][a]) * (1.0 / 3.0);
      }
    }

    std::vector<BinBVHNode> bin_nodes;
    bin_nodes.reserve(tris.size());
    int32_t bin_root = build_binary_bvh_recursive(bin_nodes, infos, 0, static_cast<int32_t>(infos.size()));

    double aabb_pad = std::max(1e-6 * vd.diag_scale, 1e-9);
    collapse_to_bvh8(
        bin_nodes, bin_root, out.nodes, aabb_pad,
        [&](int32_t first, int32_t count) -> int32_t {
          std::vector<const RawTri*> chunk;
          chunk.reserve(count);
          for (int32_t k = 0; k < count; ++k) chunk.push_back(&tris[infos[first + k].orig_idx]);
          return emit_pack(chunk);
        });
    vd.accel_type = VolumeAccelType::BVH8;
  }

  if (cfg_.enable_convex_fastpath && !vd.is_implicit_complement && !vd.is_graveyard) {
    if (try_build_convex(vd, tris, out.plane_packs)) {
      vd.accel_type = VolumeAccelType::CONVEX_PLANES;
    }
  }
}

void Engine::compute_inscribed_primitives(
    VolumeData& vd, const std::vector<RawTri>& tris) const {
  if (tris.empty()) return;
  double cx = 0.5 * (vd.bbox_min[0] + vd.bbox_max[0]);
  double cy = 0.5 * (vd.bbox_min[1] + vd.bbox_max[1]);
  double cz = 0.5 * (vd.bbox_min[2] + vd.bbox_max[2]);
  double center[3] = {cx, cy, cz};

  static constexpr double dir0[3] = {0.5773502691896257, 0.5773502691896257, 0.5773502691896257};
  if (find_volume_ray(center, dir0) != vd.vol_idx) return;

  double d2_global = closest_dist2_global(center);
  double r_in = std::sqrt(d2_global) - (1e-6 * vd.diag_scale + 1e-9);
  if (r_in > 0.05 * vd.diag_scale) {
    vd.has_inscribed_sphere = true;
    vd.ins_center[0] = cx; vd.ins_center[1] = cy; vd.ins_center[2] = cz;
    vd.ins_radius = r_in;
  }

  double ex = vd.bbox_max[0] - vd.bbox_min[0];
  double ey = vd.bbox_max[1] - vd.bbox_min[1];
  double ez = vd.bbox_max[2] - vd.bbox_min[2];
  if (ez > 1.5 * std::max(ex, ey) && vd.accel_type == VolumeAccelType::CONVEX_PLANES) {
    double r_min = INF_D;
    double zmin = vd.bbox_min[2];
    double zmax = vd.bbox_max[2];
    for (const auto& t : tris) {
      double e1x = t.v[1][0] - t.v[0][0], e1y = t.v[1][1] - t.v[0][1], e1z = t.v[1][2] - t.v[0][2];
      double e2x = t.v[2][0] - t.v[0][0], e2y = t.v[2][1] - t.v[0][1], e2z = t.v[2][2] - t.v[0][2];
      double nx = e1y * e2z - e1z * e2y;
      double ny = e1z * e2x - e1x * e2z;
      double nz = e1x * e2y - e1y * e2x;
      double len = std::sqrt(nx * nx + ny * ny + nz * nz);
      if (len <= 0.0) continue;
      nx /= len; ny /= len; nz /= len;
      if (std::abs(nz) > 0.999) {
        double z_plane = (t.v[0][2] + t.v[1][2] + t.v[2][2]) / 3.0;
        if (nz < 0.0) zmin = std::max(zmin, z_plane);
        else zmax = std::min(zmax, z_plane);
      } else {
        double d_plane = nx * t.v[0][0] + ny * t.v[0][1] + nz * t.v[0][2];
        double dist_bot = d_plane - (nx * cx + ny * cy + nz * vd.bbox_min[2]);
        double dist_top = d_plane - (nx * cx + ny * cy + nz * vd.bbox_max[2]);
        r_min = std::min({r_min, dist_bot, dist_top});
      }
    }
    double r_safe = r_min - (1e-6 * vd.diag_scale + 1e-9);
    if (r_safe > 0.0 && zmax > zmin) {
      vd.has_inscribed_cyl = true;
      vd.cyl_cx = cx; vd.cyl_cy = cy; vd.cyl_r_in = r_safe;
      vd.cyl_zmin = zmin + (1e-6 * vd.diag_scale + 1e-9);
      vd.cyl_zmax = zmax - (1e-6 * vd.diag_scale + 1e-9);
    }
  }
}

bool Engine::try_build_convex(
    const VolumeData& vd, const std::vector<RawTri>& tris, std::vector<PlanePack8>& out_planes) const {
  if (tris.size() < 4) return false;
  struct Plane { double nx, ny, nz, d; int32_t surf_idx, next_vol, rep_tri_id; };
  std::vector<Plane> planes;
  planes.reserve(cfg_.max_convex_planes);

  const double pos_tol = 1e-10 * vd.diag_scale;
  const double norm_tol = 1e-10;
  double signed_vol6 = 0.0;

  for (const auto& t : tris) {
    double e1x = t.v[1][0] - t.v[0][0], e1y = t.v[1][1] - t.v[0][1], e1z = t.v[1][2] - t.v[0][2];
    double e2x = t.v[2][0] - t.v[0][0], e2y = t.v[2][1] - t.v[0][1], e2z = t.v[2][2] - t.v[0][2];
    double cx = e1y * e2z - e1z * e2y;
    double cy = e1z * e2x - e1x * e2z;
    double cz = e1x * e2y - e1y * e2x;
    double len = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (len <= 1e-15 * vd.diag_scale * vd.diag_scale) continue;

    signed_vol6 += t.v[0][0] * cx + t.v[0][1] * cy + t.v[0][2] * cz;
    double nx = cx / len, ny = cy / len, nz = cz / len;
    double d = nx * t.v[0][0] + ny * t.v[0][1] + nz * t.v[0][2];

    bool matched = false;
    for (const auto& pl : planes) {
      if (pl.nx * nx + pl.ny * ny + pl.nz * nz > 1.0 - norm_tol && std::abs(pl.d - d) <= pos_tol) {
        if (pl.surf_idx != t.surf_idx || pl.next_vol != t.next_vol) return false;
        for (int k = 0; k < 3; ++k) {
          if (std::abs(pl.nx * t.v[k][0] + pl.ny * t.v[k][1] + pl.nz * t.v[k][2] - pl.d) > pos_tol)
            return false;
        }
        matched = true;
        break;
      }
    }
    if (!matched) {
      if (static_cast<int>(planes.size()) >= cfg_.max_convex_planes) return false;
      planes.push_back({nx, ny, nz, d, t.surf_idx, t.next_vol, t.tri_id});
    }
  }

  if (planes.size() < 4 || signed_vol6 <= 0.0) return false;
  const double convex_tol = 1e-9 * vd.diag_scale;
  for (const auto& t : tris) {
    for (int k = 0; k < 3; ++k) {
      double vx = t.v[k][0], vy = t.v[k][1], vz = t.v[k][2];
      for (const auto& pl : planes) {
        if (pl.nx * vx + pl.ny * vy + pl.nz * vz - pl.d > convex_tol) return false;
      }
    }
  }

  int n_packs = (static_cast<int>(planes.size()) + 7) / 8;
  out_planes.reserve(n_packs);
  for (int p = 0; p < n_packs; ++p) {
    PlanePack8 pk{};
    int base = p * 8;
    int cnt = std::min(8, static_cast<int>(planes.size()) - base);
    pk.count = cnt;
    for (int lane = 0; lane < 8; ++lane) {
      if (lane < cnt) {
        const auto& pl = planes[base + lane];
        pk.nx[lane] = pl.nx; pk.ny[lane] = pl.ny; pk.nz[lane] = pl.nz; pk.d[lane] = pl.d;
        pk.surf_idx[lane] = pl.surf_idx; pk.next_vol[lane] = pl.next_vol; pk.rep_tri_id[lane] = pl.rep_tri_id;
      } else {
        pk.nx[lane] = 0.0; pk.ny[lane] = 0.0; pk.nz[lane] = 0.0; pk.d[lane] = INF_D;
        pk.surf_idx[lane] = -1; pk.next_vol[lane] = -1; pk.rep_tri_id[lane] = -1;
      }
    }
    out_planes.push_back(pk);
  }
  return true;
}

void Engine::build_global_bvh8(const std::vector<RawTri>& global_tris) {
  if (global_tris.empty()) return;

  AABB64 gbbox;
  std::vector<TriBuildInfo> infos(global_tris.size());
  for (size_t i = 0; i < global_tris.size(); ++i) {
    infos[i].orig_idx = static_cast<int32_t>(i);
    infos[i].bbox.expand(global_tris[i].v[0]);
    infos[i].bbox.expand(global_tris[i].v[1]);
    infos[i].bbox.expand(global_tris[i].v[2]);
    gbbox.expand(infos[i].bbox);
    for (int a = 0; a < 3; ++a) {
      infos[i].centroid[a] =
          (global_tris[i].v[0][a] + global_tris[i].v[1][a] + global_tris[i].v[2][a]) * (1.0 / 3.0);
    }
  }

  std::vector<BinBVHNode> bin_nodes;
  bin_nodes.reserve(global_tris.size());
  int32_t bin_root = build_binary_bvh_recursive(bin_nodes, infos, 0, static_cast<int32_t>(infos.size()));

  double aabb_pad = std::max(1e-6 * gbbox.diag(), 1e-9);
  collapse_to_bvh8(
      bin_nodes, bin_root, global_nodes_, aabb_pad,
      [&](int32_t first, int32_t count) -> int32_t {
        int32_t pack_idx = static_cast<int32_t>(global_packs_.size());
        GlobalTriPack8 pk{};
        pk.count = count;
        for (int i = 0; i < 8; ++i) {
          if (i < count) {
            const auto& t = global_tris[infos[first + i].orig_idx];
            for (int vert = 0; vert < 3; ++vert)
              for (int ax = 0; ax < 3; ++ax)
                pk.v[vert][ax][i] = t.v[vert][ax];
            pk.surf_idx[i] = t.surf_idx;
            pk.fwd_vol[i] = t.next_vol;
            pk.bwd_vol[i] = t.bwd_vol;
            pk.tri_id[i] = t.tri_id;
          } else {
            for (int vert = 0; vert < 3; ++vert)
              for (int ax = 0; ax < 3; ++ax)
                pk.v[vert][ax][i] = 0.0;
            pk.surf_idx[i] = -1; pk.fwd_vol[i] = -1; pk.bwd_vol[i] = -1; pk.tri_id[i] = -1;
          }
        }
        global_packs_.push_back(pk);
        return pack_idx;
      });
}

double Engine::closest_dist2_global(const double pt[3], int32_t* nearest_tri_id) const {
  if (global_nodes_.empty()) return INF_D;
  double best_d2 = INF_D;
  int32_t best_tid = -1;
  const float px = static_cast<float>(pt[0]);
  const float py = static_cast<float>(pt[1]);
  const float pz = static_cast<float>(pt[2]);

  struct StackItem { int32_t node; float lb_d2; };
  StackItem stack[64];
  int sp = 0, cur = 0;

  while (true) {
    const BVH8Node& node = global_nodes_[cur];
    StackItem hits[8];
    int n_hits = 0;
    for (int k = 0; k < 8; ++k) {
      int32_t ch = node.child[k];
      if (ch == EMPTY_CHILD) continue;
      float dx = std::max({0.0f, node.min_x[k] - px, px - node.max_x[k]});
      float dy = std::max({0.0f, node.min_y[k] - py, py - node.max_y[k]});
      float dz = std::max({0.0f, node.min_z[k] - pz, pz - node.max_z[k]});
      float lb = (dx * dx + dy * dy + dz * dz) * 0.9999f;
      if (static_cast<double>(lb) < best_d2) hits[n_hits++] = {ch, lb};
    }

    for (int i = 1; i < n_hits; ++i) {
      StackItem key = hits[i];
      int j = i - 1;
      while (j >= 0 && hits[j].lb_d2 < key.lb_d2) { hits[j + 1] = hits[j]; --j; }
      hits[j + 1] = key;
    }

    int32_t next_internal = -1;
    for (int i = n_hits - 1; i >= 0; --i) {
      if (static_cast<double>(hits[i].lb_d2) >= best_d2) continue;
      int32_t ch = hits[i].node;
      if (ch < 0) {
        const GlobalTriPack8& pk = global_packs_[-(ch + 1)];
        for (int t = 0; t < pk.count; ++t) {
          double a[3] = {pk.v[0][0][t], pk.v[0][1][t], pk.v[0][2][t]};
          double b[3] = {pk.v[1][0][t], pk.v[1][1][t], pk.v[1][2][t]};
          double c[3] = {pk.v[2][0][t], pk.v[2][1][t], pk.v[2][2][t]};
          double d2 = point_tri_dist2(pt, a, b, c);
          if (d2 < best_d2) { best_d2 = d2; best_tid = pk.tri_id[t]; }
        }
      } else if (next_internal < 0) {
        next_internal = ch;
      } else if (sp < 64) {
        stack[sp++] = {ch, hits[i].lb_d2};
      }
    }

    if (next_internal >= 0) { cur = next_internal; continue; }
    bool found = false;
    while (sp > 0) {
      StackItem top = stack[--sp];
      if (static_cast<double>(top.lb_d2) < best_d2) { cur = top.node; found = true; break; }
    }
    if (!found) break;
  }

  if (nearest_tri_id) *nearest_tri_id = best_tid;
  return best_d2;
}

void Engine::build_csdf_grid() {
  AABB64 core_bbox;
  bool any_core = false;
  for (const auto& vd : volumes_) {
    if (vd.num_tris == 0 || vd.is_implicit_complement || vd.is_graveyard) continue;
    core_bbox.expand(vd.bbox_min);
    core_bbox.expand(vd.bbox_max);
    any_core = true;
  }
  if (!any_core) return;
  double diag = core_bbox.diag();
  if (diag <= 1e-12) return;

  double pad = 0.005 * diag;
  for (int a = 0; a < 3; ++a) {
    csdf_min_[a] = core_bbox.min[a] - pad;
    csdf_max_[a] = core_bbox.max[a] + pad;
  }
  double ex[3] = {
      csdf_max_[0] - csdf_min_[0],
      csdf_max_[1] - csdf_min_[1],
      csdf_max_[2] - csdf_min_[2]};
  int target = std::clamp(cfg_.csdf_target_res, 8, 128);
  csdf_nx_ = target; csdf_ny_ = target; csdf_nz_ = target;
  for (int a = 0; a < 3; ++a) {
    int n = (a == 0) ? csdf_nx_ : (a == 1 ? csdf_ny_ : csdf_nz_);
    csdf_dx_[a] = ex[a] / static_cast<double>(n);
    csdf_inv_dx_[a] = 1.0 / csdf_dx_[a];
  }

  double half_diag = 0.5 * std::sqrt(
      csdf_dx_[0] * csdf_dx_[0] + csdf_dx_[1] * csdf_dx_[1] + csdf_dx_[2] * csdf_dx_[2]);
  double safety_eps = 1e-6 * diag + 1e-9;

  int32_t total = csdf_nx_ * csdf_ny_ * csdf_nz_;
  csdf_voxels_.resize(total);
  int32_t interior_count = 0;
  constexpr double dir0[3] = {0.5773502691896257, 0.5773502691896257, 0.5773502691896257};

#pragma omp parallel for schedule(dynamic, 4) reduction(+ : interior_count)
  for (int32_t iz = 0; iz < csdf_nz_; ++iz) {
    double cz = csdf_min_[2] + (iz + 0.5) * csdf_dx_[2];
    for (int32_t iy = 0; iy < csdf_ny_; ++iy) {
      double cy = csdf_min_[1] + (iy + 0.5) * csdf_dx_[1];
      for (int32_t ix = 0; ix < csdf_nx_; ++ix) {
        double cx = csdf_min_[0] + (ix + 0.5) * csdf_dx_[0];
        double pt[3] = {cx, cy, cz};
        double d2 = closest_dist2_global(pt);
        double d = std::sqrt(d2) - safety_eps;
        int32_t idx = (iz * csdf_ny_ + iy) * csdf_nx_ + ix;
        if (d > half_diag) {
          int32_t vol = find_volume_ray(pt, dir0);
          float safe_f = std::nextafter(static_cast<float>(d), 0.0f);
          csdf_voxels_[idx] = {safe_f, vol};
          if (vol >= 0) interior_count++;
        } else {
          csdf_voxels_[idx] = {0.0f, -1};
        }
      }
    }
  }

  csdf_enabled_ = (interior_count > 0);
  // Enable CSDF lookup per-volume ONLY for volumes that actually have meaningful interior coverage!
  if (csdf_enabled_) {
    std::vector<int32_t> vol_interior_cnt(volumes_.size(), 0);
    for (const auto& v : csdf_voxels_) {
      if (v.vol_idx >= 0 && v.vol_idx < static_cast<int32_t>(volumes_.size())) {
        vol_interior_cnt[v.vol_idx]++;
      }
    }
    for (size_t i = 0; i < volumes_.size(); ++i) {
      // Require meaningful interior volume so tiny thin cladding/skins skip the 2MB CSDF lookup!
      volumes_[i].use_csdf = (vol_interior_cnt[i] >= 64);
    }
  }
  stats_.csdf_nx = csdf_nx_; stats_.csdf_ny = csdf_ny_; stats_.csdf_nz = csdf_nz_;
  stats_.csdf_total_voxels = total;
  stats_.csdf_interior_voxels = interior_count;
}

// =============================================================================
// Hot-Path Queries
// =============================================================================

RayHit Engine::ray_fire_convex(
    const VolumeData& vd, const double org[3], const double dir[3],
    double max_dist, int32_t exclude_tri_id, int ray_orientation) const {
  if (ray_orientation != 1) {
    return ray_fire_bvh8(vd, org, dir, max_dist, exclude_tri_id, ray_orientation);
  }

  double t_best = max_dist;
  int32_t best_surf = -1, best_next = -1, best_tri = -1;
  bool needs_fallback = false;
  const double outside_tol = -1e-10 * vd.diag_scale;

#if defined(__AVX512F__) && defined(__AVX512DQ__)
  const __m512d vox = _mm512_set1_pd(org[0]);
  const __m512d voy = _mm512_set1_pd(org[1]);
  const __m512d voz = _mm512_set1_pd(org[2]);
  const __m512d vux = _mm512_set1_pd(dir[0]);
  const __m512d vuy = _mm512_set1_pd(dir[1]);
  const __m512d vuz = _mm512_set1_pd(dir[2]);
  const __m512d zero = _mm512_setzero_pd();
  const __m512d vout_tol = _mm512_set1_pd(outside_tol);

  for (int p = 0; p < vd.plane_pack_count; ++p) {
    const PlanePack8& pk = plane_packs_[vd.plane_pack_offset + p];
    __m512d nx = _mm512_load_pd(pk.nx);
    __m512d ny = _mm512_load_pd(pk.ny);
    __m512d nz = _mm512_load_pd(pk.nz);
    __m512d d = _mm512_load_pd(pk.d);

    __m512d denom = _mm512_fmadd_pd(nx, vux, _mm512_fmadd_pd(ny, vuy, _mm512_mul_pd(nz, vuz)));
    __m512d dot_ro = _mm512_fmadd_pd(nx, vox, _mm512_fmadd_pd(ny, voy, _mm512_mul_pd(nz, voz)));
    __m512d numer = _mm512_sub_pd(d, dot_ro);

    if (__builtin_expect(_mm512_cmp_pd_mask(numer, vout_tol, _CMP_LT_OQ) != 0, 0)) {
      needs_fallback = true;
      break;
    }

    __mmask8 exit_m = _mm512_cmp_pd_mask(denom, zero, _CMP_GT_OQ);
    if (exit_m == 0) continue;

    __m512d numer_clamped = _mm512_max_pd(numer, zero);
    // ZERO-DIVISION screening: only divide for planes with numer < t_best * denom!
    __mmask8 cand_m = exit_m;
    if (t_best < INF_D) {
      cand_m &= _mm512_cmp_pd_mask(numer_clamped, _mm512_mul_pd(_mm512_set1_pd(t_best), denom), _CMP_LT_OQ);
    }
    if (cand_m == 0) continue;

    alignas(64) double num_arr[8], den_arr[8];
    _mm512_store_pd(num_arr, numer_clamped);
    _mm512_store_pd(den_arr, denom);
    uint32_t bits = static_cast<uint32_t>(cand_m);
    while (bits) {
      int lane = __builtin_ctz(bits);
      bits &= (bits - 1);
      double t = num_arr[lane] / den_arr[lane];
      if (t < t_best) {
        t_best = t;
        best_surf = pk.surf_idx[lane];
        best_next = pk.next_vol[lane];
        best_tri = pk.rep_tri_id[lane];
      }
    }
  }
#else
  for (int p = 0; p < vd.plane_pack_count; ++p) {
    const PlanePack8& pk = plane_packs_[vd.plane_pack_offset + p];
    for (int lane = 0; lane < pk.count; ++lane) {
      double denom = pk.nx[lane] * dir[0] + pk.ny[lane] * dir[1] + pk.nz[lane] * dir[2];
      double numer = pk.d[lane] - (pk.nx[lane] * org[0] + pk.ny[lane] * org[1] + pk.nz[lane] * org[2]);
      if (numer < outside_tol) { needs_fallback = true; break; }
      if (denom > 0.0) {
        double t = numer > 0.0 ? (numer / denom) : 0.0;
        if (t < t_best) {
          t_best = t; best_surf = pk.surf_idx[lane]; best_next = pk.next_vol[lane]; best_tri = pk.rep_tri_id[lane];
        }
      }
    }
    if (needs_fallback) break;
  }
#endif

  if (__builtin_expect(needs_fallback, 0)) {
    return ray_fire_bvh8(vd, org, dir, max_dist, exclude_tri_id, ray_orientation);
  }
  RayHit res;
  if (best_surf >= 0) {
    res.dist = t_best; res.surf_idx = best_surf; res.next_vol_idx = best_next; res.tri_id = best_tri;
  }
  return res;
}

RayHit Engine::ray_fire_bvh8(
    const VolumeData& vd, const double org[3], const double dir[3],
    double max_dist, int32_t exclude_tri_id, int ray_orientation) const {
  RayHit best;
  best.dist = max_dist;
  if (vd.num_tris == 0) return best;

  RayPrecomp ray;
  ray.init(org, dir);
  float t_best_f = (max_dist < INF_D) ? std::nextafter(static_cast<float>(max_dist), INF_F) : INF_F;
  double dummy_det = 0.0;

  if (vd.node_count == 0) {
    for (int32_t p = 0; p < vd.pack_count; ++p) {
      const TriPack8& pk = vol_packs_[vd.pack_offset + p];
      if (ray_orientation == 1)
        intersect_tripack8_exiting(pk, ray, exclude_tri_id, cfg_.neg_hit_tol, best, t_best_f);
      else
        intersect_tripack8_general(pk, ray, exclude_tri_id, ray_orientation, cfg_.neg_hit_tol, best, dummy_det, t_best_f);
    }
    if (best.surf_idx < 0) best.dist = INF_D;
    return best;
  }

  const BVH8Node* nodes = &vol_nodes_[vd.node_offset];
  const TriPack8* packs = &vol_packs_[vd.pack_offset];
  int32_t stack_node[64];
  float stack_dist[64];
  int sp = 0, cur = 0;

  while (true) {
    const BVH8Node& node = nodes[cur];
    alignas(32) float tnear[8];
    uint32_t mask = intersect_bvh8_node(node, ray, t_best_f, tnear);

    if (mask != 0) {
      uint32_t m1 = mask & (mask - 1);
      if (m1 == 0) {
        int k = __builtin_ctz(mask);
        int32_t ch = node.child[k];
        if (ch >= 0) { cur = ch; continue; }
        else if (ch != EMPTY_CHILD) {
          const TriPack8& pk = packs[-(ch + 1)];
          if (ray_orientation == 1)
            intersect_tripack8_exiting(pk, ray, exclude_tri_id, cfg_.neg_hit_tol, best, t_best_f);
          else
            intersect_tripack8_general(pk, ray, exclude_tri_id, ray_orientation, cfg_.neg_hit_tol, best, dummy_det, t_best_f);
        }
      } else if ((m1 & (m1 - 1)) == 0) {
        int k0 = __builtin_ctz(mask);
        int k1 = __builtin_ctz(m1);
        if (tnear[k0] > tnear[k1]) std::swap(k0, k1);
        int32_t c0 = node.child[k0];
        int32_t c1 = node.child[k1];
        float d1 = tnear[k1];
        if (c0 < 0) {
          if (c0 != EMPTY_CHILD) {
            const TriPack8& pk = packs[-(c0 + 1)];
            if (ray_orientation == 1)
              intersect_tripack8_exiting(pk, ray, exclude_tri_id, cfg_.neg_hit_tol, best, t_best_f);
            else
              intersect_tripack8_general(pk, ray, exclude_tri_id, ray_orientation, cfg_.neg_hit_tol, best, dummy_det, t_best_f);
          }
          if (d1 <= t_best_f && c1 != EMPTY_CHILD) {
            if (c1 >= 0) { cur = c1; continue; }
            const TriPack8& pk = packs[-(c1 + 1)];
            if (ray_orientation == 1)
              intersect_tripack8_exiting(pk, ray, exclude_tri_id, cfg_.neg_hit_tol, best, t_best_f);
            else
              intersect_tripack8_general(pk, ray, exclude_tri_id, ray_orientation, cfg_.neg_hit_tol, best, dummy_det, t_best_f);
          }
        } else {
          if (c1 != EMPTY_CHILD && sp < 64) {
            stack_node[sp] = c1; stack_dist[sp] = d1; ++sp;
          }
          cur = c0;
          continue;
        }
      } else {
        int32_t hit_ch[8]; float hit_tn[8]; int n = 0;
        while (mask) {
          int k = __builtin_ctz(mask); mask &= (mask - 1);
          int32_t ch = node.child[k];
          if (ch == EMPTY_CHILD) continue;
          hit_ch[n] = ch; hit_tn[n] = tnear[k]; ++n;
        }
        for (int i = 1; i < n; ++i) {
          int32_t kc = hit_ch[i]; float kt = hit_tn[i]; int j = i - 1;
          while (j >= 0 && hit_tn[j] < kt) { hit_ch[j + 1] = hit_ch[j]; hit_tn[j + 1] = hit_tn[j]; --j; }
          hit_ch[j + 1] = kc; hit_tn[j + 1] = kt;
        }
        int32_t next_node = -1;
        for (int i = n - 1; i >= 0; --i) {
          if (hit_tn[i] > t_best_f) continue;
          int32_t ch = hit_ch[i];
          if (ch < 0 && next_node < 0) {
            const TriPack8& pk = packs[-(ch + 1)];
            if (ray_orientation == 1)
              intersect_tripack8_exiting(pk, ray, exclude_tri_id, cfg_.neg_hit_tol, best, t_best_f);
            else
              intersect_tripack8_general(pk, ray, exclude_tri_id, ray_orientation, cfg_.neg_hit_tol, best, dummy_det, t_best_f);
          } else if (ch >= 0 && next_node < 0) {
            next_node = ch;
          } else if (sp < 64) {
            stack_node[sp] = ch; stack_dist[sp] = hit_tn[i]; ++sp;
          }
        }
        if (next_node >= 0) { cur = next_node; continue; }
      }
    }

    bool popped = false;
    while (sp > 0) {
      --sp;
      if (stack_dist[sp] > t_best_f) continue;
      int32_t ch = stack_node[sp];
      if (ch < 0) {
        const TriPack8& pk = packs[-(ch + 1)];
        if (ray_orientation == 1)
          intersect_tripack8_exiting(pk, ray, exclude_tri_id, cfg_.neg_hit_tol, best, t_best_f);
        else
          intersect_tripack8_general(pk, ray, exclude_tri_id, ray_orientation, cfg_.neg_hit_tol, best, dummy_det, t_best_f);
      } else { cur = ch; popped = true; break; }
    }
    if (!popped) break;
  }

  if (best.surf_idx < 0) best.dist = INF_D;
  return best;
}

RayHit Engine::ray_fire(
    int32_t vol_idx, const double org[3], const double dir[3],
    double max_dist, int32_t exclude_tri_id, int ray_orientation) const {
  if (max_dist < INF_D && ray_orientation == 1 && can_short_circuit(vol_idx, org, max_dist)) {
    RayHit res;
    res.short_circuited = true;
    return res;
  }
  const VolumeData& vd = volumes_[vol_idx];
  if (vd.accel_type == VolumeAccelType::CONVEX_PLANES) {
    return ray_fire_convex(vd, org, dir, max_dist, exclude_tri_id, ray_orientation);
  }
  return ray_fire_bvh8(vd, org, dir, max_dist, exclude_tri_id, ray_orientation);
}

int Engine::point_in_volume_convex(const VolumeData& vd, const double xyz[3]) const {
  for (int p = 0; p < vd.plane_pack_count; ++p) {
    const PlanePack8& pk = plane_packs_[vd.plane_pack_offset + p];
    for (int lane = 0; lane < pk.count; ++lane) {
      if (pk.nx[lane] * xyz[0] + pk.ny[lane] * xyz[1] + pk.nz[lane] * xyz[2] - pk.d[lane] > 0.0)
        return 0;
    }
  }
  return 1;
}

int Engine::point_in_volume(
    int32_t vol_idx, const double xyz[3], const double* uvw) const {
  const VolumeData& vd = volumes_[vol_idx];
  if (vd.has_inscribed_sphere) {
    double dx = xyz[0] - vd.ins_center[0];
    double dy = xyz[1] - vd.ins_center[1];
    double dz = xyz[2] - vd.ins_center[2];
    if (dx * dx + dy * dy + dz * dz < vd.ins_radius * vd.ins_radius) return 1;
  }
  if (csdf_enabled_) {
    const int ix = static_cast<int>((xyz[0] - csdf_min_[0]) * csdf_inv_dx_[0]);
    const int iy = static_cast<int>((xyz[1] - csdf_min_[1]) * csdf_inv_dx_[1]);
    const int iz = static_cast<int>((xyz[2] - csdf_min_[2]) * csdf_inv_dx_[2]);
    if (static_cast<unsigned>(ix) < static_cast<unsigned>(csdf_nx_) &&
        static_cast<unsigned>(iy) < static_cast<unsigned>(csdf_ny_) &&
        static_cast<unsigned>(iz) < static_cast<unsigned>(csdf_nz_)) {
      const CSDFVoxel v = csdf_voxels_[(iz * csdf_ny_ + iy) * csdf_nx_ + ix];
      if (v.vol_idx >= 0) return (v.vol_idx == vol_idx) ? 1 : 0;
    }
  }

  if (vd.num_tris == 0) return 0;
  if (!vd.is_implicit_complement) {
    if (xyz[0] < vd.bbox_min[0] || xyz[0] > vd.bbox_max[0] ||
        xyz[1] < vd.bbox_min[1] || xyz[1] > vd.bbox_max[1] ||
        xyz[2] < vd.bbox_min[2] || xyz[2] > vd.bbox_max[2]) {
      return 0;
    }
    if (vd.accel_type == VolumeAccelType::CONVEX_PLANES) {
      return point_in_volume_convex(vd, xyz);
    }
  }

  double dir[3] = {0.5773502691896257, 0.5773502691896257, 0.5773502691896257};
  if (uvw) { dir[0] = uvw[0]; dir[1] = uvw[1]; dir[2] = uvw[2]; }

  RayHit best;
  RayPrecomp ray;
  ray.init(xyz, dir);
  float t_best_f = INF_F;
  double hit_det = 0.0;

  if (vd.node_count == 0) {
    for (int32_t p = 0; p < vd.pack_count; ++p) {
      intersect_tripack8_general(vol_packs_[vd.pack_offset + p], ray, -1, 0, 0.0, best, hit_det, t_best_f);
    }
  } else {
    const BVH8Node* nodes = &vol_nodes_[vd.node_offset];
    const TriPack8* packs = &vol_packs_[vd.pack_offset];
    int32_t stack_node[64]; float stack_dist[64]; int sp = 0, cur = 0;
    while (true) {
      const BVH8Node& node = nodes[cur];
      alignas(32) float tnear[8];
      uint32_t mask = intersect_bvh8_node(node, ray, t_best_f, tnear);
      int32_t next_node = -1;
      if (mask) {
        int32_t hit_ch[8]; float hit_tn[8]; int n = 0;
        while (mask) {
          int k = __builtin_ctz(mask); mask &= (mask - 1);
          int32_t ch = node.child[k];
          if (ch == EMPTY_CHILD) continue;
          hit_ch[n] = ch; hit_tn[n] = tnear[k]; ++n;
        }
        for (int i = 1; i < n; ++i) {
          int32_t kc = hit_ch[i]; float kt = hit_tn[i]; int j = i - 1;
          while (j >= 0 && hit_tn[j] < kt) { hit_ch[j + 1] = hit_ch[j]; hit_tn[j + 1] = hit_tn[j]; --j; }
          hit_ch[j + 1] = kc; hit_tn[j + 1] = kt;
        }
        for (int i = n - 1; i >= 0; --i) {
          if (hit_tn[i] > t_best_f) continue;
          int32_t ch = hit_ch[i];
          if (ch < 0 && next_node < 0)
            intersect_tripack8_general(packs[-(ch + 1)], ray, -1, 0, 0.0, best, hit_det, t_best_f);
          else if (ch >= 0 && next_node < 0) next_node = ch;
          else if (sp < 64) { stack_node[sp] = ch; stack_dist[sp] = hit_tn[i]; ++sp; }
        }
      }
      if (next_node >= 0) { cur = next_node; continue; }
      bool popped = false;
      while (sp > 0) {
        --sp;
        if (stack_dist[sp] > t_best_f) continue;
        int32_t ch = stack_node[sp];
        if (ch < 0) intersect_tripack8_general(packs[-(ch + 1)], ray, -1, 0, 0.0, best, hit_det, t_best_f);
        else { cur = ch; popped = true; break; }
      }
      if (!popped) break;
    }
  }
  return (best.surf_idx >= 0 && hit_det > 0.0) ? 1 : 0;
}

int32_t Engine::find_volume_ray(const double xyz[3], const double dir[3]) const {
  if (global_nodes_.empty()) return implicit_complement_idx_;

  RayPrecomp ray;
  ray.init(xyz, dir);
  double best_dist = INF_D;
  int32_t best_vol = -1;
  float t_best_f = INF_F;

  int32_t stack_node[64]; float stack_dist[64]; int sp = 0, cur = 0;

  while (true) {
    const BVH8Node& node = global_nodes_[cur];
    alignas(32) float tnear[8];
    uint32_t mask = intersect_bvh8_node(node, ray, t_best_f, tnear);
    int32_t next_node = -1;
    if (mask) {
      int32_t hit_ch[8]; float hit_tn[8]; int n = 0;
      while (mask) {
        int k = __builtin_ctz(mask); mask &= (mask - 1);
        int32_t ch = node.child[k];
        if (ch == EMPTY_CHILD) continue;
        hit_ch[n] = ch; hit_tn[n] = tnear[k]; ++n;
      }
      for (int i = 1; i < n; ++i) {
        int32_t kc = hit_ch[i]; float kt = hit_tn[i]; int j = i - 1;
        while (j >= 0 && hit_tn[j] < kt) { hit_ch[j + 1] = hit_ch[j]; hit_tn[j + 1] = hit_tn[j]; --j; }
        hit_ch[j + 1] = kc; hit_tn[j + 1] = kt;
      }
      for (int i = n - 1; i >= 0; --i) {
        if (hit_tn[i] > t_best_f) continue;
        int32_t ch = hit_ch[i];
        if (ch < 0 && next_node < 0)
          intersect_global_pack8(global_packs_[-(ch + 1)], ray, best_dist, best_vol, t_best_f);
        else if (ch >= 0 && next_node < 0) next_node = ch;
        else if (sp < 64) { stack_node[sp] = ch; stack_dist[sp] = hit_tn[i]; ++sp; }
      }
    }
    if (next_node >= 0) { cur = next_node; continue; }
    bool popped = false;
    while (sp > 0) {
      --sp;
      if (stack_dist[sp] > t_best_f) continue;
      int32_t ch = stack_node[sp];
      if (ch < 0) intersect_global_pack8(global_packs_[-(ch + 1)], ray, best_dist, best_vol, t_best_f);
      else { cur = ch; popped = true; break; }
    }
    if (!popped) break;
  }

  return (best_vol >= 0) ? best_vol : implicit_complement_idx_;
}

int32_t Engine::find_volume(const double xyz[3], const double* uvw) const {
  if (csdf_enabled_) {
    const int ix = static_cast<int>((xyz[0] - csdf_min_[0]) * csdf_inv_dx_[0]);
    const int iy = static_cast<int>((xyz[1] - csdf_min_[1]) * csdf_inv_dx_[1]);
    const int iz = static_cast<int>((xyz[2] - csdf_min_[2]) * csdf_inv_dx_[2]);
    if (static_cast<unsigned>(ix) < static_cast<unsigned>(csdf_nx_) &&
        static_cast<unsigned>(iy) < static_cast<unsigned>(csdf_ny_) &&
        static_cast<unsigned>(iz) < static_cast<unsigned>(csdf_nz_)) {
      const CSDFVoxel v = csdf_voxels_[(iz * csdf_ny_ + iy) * csdf_nx_ + ix];
      if (v.vol_idx >= 0) return v.vol_idx;
    }
  }

  double dir[3] = {0.5773502691896257, 0.5773502691896257, 0.5773502691896257};
  if (uvw) { dir[0] = uvw[0]; dir[1] = uvw[1]; dir[2] = uvw[2]; }
  int32_t vol = find_volume_ray(xyz, dir);
  if (vol >= 0) return vol;

  static constexpr double dir2[3] = {0.3713906763541037, 0.7427813527082074, 0.5570860145311556};
  return find_volume_ray(xyz, dir2);
}

void Engine::get_normal(
    int32_t surf_idx, const double xyz[3], double normal_out[3], int32_t last_tri_id) const {
  if (last_tri_id >= 0 && last_tri_id < static_cast<int32_t>(tri_normals_.size()) &&
      tri_normals_[last_tri_id].surf_idx == surf_idx) {
    const auto& tn = tri_normals_[last_tri_id];
    normal_out[0] = tn.nx; normal_out[1] = tn.ny; normal_out[2] = tn.nz;
    return;
  }
  int32_t nearest_tid = -1;
  closest_dist2_global(xyz, &nearest_tid);
  if (nearest_tid >= 0 && nearest_tid < static_cast<int32_t>(tri_normals_.size())) {
    const auto& tn = tri_normals_[nearest_tid];
    normal_out[0] = tn.nx; normal_out[1] = tn.ny; normal_out[2] = tn.nz;
    return;
  }
  normal_out[0] = 0.0; normal_out[1] = 0.0; normal_out[2] = 1.0;
}

double Engine::ray_fire_surface(
    int32_t surf_idx, const double org[3], const double dir[3]) const {
  const auto& sd = surfaces_[surf_idx];
  int32_t parent_v = (sd.fwd_vol_idx >= 0) ? sd.fwd_vol_idx : sd.bwd_vol_idx;
  if (parent_v < 0) return INF_D;
  const VolumeData& vd = volumes_[parent_v];
  RayPrecomp ray;
  ray.init(org, dir);
  double best_dist = INF_D;
  const int kx = ray.kx, ky = ray.ky, kz = ray.kz;
  for (int32_t p = 0; p < vd.pack_count; ++p) {
    const TriPack8& pk = vol_packs_[vd.pack_offset + p];
    for (int i = 0; i < pk.count; ++i) {
      if (pk.surf_idx[i] != surf_idx) continue;
      double az = pk.v[0][kz][i] - ray.oz_p;
      double ax = std::fma(-ray.sx, az, pk.v[0][kx][i] - ray.ox_p);
      double ay = std::fma(-ray.sy, az, pk.v[0][ky][i] - ray.oy_p);
      double bz = pk.v[1][kz][i] - ray.oz_p;
      double bx = std::fma(-ray.sx, bz, pk.v[1][kx][i] - ray.ox_p);
      double by = std::fma(-ray.sy, bz, pk.v[1][ky][i] - ray.oy_p);
      double cz = pk.v[2][kz][i] - ray.oz_p;
      double cx = std::fma(-ray.sx, cz, pk.v[2][kx][i] - ray.ox_p);
      double cy = std::fma(-ray.sy, cz, pk.v[2][ky][i] - ray.oy_p);
      double U = (bx * cy) - (by * cx);
      double V = (cx * ay) - (cy * ax);
      double W = (ax * by) - (ay * bx);
      if (!((U >= 0.0 && V >= 0.0 && W >= 0.0) || (U <= 0.0 && V <= 0.0 && W <= 0.0))) continue;
      double det = U + V + W;
      if (det == 0.0) continue;
      double t = ((U * az + V * bz + W * cz) * ray.sz) / det;
      if (t >= 0.0 && t < best_dist) best_dist = t;
    }
  }
  return best_dist;
}

void Engine::ray_fire_batch(
    int64_t n_rays,
    const int32_t* vol_indices,
    const double* origins,
    const double* directions,
    const double* max_dists,
    double* out_dists,
    int32_t* out_surfs,
    int32_t* out_next_vols,
    int32_t* out_tri_ids) const {
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n_rays; ++i) {
    double md = max_dists ? max_dists[i] : INF_D;
    RayHit h = ray_fire(vol_indices[i], &origins[3 * i], &directions[3 * i], md, -1, 1);
    out_dists[i] = h.dist;
    out_surfs[i] = h.surf_idx;
    out_next_vols[i] = h.next_vol_idx;
    if (out_tri_ids) out_tri_ids[i] = h.tri_id;
  }
}

void Engine::find_volume_batch(
    int64_t n_pts,
    const double* points,
    const double* dirs,
    int32_t* out_vols) const {
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n_pts; ++i) {
    const double* d = dirs ? &dirs[3 * i] : nullptr;
    out_vols[i] = find_volume(&points[3 * i], d);
  }
}

int32_t Engine::resolve_next_volume(
    int32_t surf_idx,
    int32_t curr_vol_idx,
    const double hit_pt[3],
    const double dir[3]) const {
  int32_t nv = next_volume(surf_idx, curr_vol_idx);
  if (nv >= 0) return nv;
  // Non-conformal fallback: nudge slightly past surface along dir and resolve via CSDF + Global BVH8
  double scale = (curr_vol_idx >= 0 && curr_vol_idx < num_volumes()) ? volumes_[curr_vol_idx].diag_scale : 1.0;
  double eps = 1e-8 * std::max(scale, 1.0);
  double probe[3] = {hit_pt[0] + eps * dir[0], hit_pt[1] + eps * dir[1], hit_pt[2] + eps * dir[2]};
  return find_volume(probe, dir);
}

double Engine::measure_volume(int32_t vol_idx) const {
  if (vol_idx < 0 || vol_idx >= num_volumes()) return 0.0;
  const VolumeData& vd = volumes_[vol_idx];
  if (vd.is_implicit_complement || vd.num_tris == 0) return 0.0;
  double sum6 = 0.0;
  for (int32_t p = 0; p < vd.pack_count; ++p) {
    const TriPack8& pk = vol_packs_[vd.pack_offset + p];
    for (int i = 0; i < pk.count; ++i) {
      double ax = pk.v[0][0][i], ay = pk.v[0][1][i], az = pk.v[0][2][i];
      double bx = pk.v[1][0][i] - ax, by = pk.v[1][1][i] - ay, bz = pk.v[1][2][i] - az;
      double cx = pk.v[2][0][i] - ax, cy = pk.v[2][1][i] - ay, cz = pk.v[2][2][i] - az;
      double cross_x = by * cz - bz * cy;
      double cross_y = bz * cx - bx * cz;
      double cross_z = bx * cy - by * cx;
      sum6 += ax * cross_x + ay * cross_y + az * cross_z;
    }
  }
  return sum6 / 6.0;
}

double Engine::measure_area(int32_t surf_idx) const {
  if (surf_idx < 0 || surf_idx >= num_surfaces()) return 0.0;
  double sum2 = 0.0;
  for (const auto& pk : global_packs_) {
    for (int i = 0; i < pk.count; ++i) {
      if (pk.surf_idx[i] != surf_idx) continue;
      double bx = pk.v[1][0][i] - pk.v[0][0][i];
      double by = pk.v[1][1][i] - pk.v[0][1][i];
      double bz = pk.v[1][2][i] - pk.v[0][2][i];
      double cx = pk.v[2][0][i] - pk.v[0][0][i];
      double cy = pk.v[2][1][i] - pk.v[0][1][i];
      double cz = pk.v[2][2][i] - pk.v[0][2][i];
      double nx = by * cz - bz * cy;
      double ny = bz * cx - bx * cz;
      double nz = bx * cy - by * cx;
      sum2 += std::sqrt(nx * nx + ny * ny + nz * nz);
    }
  }
  return 0.5 * sum2;
}

} // namespace aethermc
