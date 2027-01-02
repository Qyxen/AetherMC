#include "aethermc/asd.hpp"
#include "aethermc/aethermc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace aethermc {

namespace {

constexpr double INF_D = std::numeric_limits<double>::infinity();
constexpr float INF_F = std::numeric_limits<float>::infinity();
constexpr int32_t EMPTY_CHILD = std::numeric_limits<int32_t>::min();
constexpr double PI = 3.14159265358979323846;

struct AABB64 {
  double lo[3] = {INF_D, INF_D, INF_D};
  double hi[3] = {-INF_D, -INF_D, -INF_D};
  void expand(const double p[3]) {
    for (int a = 0; a < 3; ++a) {
      if (p[a] < lo[a]) lo[a] = p[a];
      if (p[a] > hi[a]) hi[a] = p[a];
    }
  }
  void expand(const AABB64& b) {
    for (int a = 0; a < 3; ++a) {
      if (b.lo[a] < lo[a]) lo[a] = b.lo[a];
      if (b.hi[a] > hi[a]) hi[a] = b.hi[a];
    }
  }
  double area() const {
    double dx = std::max(0.0, hi[0] - lo[0]);
    double dy = std::max(0.0, hi[1] - lo[1]);
    double dz = std::max(0.0, hi[2] - lo[2]);
    return dx * dy + dy * dz + dz * dx;
  }
};

struct PrimBox {
  AABB64 bb;
  double c[3];
  int32_t orig_idx;
};

struct BinNode {
  AABB64 bb;
  int32_t left = -1, right = -1, first = 0, count = 0;
  bool is_leaf() const { return count > 0; }
};

int32_t build_bin_bvh(std::vector<BinNode>& nodes, std::vector<PrimBox>& prims, int32_t first, int32_t count) {
  int32_t idx = static_cast<int32_t>(nodes.size());
  nodes.emplace_back();
  AABB64 bb, cb;
  for (int32_t i = first; i < first + count; ++i) {
    bb.expand(prims[i].bb);
    cb.expand(prims[i].c);
  }
  nodes[idx].bb = bb;
  if (count <= 8) {
    nodes[idx].first = first;
    nodes[idx].count = count;
    return idx;
  }

  constexpr int NB = 12;
  int best_ax = -1, best_sp = -1;
  double best_cost = INF_D;
  for (int ax = 0; ax < 3; ++ax) {
    double ext = cb.hi[ax] - cb.lo[ax];
    if (ext <= 1e-15) continue;
    AABB64 bbb[NB];
    int bc[NB] = {};
    double sc = NB / ext;
    for (int32_t i = first; i < first + count; ++i) {
      int b = std::clamp(static_cast<int>((prims[i].c[ax] - cb.lo[ax]) * sc), 0, NB - 1);
      bc[b]++;
      bbb[b].expand(prims[i].bb);
    }
    double la[NB - 1];
    int lc[NB - 1];
    AABB64 cur;
    int cc = 0;
    for (int b = 0; b < NB - 1; ++b) {
      cc += bc[b];
      if (bc[b]) cur.expand(bbb[b]);
      lc[b] = cc;
      la[b] = cur.area();
    }
    cur = AABB64{};
    cc = 0;
    for (int b = NB - 1; b > 0; --b) {
      cc += bc[b];
      if (bc[b]) cur.expand(bbb[b]);
      if (lc[b - 1] == 0 || cc == 0) continue;
      double cost = la[b - 1] * ((lc[b - 1] + 7) / 8) + cur.area() * ((cc + 7) / 8);
      if (cost < best_cost) {
        best_cost = cost;
        best_ax = ax;
        best_sp = b;
      }
    }
  }

  int32_t mid = first + count / 2;
  if (best_ax >= 0) {
    double cmin = cb.lo[best_ax], sc = NB / (cb.hi[best_ax] - cmin);
    auto it = std::partition(prims.begin() + first, prims.begin() + first + count, [&](const PrimBox& p) {
      return std::clamp(static_cast<int>((p.c[best_ax] - cmin) * sc), 0, NB - 1) < best_sp;
    });
    mid = static_cast<int32_t>(it - prims.begin());
    if (mid == first || mid == first + count) mid = first + count / 2;
  } else {
    int ax = 0;
    if (cb.hi[1] - cb.lo[1] > cb.hi[0] - cb.lo[0]) ax = 1;
    if (cb.hi[2] - cb.lo[2] > cb.hi[ax] - cb.lo[ax]) ax = 2;
    std::nth_element(prims.begin() + first, prims.begin() + mid, prims.begin() + first + count,
                     [ax](const PrimBox& a, const PrimBox& b) { return a.c[ax] < b.c[ax]; });
  }
  int32_t l = build_bin_bvh(nodes, prims, first, mid - first);
  int32_t r = build_bin_bvh(nodes, prims, mid, first + count - mid);
  nodes[idx].left = l;
  nodes[idx].right = r;
  return idx;
}

template <typename EmitLeaf>
int32_t collapse_asd_bvh8(
    const std::vector<BinNode>& bn, int32_t root,
    std::vector<ASDBVH8Node>& out, double pad, EmitLeaf&& emit_leaf) {
  int32_t idx = static_cast<int32_t>(out.size());
  out.emplace_back();
  std::vector<int32_t> ch;
  if (bn[root].is_leaf()) {
    ch.push_back(root);
  } else {
    ch.push_back(bn[root].left);
    ch.push_back(bn[root].right);
    while (ch.size() < 8) {
      int best = -1;
      double ba = -1.0;
      for (size_t i = 0; i < ch.size(); ++i) {
        if (!bn[ch[i]].is_leaf() && bn[ch[i]].bb.area() > ba) {
          ba = bn[ch[i]].bb.area();
          best = static_cast<int>(i);
        }
      }
      if (best < 0) break;
      int32_t e = ch[best];
      ch[best] = bn[e].left;
      ch.push_back(bn[e].right);
    }
  }

  ASDBVH8Node tmp{};
  for (int k = 0; k < 8; ++k) {
    tmp.min_x[k] = INF_F; tmp.max_x[k] = -INF_F;
    tmp.min_y[k] = INF_F; tmp.max_y[k] = -INF_F;
    tmp.min_z[k] = INF_F; tmp.max_z[k] = -INF_F;
    tmp.child[k] = EMPTY_CHILD;
  }
  for (size_t k = 0; k < ch.size(); ++k) {
    const BinNode& cn = bn[ch[k]];
    tmp.min_x[k] = std::nextafter(static_cast<float>(cn.bb.lo[0] - pad), -INF_F);
    tmp.max_x[k] = std::nextafter(static_cast<float>(cn.bb.hi[0] + pad), INF_F);
    tmp.min_y[k] = std::nextafter(static_cast<float>(cn.bb.lo[1] - pad), -INF_F);
    tmp.max_y[k] = std::nextafter(static_cast<float>(cn.bb.hi[1] + pad), INF_F);
    tmp.min_z[k] = std::nextafter(static_cast<float>(cn.bb.lo[2] - pad), -INF_F);
    tmp.max_z[k] = std::nextafter(static_cast<float>(cn.bb.hi[2] + pad), INF_F);
    if (cn.is_leaf()) {
      tmp.child[k] = -(emit_leaf(cn.first, cn.count) + 1);
    } else {
      tmp.child[k] = collapse_asd_bvh8(bn, ch[k], out, pad, emit_leaf);
    }
  }
  out[idx] = tmp;
  return idx;
}

struct ASDRay {
  float inv_dx, inv_dy, inv_dz;
  float neg_ox_ix, neg_oy_iy, neg_oz_iz;
  void init(const double o[3], const double d[3]) {
    auto si = [](double v) -> float {
      return std::abs(v) < 1e-30 ? (v < 0.0 ? -1e30f : 1e30f) : static_cast<float>(1.0 / v);
    };
    inv_dx = si(d[0]); inv_dy = si(d[1]); inv_dz = si(d[2]);
    neg_ox_ix = -static_cast<float>(o[0]) * inv_dx;
    neg_oy_iy = -static_cast<float>(o[1]) * inv_dy;
    neg_oz_iz = -static_cast<float>(o[2]) * inv_dz;
  }
};

static inline uint32_t intersect_asd_node(
    const ASDBVH8Node& n, const ASDRay& r, float t_best_f, float tnear_out[8]) {
#if defined(__AVX2__)
  __m256 vix = _mm256_set1_ps(r.inv_dx), viy = _mm256_set1_ps(r.inv_dy), viz = _mm256_set1_ps(r.inv_dz);
  __m256 vnx = _mm256_set1_ps(r.neg_ox_ix), vny = _mm256_set1_ps(r.neg_oy_iy), vnz = _mm256_set1_ps(r.neg_oz_iz);
  __m256 tx0 = _mm256_fmadd_ps(_mm256_load_ps(n.min_x), vix, vnx);
  __m256 tx1 = _mm256_fmadd_ps(_mm256_load_ps(n.max_x), vix, vnx);
  __m256 ty0 = _mm256_fmadd_ps(_mm256_load_ps(n.min_y), viy, vny);
  __m256 ty1 = _mm256_fmadd_ps(_mm256_load_ps(n.max_y), viy, vny);
  __m256 tz0 = _mm256_fmadd_ps(_mm256_load_ps(n.min_z), viz, vnz);
  __m256 tz1 = _mm256_fmadd_ps(_mm256_load_ps(n.max_z), viz, vnz);
  __m256 tnear = _mm256_max_ps(_mm256_max_ps(_mm256_min_ps(tx0, tx1), _mm256_min_ps(ty0, ty1)),
                               _mm256_max_ps(_mm256_min_ps(tz0, tz1), _mm256_set1_ps(-1e-4f)));
  __m256 tfar = _mm256_min_ps(
      _mm256_add_ps(_mm256_mul_ps(_mm256_min_ps(_mm256_min_ps(_mm256_max_ps(tx0, tx1), _mm256_max_ps(ty0, ty1)),
                                                _mm256_max_ps(tz0, tz1)),
                                  _mm256_set1_ps(1.00001f)), _mm256_set1_ps(1e-4f)),
      _mm256_set1_ps(t_best_f));
  _mm256_storeu_ps(tnear_out, tnear);
  return static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(tnear, tfar, _CMP_LE_OQ)));
#else
  uint32_t mask = 0;
  for (int k = 0; k < 8; ++k) {
    float tx0 = n.min_x[k] * r.inv_dx + r.neg_ox_ix;
    float tx1 = n.max_x[k] * r.inv_dx + r.neg_ox_ix;
    float ty0 = n.min_y[k] * r.inv_dy + r.neg_oy_iy;
    float ty1 = n.max_y[k] * r.inv_dy + r.neg_oy_iy;
    float tz0 = n.min_z[k] * r.inv_dz + r.neg_oz_iz;
    float tz1 = n.max_z[k] * r.inv_dz + r.neg_oz_iz;
    float tn = std::max({std::min(tx0, tx1), std::min(ty0, ty1), std::min(tz0, tz1), -1e-4f});
    float tf = std::min(std::min({std::max(tx0, tx1), std::max(ty0, ty1), std::max(tz0, tz1)}) * 1.00001f + 1e-4f, t_best_f);
    tnear_out[k] = tn;
    if (tn <= tf) mask |= (1u << k);
  }
  return mask;
#endif
}

template <typename LeafFn>
void traverse_asd_bvh8(
    const ASDBVH8Node* nodes, int32_t node_cnt,
    const ASDRay& ray, float& t_best_f, LeafFn&& on_leaf) {
  if (node_cnt <= 0) return;
  int32_t sn[64];
  float sd[64];
  int sp = 0, cur = 0;
  while (true) {
    const ASDBVH8Node& node = nodes[cur];
    alignas(32) float tnear[8];
    uint32_t mask = intersect_asd_node(node, ray, t_best_f, tnear);
    if (mask) {
      uint32_t m1 = mask & (mask - 1);
      if (m1 == 0) {
        int k = __builtin_ctz(mask);
        int32_t ch = node.child[k];
        if (ch >= 0) { cur = ch; continue; }
        else if (ch != EMPTY_CHILD) on_leaf(-(ch + 1));
      } else if ((m1 & (m1 - 1)) == 0) {
        int k0 = __builtin_ctz(mask), k1 = __builtin_ctz(m1);
        if (tnear[k0] > tnear[k1]) std::swap(k0, k1);
        int32_t c0 = node.child[k0], c1 = node.child[k1];
        float d1 = tnear[k1];
        if (c0 < 0) {
          if (c0 != EMPTY_CHILD) on_leaf(-(c0 + 1));
          if (d1 <= t_best_f && c1 != EMPTY_CHILD) {
            if (c1 >= 0) { cur = c1; continue; }
            on_leaf(-(c1 + 1));
          }
        } else {
          if (c1 != EMPTY_CHILD && sp < 64) { sn[sp] = c1; sd[sp] = d1; ++sp; }
          cur = c0;
          continue;
        }
      } else {
        int32_t hc[8]; float ht[8]; int n = 0;
        while (mask) {
          int k = __builtin_ctz(mask); mask &= (mask - 1);
          int32_t ch = node.child[k];
          if (ch != EMPTY_CHILD) { hc[n] = ch; ht[n] = tnear[k]; ++n; }
        }
        for (int i = 1; i < n; ++i) {
          int32_t kc = hc[i]; float kt = ht[i]; int j = i - 1;
          while (j >= 0 && ht[j] < kt) { hc[j + 1] = hc[j]; ht[j + 1] = ht[j]; --j; }
          hc[j + 1] = kc; ht[j + 1] = kt;
        }
        int32_t next_node = -1;
        for (int i = n - 1; i >= 0; --i) {
          if (ht[i] > t_best_f) continue;
          int32_t ch = hc[i];
          if (ch < 0 && next_node < 0) on_leaf(-(ch + 1));
          else if (ch >= 0 && next_node < 0) next_node = ch;
          else if (sp < 64) { sn[sp] = ch; sd[sp] = ht[i]; ++sp; }
        }
        if (next_node >= 0) { cur = next_node; continue; }
      }
    }
    bool popped = false;
    while (sp > 0) {
      --sp;
      if (sd[sp] > t_best_f) continue;
      int32_t ch = sn[sp];
      if (ch < 0) on_leaf(-(ch + 1));
      else { cur = ch; popped = true; break; }
    }
    if (!popped) break;
  }
}

bool solve_4x4(double A[4][4], double b[4], double x[4]) {
  for (int i = 0; i < 4; ++i) {
    int piv = i;
    for (int r = i + 1; r < 4; ++r)
      if (std::abs(A[r][i]) > std::abs(A[piv][i])) piv = r;
    if (std::abs(A[piv][i]) < 1e-18) return false;
    if (piv != i) {
      for (int c = i; c < 4; ++c) std::swap(A[i][c], A[piv][c]);
      std::swap(b[i], b[piv]);
    }
    for (int r = i + 1; r < 4; ++r) {
      double f = A[r][i] / A[i][i];
      for (int c = i; c < 4; ++c) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  for (int i = 3; i >= 0; --i) {
    double s = b[i];
    for (int c = i + 1; c < 4; ++c) s -= A[i][c] * x[c];
    x[i] = s / A[i][i];
  }
  return true;
}

bool solve_3x3(double A[3][3], double b[3], double x[3]) {
  for (int i = 0; i < 3; ++i) {
    int piv = i;
    for (int r = i + 1; r < 3; ++r)
      if (std::abs(A[r][i]) > std::abs(A[piv][i])) piv = r;
    if (std::abs(A[piv][i]) < 1e-18) return false;
    if (piv != i) {
      for (int c = i; c < 3; ++c) std::swap(A[i][c], A[piv][c]);
      std::swap(b[i], b[piv]);
    }
    for (int r = i + 1; r < 3; ++r) {
      double f = A[r][i] / A[i][i];
      for (int c = i; c < 3; ++c) A[r][c] -= f * A[i][c];
      b[r] -= f * b[i];
    }
  }
  for (int i = 2; i >= 0; --i) {
    double s = b[i];
    for (int c = i + 1; c < 3; ++c) s -= A[i][c] * x[c];
    x[i] = s / A[i][i];
  }
  return true;
}

void sym_eigen_3x3(const double C_in[3][3], double evals[3], double evecs[3][3]) {
  double A[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      A[i][j] = C_in[i][j];
      evecs[i][j] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (int iter = 0; iter < 32; ++iter) {
    int p = 0, q = 1;
    double best = std::abs(A[0][1]);
    if (std::abs(A[0][2]) > best) { best = std::abs(A[0][2]); p = 0; q = 2; }
    if (std::abs(A[1][2]) > best) { best = std::abs(A[1][2]); p = 1; q = 2; }
    if (best <= 1e-18) break;
    double app = A[p][p], aqq = A[q][q], apq = A[p][q];
    double tau = (aqq - app) / (2.0 * apq);
    double t = (tau >= 0.0)
        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    double c = 1.0 / std::sqrt(1.0 + t * t);
    double s = t * c;
    double v_tau = s / (1.0 + c);
    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = A[q][p] = 0.0;
    for (int r = 0; r < 3; ++r) {
      if (r != p && r != q) {
        double arp = A[r][p], arq = A[r][q];
        A[r][p] = A[p][r] = arp - s * (arq + v_tau * arp);
        A[r][q] = A[q][r] = arq + s * (arp - v_tau * arq);
      }
      double vrp = evecs[r][p], vrq = evecs[r][q];
      evecs[r][p] = c * vrp - s * vrq;
      evecs[r][q] = s * vrp + c * vrq;
    }
  }
  int ord[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i)
    for (int j = i + 1; j < 3; ++j)
      if (A[ord[j]][ord[j]] < A[ord[i]][ord[i]]) std::swap(ord[i], ord[j]);
  double tmp_vecs[3][3];
  for (int k = 0; k < 3; ++k) {
    evals[k] = A[ord[k]][ord[k]];
    for (int r = 0; r < 3; ++r) tmp_vecs[r][k] = evecs[r][ord[k]];
  }
  for (int r = 0; r < 3; ++r)
    for (int k = 0; k < 3; ++k) evecs[r][k] = tmp_vecs[r][k];
}

void orthonormal_basis_from_axis(const double u[3], double e1[3], double e2[3]) {
  double a[3] = {
      (std::abs(u[0]) < 0.8) ? 1.0 : 0.0,
      (std::abs(u[0]) < 0.8) ? 0.0 : 1.0,
      0.0,
  };
  double d = a[0] * u[0] + a[1] * u[1] + a[2] * u[2];
  e1[0] = a[0] - d * u[0];
  e1[1] = a[1] - d * u[1];
  e1[2] = a[2] - d * u[2];
  double l1 = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
  e1[0] /= l1; e1[1] /= l1; e1[2] /= l1;
  e2[0] = u[1] * e1[2] - u[2] * e1[1];
  e2[1] = u[2] * e1[0] - u[0] * e1[2];
  e2[2] = u[0] * e1[1] - u[1] * e1[0];
}

bool fit_circle_2d_centered(
    const std::vector<std::pair<double, double>>& pts,
    double& cx_out, double& cy_out, double& r_out, double& max_res_out) {
  if (pts.size() < 4) return false;
  double mx = 0.0, my = 0.0;
  for (const auto& p : pts) { mx += p.first; my += p.second; }
  mx /= static_cast<double>(pts.size());
  my /= static_cast<double>(pts.size());

  double A[3][3] = {}, b[3] = {}, sol[3] = {};
  for (const auto& p : pts) {
    double x = p.first - mx, y = p.second - my;
    double row[3] = {2.0 * x, 2.0 * y, 1.0};
    double rhs = x * x + y * y;
    for (int r = 0; r < 3; ++r) {
      b[r] += row[r] * rhs;
      for (int c = 0; c < 3; ++c) A[r][c] += row[r] * row[c];
    }
  }
  if (!solve_3x3(A, b, sol)) return false;
  double cx = sol[0], cy = sol[1];
  double r2 = sol[2] + cx * cx + cy * cy;
  if (r2 <= 0.0) return false;
  double R = std::sqrt(r2);

  // Gauss-Newton Euclidean residual polish (converges to machine precision even on partial arcs)
  for (int it = 0; it < 5; ++it) {
    double JtJ[3][3] = {}, Jtr[3] = {}, step[3] = {};
    for (const auto& p : pts) {
      double dx = (p.first - mx) - cx;
      double dy = (p.second - my) - cy;
      double d = std::sqrt(dx * dx + dy * dy);
      if (d <= 1e-18) continue;
      double err = d - R;
      double j[3] = {-dx / d, -dy / d, -1.0};
      for (int r = 0; r < 3; ++r) {
        Jtr[r] -= j[r] * err;
        for (int c = 0; c < 3; ++c) JtJ[r][c] += j[r] * j[c];
      }
    }
    if (!solve_3x3(JtJ, Jtr, step)) break;
    if (std::abs(step[2]) > 0.25 * R) break;
    cx += step[0]; cy += step[1]; R += step[2];
    if (R <= 0.0) return false;
    if (step[0] * step[0] + step[1] * step[1] + step[2] * step[2] < 1e-26 * R * R) break;
  }

  double max_res = 0.0;
  for (const auto& p : pts) {
    double dx = (p.first - mx) - cx;
    double dy = (p.second - my) - cy;
    max_res = std::max(max_res, std::abs(std::sqrt(dx * dx + dy * dy) - R));
  }
  cx_out = cx + mx;
  cy_out = cy + my;
  r_out = R;
  max_res_out = max_res;
  return true;
}

bool fit_sphere_centered(
    const MeshInput& mi, const std::unordered_set<int32_t>& vset,
    double& cx_out, double& cy_out, double& cz_out, double& r_out, double& max_res_out) {
  if (vset.size() < 6) return false;
  double mx = 0.0, my = 0.0, mz = 0.0;
  for (int32_t vi : vset) {
    mx += mi.vertices[3 * vi + 0];
    my += mi.vertices[3 * vi + 1];
    mz += mi.vertices[3 * vi + 2];
  }
  double inv_n = 1.0 / static_cast<double>(vset.size());
  mx *= inv_n; my *= inv_n; mz *= inv_n;

  double A[4][4] = {}, b[4] = {}, sol[4] = {};
  for (int32_t vi : vset) {
    double x = mi.vertices[3 * vi + 0] - mx;
    double y = mi.vertices[3 * vi + 1] - my;
    double z = mi.vertices[3 * vi + 2] - mz;
    double row[4] = {2.0 * x, 2.0 * y, 2.0 * z, 1.0};
    double rhs = x * x + y * y + z * z;
    for (int r = 0; r < 4; ++r) {
      b[r] += row[r] * rhs;
      for (int c = 0; c < 4; ++c) A[r][c] += row[r] * row[c];
    }
  }
  if (!solve_4x4(A, b, sol)) return false;
  double cx = sol[0], cy = sol[1], cz = sol[2];
  double r2 = sol[3] + cx * cx + cy * cy + cz * cz;
  if (r2 <= 0.0) return false;
  double R = std::sqrt(r2);

  for (int it = 0; it < 4; ++it) {
    double JtJ[4][4] = {}, Jtr[4] = {}, step[4] = {};
    for (int32_t vi : vset) {
      double dx = (mi.vertices[3 * vi + 0] - mx) - cx;
      double dy = (mi.vertices[3 * vi + 1] - my) - cy;
      double dz = (mi.vertices[3 * vi + 2] - mz) - cz;
      double d = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (d <= 1e-18) continue;
      double err = d - R;
      double j[4] = {-dx / d, -dy / d, -dz / d, -1.0};
      for (int r = 0; r < 4; ++r) {
        Jtr[r] -= j[r] * err;
        for (int c = 0; c < 4; ++c) JtJ[r][c] += j[r] * j[c];
      }
    }
    if (!solve_4x4(JtJ, Jtr, step)) break;
    if (std::abs(step[3]) > 0.25 * R) break;
    cx += step[0]; cy += step[1]; cz += step[2]; R += step[3];
    if (R <= 0.0) return false;
    if (step[0] * step[0] + step[1] * step[1] + step[2] * step[2] + step[3] * step[3] < 1e-26 * R * R) break;
  }

  double max_res = 0.0;
  for (int32_t vi : vset) {
    double dx = (mi.vertices[3 * vi + 0] - mx) - cx;
    double dy = (mi.vertices[3 * vi + 1] - my) - cy;
    double dz = (mi.vertices[3 * vi + 2] - mz) - cz;
    max_res = std::max(max_res, std::abs(std::sqrt(dx * dx + dy * dy + dz * dz) - R));
  }
  cx_out = cx + mx; cy_out = cy + my; cz_out = cz + mz;
  r_out = R;
  max_res_out = max_res;
  return true;
}

void set_general_cyl_aabb(AnalyticSurf& as) {
  for (int a = 0; a < 3; ++a) {
    double p_lo = as.p0[a];
    double p_hi = as.p0[a] + as.len * as.ax[a];
    double ext = as.r * std::sqrt(std::max(0.0, 1.0 - as.ax[a] * as.ax[a]));
    as.bmin[a] = std::min(p_lo, p_hi) - ext;
    as.bmax[a] = std::max(p_lo, p_hi) + ext;
  }
  as.cx = as.p0[0] + 0.5 * as.len * as.ax[0];
  as.cy = as.p0[1] + 0.5 * as.len * as.ax[1];
  as.cz = as.p0[2] + 0.5 * as.len * as.ax[2];
}

uint64_t make_edge_key(int32_t a, int32_t b) {
  if (a > b) std::swap(a, b);
  return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

struct EdgeTopology {
  bool is_manifold = false;
  bool is_closed = false;
  std::vector<std::pair<int32_t, int32_t>> bnd_edges;
};

EdgeTopology analyze_surface_topology(const MeshInput& mi, const std::vector<int32_t>& tris) {
  EdgeTopology topo;
  std::unordered_map<uint64_t, int> ecnt;
  ecnt.reserve(tris.size() * 2);
  for (int32_t ti : tris) {
    int32_t v[3] = {mi.triangles[3 * ti], mi.triangles[3 * ti + 1], mi.triangles[3 * ti + 2]};
    for (int e = 0; e < 3; ++e) {
      ecnt[make_edge_key(v[e], v[(e + 1) % 3])]++;
    }
  }
  if (ecnt.empty()) return topo;
  topo.is_manifold = true;
  for (const auto& kv : ecnt) {
    if (kv.second == 2) continue;
    if (kv.second == 1) {
      int32_t a = static_cast<int32_t>(kv.first >> 32);
      int32_t b = static_cast<int32_t>(kv.first & 0xFFFFFFFFu);
      topo.bnd_edges.emplace_back(a, b);
    } else {
      topo.is_manifold = false;
      return topo;
    }
  }
  topo.is_closed = topo.bnd_edges.empty();
  return topo;
}

bool distill_open_cylinder(
    const MeshInput& mi, int32_t s, const std::vector<int32_t>& tris,
    const std::unordered_set<int32_t>& vset, const EdgeTopology& topo,
    double diag, double mesh_area, double rel_tol, AnalyticSurf& out) {
  constexpr double kMaxAreaRelErr = 0.015;
  constexpr double kMinNormalCos = 0.99;
  const double tol = rel_tol * diag;

  double cov[3][3] = {};
  for (int32_t ti : tris) {
    const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
    const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
    const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
    double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    double nx = e1[1] * e2[2] - e1[2] * e2[1];
    double ny = e1[2] * e2[0] - e1[0] * e2[2];
    double nz = e1[0] * e2[1] - e1[1] * e2[0];
    double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nl <= 1e-18) continue;
    double uv[3] = {nx / nl, ny / nl, nz / nl};
    double w = 0.5 * nl;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) cov[r][c] += w * uv[r] * uv[c];
  }
  double evals[3], evecs[3][3];
  sym_eigen_3x3(cov, evals, evecs);
  if (evals[2] <= 1e-18 || evals[0] > 1e-4 * evals[2] || evals[1] < 1e-2 * evals[2]) return false;

  double ax[3] = {evecs[0][0], evecs[1][0], evecs[2][0]};
  for (int32_t ti : tris) {
    const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
    const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
    const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
    double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    double nx = e1[1] * e2[2] - e1[2] * e2[1];
    double ny = e1[2] * e2[0] - e1[0] * e2[2];
    double nz = e1[0] * e2[1] - e1[1] * e2[0];
    double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nl <= 1e-18) continue;
    if (std::abs((nx * ax[0] + ny * ax[1] + nz * ax[2]) / nl) > 0.02) return false;
  }

  double z_lo = INF_D, z_hi = -INF_D;
  for (int32_t vi : vset) {
    const double* p = &mi.vertices[3 * vi];
    double z = p[0] * ax[0] + p[1] * ax[1] + p[2] * ax[2];
    z_lo = std::min(z_lo, z);
    z_hi = std::max(z_hi, z);
  }
  double H = z_hi - z_lo;
  if (H <= 1e-6) return false;

  double e1_ax[3], e2_ax[3];
  orthonormal_basis_from_axis(ax, e1_ax, e2_ax);
  std::vector<std::pair<double, double>> pts2;
  pts2.reserve(vset.size());
  for (int32_t vi : vset) {
    const double* p = &mi.vertices[3 * vi];
    pts2.emplace_back(
        p[0] * e1_ax[0] + p[1] * e1_ax[1] + p[2] * e1_ax[2],
        p[0] * e2_ax[0] + p[1] * e2_ax[1] + p[2] * e2_ax[2]);
  }
  double c1 = 0.0, c2 = 0.0, R = 0.0, max_res = 0.0;
  if (!fit_circle_2d_centered(pts2, c1, c2, R, max_res)) return false;
  if (max_res > rel_tol * R || R <= 1e-9) return false;

  double p_base[3] = {
      c1 * e1_ax[0] + c2 * e2_ax[0] + z_lo * ax[0],
      c1 * e1_ax[1] + c2 * e2_ax[1] + z_lo * ax[1],
      c1 * e1_ax[2] + c2 * e2_ax[2] + z_lo * ax[2],
  };

  size_t n_bot_rim = 0, n_top_rim = 0, n_axial = 0;
  for (const auto& edge : topo.bnd_edges) {
    const double* pa = &mi.vertices[3 * edge.first];
    const double* pb = &mi.vertices[3 * edge.second];
    double da[3] = {pa[0] - p_base[0], pa[1] - p_base[1], pa[2] - p_base[2]};
    double db[3] = {pb[0] - p_base[0], pb[1] - p_base[1], pb[2] - p_base[2]};
    double za = da[0] * ax[0] + da[1] * ax[1] + da[2] * ax[2];
    double zb = db[0] * ax[0] + db[1] * ax[1] + db[2] * ax[2];
    if (std::abs(za) <= tol && std::abs(zb) <= tol) {
      n_bot_rim++;
    } else if (std::abs(za - H) <= tol && std::abs(zb - H) <= tol) {
      n_top_rim++;
    } else {
      double ed[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
      double dz = ed[0] * ax[0] + ed[1] * ax[1] + ed[2] * ax[2];
      double px = ed[0] - dz * ax[0], py = ed[1] - dz * ax[1], pz = ed[2] - dz * ax[2];
      if (std::sqrt(px * px + py * py + pz * pz) <= tol && std::abs(dz) > tol) {
        n_axial++;
      } else {
        return false;
      }
    }
  }
  if (n_bot_rim < 3 || n_top_rim < 3) return false;

  double dot_sum = 0.0;
  for (int32_t ti : tris) {
    const double* q0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
    const double* q1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
    const double* q2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
    double d1[3] = {q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]};
    double d2[3] = {q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]};
    double nx = d1[1] * d2[2] - d1[2] * d2[1];
    double ny = d1[2] * d2[0] - d1[0] * d2[2];
    double nz = d1[0] * d2[1] - d1[1] * d2[0];
    double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nl <= 1e-18) continue;
    double xm = (q0[0] + q1[0] + q2[0]) / 3.0 - p_base[0];
    double ym = (q0[1] + q1[1] + q2[1]) / 3.0 - p_base[1];
    double zm = (q0[2] + q1[2] + q2[2]) / 3.0 - p_base[2];
    double z = xm * ax[0] + ym * ax[1] + zm * ax[2];
    double rx = xm - z * ax[0], ry = ym - z * ax[1], rz = zm - z * ax[2];
    double rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (rl <= 1e-18) continue;
    double d = (nx * rx + ny * ry + nz * rz) / (nl * rl);
    if (std::abs(d) < kMinNormalCos || (dot_sum != 0.0 && d * dot_sum < 0.0)) return false;
    dot_sum += d;
  }
  if (std::abs(dot_sum) <= 0.5) return false;

  double sign_fwd = (dot_sum > 0.0) ? 1.0 : -1.0;
  bool has_sector = false;
  double sec_n0[3] = {0.0, 0.0, 0.0}, sec_n1[3] = {0.0, 0.0, 0.0};
  double a_ana = 0.0, v_ana = 0.0;

  auto vert_phi = [&](int32_t vi) -> double {
    const double* p = &mi.vertices[3 * vi];
    double dx = p[0] - p_base[0], dy = p[1] - p_base[1], dz = p[2] - p_base[2];
    double x = dx * e1_ax[0] + dy * e1_ax[1] + dz * e1_ax[2] - c1 * 0.0;
    double y = dx * e2_ax[0] + dy * e2_ax[1] + dz * e2_ax[2] - c2 * 0.0;
    (void)c1; (void)c2;
    return std::atan2(y, x);
  };

  if (n_axial == 0) {
    a_ana = 2.0 * PI * R * H;
    if (std::abs(mesh_area - a_ana) > kMaxAreaRelErr * a_ana) return false;
    v_ana = sign_fwd * (2.0 / 3.0) * PI * R * R * H;
  } else {
    // Recover angular interval [phi0, phi1] from largest empty azimuthal gap of triangle centroids
    std::vector<double> cphis;
    cphis.reserve(tris.size());
    for (int32_t ti : tris) {
      const double* q0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
      const double* q1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
      const double* q2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
      double mx = (q0[0] + q1[0] + q2[0]) / 3.0 - p_base[0];
      double my = (q0[1] + q1[1] + q2[1]) / 3.0 - p_base[1];
      double mz = (q0[2] + q1[2] + q2[2]) / 3.0 - p_base[2];
      double x = mx * e1_ax[0] + my * e1_ax[1] + mz * e1_ax[2];
      double y = mx * e2_ax[0] + my * e2_ax[1] + mz * e2_ax[2];
      double ph = std::atan2(y, x);
      if (ph < 0.0) ph += 2.0 * PI;
      cphis.push_back(ph);
    }
    std::sort(cphis.begin(), cphis.end());
    double max_gap = -1.0;
    size_t gap_i = 0;
    for (size_t i = 0; i < cphis.size(); ++i) {
      double g = (i + 1 < cphis.size()) ? (cphis[i + 1] - cphis[i]) : (cphis[0] + 2.0 * PI - cphis[i]);
      if (g > max_gap) { max_gap = g; gap_i = i; }
    }
    if (max_gap < 0.25) return false;
    double gap_mid = cphis[gap_i] + 0.5 * max_gap;
    double phi0 = INF_D, phi1 = -INF_D;
    for (int32_t vi : vset) {
      double ph = vert_phi(vi);
      // Center every angle around the opposite side of gap_mid -> [gap_mid - 2*PI, gap_mid]
      double rel = std::fmod(ph - gap_mid + 6.0 * PI, 2.0 * PI); // (0, 2*PI) away from empty gap
      phi0 = std::min(phi0, rel);
      phi1 = std::max(phi1, rel);
    }
    phi0 += gap_mid;
    phi1 += gap_mid;
    double dphi = phi1 - phi0;
    if (dphi < 0.08 || dphi > PI + 1e-4) return false;
    a_ana = dphi * R * H;
    if (std::abs(mesh_area - a_ana) > kMaxAreaRelErr * a_ana) return false;

    has_sector = true;
    sec_n0[0] = -std::sin(phi0) * e1_ax[0] + std::cos(phi0) * e2_ax[0];
    sec_n0[1] = -std::sin(phi0) * e1_ax[1] + std::cos(phi0) * e2_ax[1];
    sec_n0[2] = -std::sin(phi0) * e1_ax[2] + std::cos(phi0) * e2_ax[2];
    sec_n1[0] = std::sin(phi1) * e1_ax[0] - std::cos(phi1) * e2_ax[0];
    sec_n1[1] = std::sin(phi1) * e1_ax[1] - std::cos(phi1) * e2_ax[1];
    sec_n1[2] = std::sin(phi1) * e1_ax[2] - std::cos(phi1) * e2_ax[2];

    double inx = (std::sin(phi1) - std::sin(phi0)) * e1_ax[0] + (std::cos(phi0) - std::cos(phi1)) * e2_ax[0];
    double iny = (std::sin(phi1) - std::sin(phi0)) * e1_ax[1] + (std::cos(phi0) - std::cos(phi1)) * e2_ax[1];
    double inz = (std::sin(phi1) - std::sin(phi0)) * e1_ax[2] + (std::cos(phi0) - std::cos(phi1)) * e2_ax[2];
    double p_dot_intn = p_base[0] * inx + p_base[1] * iny + p_base[2] * inz;
    v_ana = sign_fwd * (R * a_ana + R * H * p_dot_intn) / 3.0;
  }

  out.kind = AnalyticKind::GCYL;
  out.surf_idx = s;
  out.fwd_vol = mi.surfaces[s].fwd_vol_idx;
  out.bwd_vol = mi.surfaces[s].bwd_vol_idx;
  out.p0[0] = p_base[0]; out.p0[1] = p_base[1]; out.p0[2] = p_base[2];
  out.ax[0] = ax[0]; out.ax[1] = ax[1]; out.ax[2] = ax[2];
  out.len = H;
  out.r = R; out.r2 = R * R;
  out.zmin = 0.0; out.zmax = H;
  out.has_caps = false;
  out.has_sector = has_sector;
  for (int a = 0; a < 3; ++a) {
    out.sec_n0[a] = sec_n0[a];
    out.sec_n1[a] = sec_n1[a];
  }
  out.sign_fwd = sign_fwd;
  out.area = a_ana;
  out.signed_vol = v_ana;
  set_general_cyl_aabb(out);
  return true;
}

bool distill_planar_disk(
    const MeshInput& mi, int32_t s, const std::vector<int32_t>& tris,
    const std::unordered_set<int32_t>& vset, const EdgeTopology& topo,
    double diag, double mesh_area, double rel_tol, AnalyticSurf& out) {
  constexpr double kMaxAreaRelErr = 0.015;
  const double tol = rel_tol * diag;

  double nx_sum = 0.0, ny_sum = 0.0, nz_sum = 0.0;
  for (int32_t ti : tris) {
    const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
    const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
    const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
    double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    nx_sum += e1[1] * e2[2] - e1[2] * e2[1];
    ny_sum += e1[2] * e2[0] - e1[0] * e2[2];
    nz_sum += e1[0] * e2[1] - e1[1] * e2[0];
  }
  double nlen = std::sqrt(nx_sum * nx_sum + ny_sum * ny_sum + nz_sum * nz_sum);
  if (nlen <= 1e-18) return false;
  double ax[3] = {nx_sum / nlen, ny_sum / nlen, nz_sum / nlen};

  for (int32_t ti : tris) {
    const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
    const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
    const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
    double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    double nx = e1[1] * e2[2] - e1[2] * e2[1];
    double ny = e1[2] * e2[0] - e1[0] * e2[2];
    double nz = e1[0] * e2[1] - e1[1] * e2[0];
    double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nl <= 1e-18) continue;
    if ((nx * ax[0] + ny * ax[1] + nz * ax[2]) / nl <= 0.9999) return false;
  }

  double mx = 0.0, my = 0.0, mz = 0.0;
  for (int32_t vi : vset) {
    mx += mi.vertices[3 * vi + 0];
    my += mi.vertices[3 * vi + 1];
    mz += mi.vertices[3 * vi + 2];
  }
  mx /= static_cast<double>(vset.size());
  my /= static_cast<double>(vset.size());
  mz /= static_cast<double>(vset.size());
  for (int32_t vi : vset) {
    const double* p = &mi.vertices[3 * vi];
    double d = std::abs((p[0] - mx) * ax[0] + (p[1] - my) * ax[1] + (p[2] - mz) * ax[2]);
    if (d > std::max(1e-5 * diag, 1e-12)) return false;
  }

  // Extract boundary loops (require 1 loop for disk or 2 concentric loops for annulus)
  std::unordered_map<int32_t, std::vector<int32_t>> adj;
  for (const auto& e : topo.bnd_edges) {
    adj[e.first].push_back(e.second);
    adj[e.second].push_back(e.first);
  }
  for (const auto& kv : adj) {
    if (kv.second.size() != 2) return false;
  }
  std::unordered_set<int32_t> vis;
  std::vector<std::vector<int32_t>> loops;
  for (const auto& kv : adj) {
    if (vis.count(kv.first)) continue;
    std::vector<int32_t> lp;
    int32_t cur = kv.first, prev = -1;
    while (!vis.count(cur)) {
      vis.insert(cur);
      lp.push_back(cur);
      const auto& nb = adj[cur];
      int32_t nxt = (nb[0] != prev) ? nb[0] : nb[1];
      prev = cur;
      cur = nxt;
    }
    if (lp.size() < 8) return false;
    loops.push_back(std::move(lp));
  }
  if (loops.empty() || loops.size() > 2) return false;

  double e1_ax[3], e2_ax[3];
  orthonormal_basis_from_axis(ax, e1_ax, e2_ax);
  struct FittedLoop { double c1, c2, R, max_res; };
  std::vector<FittedLoop> flps;
  for (const auto& lp : loops) {
    std::vector<std::pair<double, double>> pts2;
    pts2.reserve(lp.size());
    for (int32_t vi : lp) {
      const double* p = &mi.vertices[3 * vi];
      pts2.emplace_back(
          p[0] * e1_ax[0] + p[1] * e1_ax[1] + p[2] * e1_ax[2],
          p[0] * e2_ax[0] + p[1] * e2_ax[1] + p[2] * e2_ax[2]);
    }
    double c1 = 0.0, c2 = 0.0, R = 0.0, max_res = 0.0;
    if (!fit_circle_2d_centered(pts2, c1, c2, R, max_res)) return false;
    if (max_res > rel_tol * R || R <= 1e-9) return false;
    flps.push_back({c1, c2, R, max_res});
  }

  double c1 = flps[0].c1, c2 = flps[0].c2;
  double R_out = flps[0].R, R_in = 0.0;
  if (flps.size() == 2) {
    double dc = std::hypot(flps[0].c1 - flps[1].c1, flps[0].c2 - flps[1].c2);
    if (dc > tol) return false;
    if (flps[0].R < flps[1].R) {
      R_in = flps[0].R; R_out = flps[1].R;
      c1 = flps[1].c1; c2 = flps[1].c2;
    } else {
      R_in = flps[1].R; R_out = flps[0].R;
    }
    if (R_out - R_in <= 1e-6 || R_in <= 1e-9) return false;
  }

  double a_ana = PI * (R_out * R_out - R_in * R_in);
  if (std::abs(mesh_area - a_ana) > kMaxAreaRelErr * a_ana) return false;

  double z_plane = mx * ax[0] + my * ax[1] + mz * ax[2];
  double p0[3] = {
      c1 * e1_ax[0] + c2 * e2_ax[0] + z_plane * ax[0],
      c1 * e1_ax[1] + c2 * e2_ax[1] + z_plane * ax[1],
      c1 * e1_ax[2] + c2 * e2_ax[2] + z_plane * ax[2],
  };

  out.kind = AnalyticKind::DISK;
  out.surf_idx = s;
  out.fwd_vol = mi.surfaces[s].fwd_vol_idx;
  out.bwd_vol = mi.surfaces[s].bwd_vol_idx;
  out.p0[0] = p0[0]; out.p0[1] = p0[1]; out.p0[2] = p0[2];
  out.ax[0] = ax[0]; out.ax[1] = ax[1]; out.ax[2] = ax[2];
  out.cx = p0[0]; out.cy = p0[1]; out.cz = p0[2];
  out.r = R_out; out.r2 = R_out * R_out;
  out.r_in = R_in; out.r_in2 = R_in * R_in;
  out.sign_fwd = 1.0;
  out.area = a_ana;
  out.signed_vol = (p0[0] * ax[0] + p0[1] * ax[1] + p0[2] * ax[2]) * a_ana / 3.0;
  for (int a = 0; a < 3; ++a) {
    double ext = R_out * std::sqrt(std::max(0.0, 1.0 - ax[a] * ax[a]));
    out.bmin[a] = p0[a] - ext;
    out.bmax[a] = p0[a] + ext;
  }
  return true;
}

AnalyticSurf distill_single_surface(
    const MeshInput& mi, int32_t s, const std::vector<int32_t>& tris, double rel_tol) {
  AnalyticSurf as;
  as.surf_idx = s;
  as.fwd_vol = mi.surfaces[s].fwd_vol_idx;
  as.bwd_vol = mi.surfaces[s].bwd_vol_idx;
  if (tris.size() < 12) return as;
  EdgeTopology topo = analyze_surface_topology(mi, tris);
  if (!topo.is_manifold) return as;

  std::unordered_set<int32_t> vset;
  double lo[3] = {INF_D, INF_D, INF_D}, hi[3] = {-INF_D, -INF_D, -INF_D};
  double mesh_area = 0.0;
  double mesh_signed_vol = 0.0;
  for (int32_t ti : tris) {
    const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
    const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
    const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
    double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    double cx = e1[1] * e2[2] - e1[2] * e2[1];
    double cy = e1[2] * e2[0] - e1[0] * e2[2];
    double cz = e1[0] * e2[1] - e1[1] * e2[0];
    mesh_area += 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
    mesh_signed_vol += (p0[0] * cx + p0[1] * cy + p0[2] * cz) / 6.0;
    for (int k = 0; k < 3; ++k) {
      int32_t vi = mi.triangles[3 * ti + k];
      if (vset.insert(vi).second) {
        for (int a = 0; a < 3; ++a) {
          lo[a] = std::min(lo[a], mi.vertices[3 * vi + a]);
          hi[a] = std::max(hi[a], mi.vertices[3 * vi + a]);
        }
      }
    }
  }
  double diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) +
                          (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                          (hi[2] - lo[2]) * (hi[2] - lo[2]));
  if (diag <= 1e-12) return as;
  double tol = rel_tol * diag;
  double mesh_vol_abs = std::abs(mesh_signed_vol);
  // Strict parity gates prevent intentionally faceted polygons (e.g. hex/oct prisms,
  // coarse segmented tori) from being replaced by analytic primitives.
  constexpr double kMaxAreaRelErr = 0.015;
  constexpr double kMaxVolRelErr = 0.015;
  constexpr double kMinNormalCos = 0.99; // ~8.1 deg max facet-to-analytic normal deviation

  if (!topo.is_closed) {
    if (distill_open_cylinder(mi, s, tris, vset, topo, diag, mesh_area, rel_tol, as)) return as;
    if (distill_planar_disk(mi, s, tris, vset, topo, diag, mesh_area, rel_tol, as)) return as;
    return as;
  }

  // 1) EXACT SPHERE (centered for machine precision anywhere in 3D space)
  {
    double cx = 0.0, cy = 0.0, cz = 0.0, R = 0.0, max_res = 0.0;
    if (fit_sphere_centered(mi, vset, cx, cy, cz, R, max_res)) {
      double a_ana = 4.0 * PI * R * R;
      double v_ana = (4.0 / 3.0) * PI * R * R * R;
      if (max_res <= rel_tol * R &&
          std::abs(mesh_area - a_ana) <= kMaxAreaRelErr * a_ana &&
          std::abs(mesh_vol_abs - v_ana) <= kMaxVolRelErr * v_ana) {
        double dot_sum = 0.0;
        bool norm_ok = true;
        for (int32_t ti : tris) {
          const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
          const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
          const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
          double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
          double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
          double nx = e1[1] * e2[2] - e1[2] * e2[1];
          double ny = e1[2] * e2[0] - e1[0] * e2[2];
          double nz = e1[0] * e2[1] - e1[1] * e2[0];
          double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
          if (nl <= 1e-18) continue;
          double mx = (p0[0] + p1[0] + p2[0]) / 3.0 - cx;
          double my = (p0[1] + p1[1] + p2[1]) / 3.0 - cy;
          double mz = (p0[2] + p1[2] + p2[2]) / 3.0 - cz;
          double ml = std::sqrt(mx * mx + my * my + mz * mz);
          if (ml <= 1e-18) continue;
          double d = (nx * mx + ny * my + nz * mz) / (nl * ml);
          if (std::abs(d) < kMinNormalCos || (dot_sum != 0.0 && d * dot_sum < 0.0)) { norm_ok = false; break; }
          dot_sum += d;
        }
        if (norm_ok && std::abs(dot_sum) > 0.5) {
          as.kind = AnalyticKind::SPHERE;
          as.cx = cx; as.cy = cy; as.cz = cz;
          as.r = R; as.r2 = R * R;
          as.sign_fwd = (dot_sum > 0.0) ? 1.0 : -1.0;
          as.area = a_ana;
          as.signed_vol = as.sign_fwd * (4.0 / 3.0) * PI * R * R * R;
          as.bmin[0] = cx - R; as.bmax[0] = cx + R;
          as.bmin[1] = cy - R; as.bmax[1] = cy + R;
          as.bmin[2] = cz - R; as.bmax[2] = cz + R;
          return as;
        }
      }
    }
  }

  // 2) EXACT CAPPED ARBITRARY-AXIS CYLINDER (supports Z, X, Y, and tilted/off-axis tubes)
  {
    struct AxisCluster { double nx = 0.0, ny = 0.0, nz = 0.0, area = 0.0; };
    std::vector<AxisCluster> cand_axes;
    double c_glob[3][3] = {};
    for (int32_t ti : tris) {
      const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
      const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
      const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
      double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
      double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
      double nx = e1[1] * e2[2] - e1[2] * e2[1];
      double ny = e1[2] * e2[0] - e1[0] * e2[2];
      double nz = e1[0] * e2[1] - e1[1] * e2[0];
      double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
      if (nl <= 1e-18) continue;
      double ux = nx / nl, uy = ny / nl, uz = nz / nl;
      double w = 0.5 * nl;
      double uv[3] = {ux, uy, uz};
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) c_glob[r][c] += w * uv[r] * uv[c];
      // Canonical hemisphere orientation
      if (uz < -1e-9 || (std::abs(uz) <= 1e-9 && (uy < -1e-9 || (std::abs(uy) <= 1e-9 && ux < 0.0)))) {
        ux = -ux; uy = -uy; uz = -uz;
      }
      bool merged = false;
      for (auto& cl : cand_axes) {
        double clen = std::sqrt(cl.nx * cl.nx + cl.ny * cl.ny + cl.nz * cl.nz);
        if (clen > 0.0 && (ux * cl.nx + uy * cl.ny + uz * cl.nz) / clen > 0.9999) {
          cl.nx += w * ux;
          cl.ny += w * uy;
          cl.nz += w * uz;
          cl.area += w;
          merged = true;
          break;
        }
      }
      if (!merged && cand_axes.size() < 64) {
        cand_axes.push_back({w * ux, w * uy, w * uz, w});
      }
    }
    std::sort(cand_axes.begin(), cand_axes.end(),
              [](const AxisCluster& a, const AxisCluster& b) { return a.area > b.area; });

    // Include covariance min/max eigenvectors so extreme-aspect-ratio closed cylinders
    // (e.g. H/R = 500 fuel pins where every side facet pair beats cap area) still try exact axis.
    struct CandU { double u[3]; };
    std::vector<CandU> trial_axes;
    size_t max_try = std::min<size_t>(4, cand_axes.size());
    for (size_t ca = 0; ca < max_try; ++ca) {
      double clen = std::sqrt(cand_axes[ca].nx * cand_axes[ca].nx +
                              cand_axes[ca].ny * cand_axes[ca].ny +
                              cand_axes[ca].nz * cand_axes[ca].nz);
      if (clen > 1e-18) {
        trial_axes.push_back({{cand_axes[ca].nx / clen, cand_axes[ca].ny / clen, cand_axes[ca].nz / clen}});
      }
    }
    {
      double gevals[3], gevecs[3][3];
      sym_eigen_3x3(c_glob, gevals, gevecs);
      for (int k : {0, 2}) {
        double u[3] = {gevecs[0][k], gevecs[1][k], gevecs[2][k]};
        bool dup = false;
        for (const auto& t : trial_axes) {
          if (std::abs(u[0] * t.u[0] + u[1] * t.u[1] + u[2] * t.u[2]) > 0.999) { dup = true; break; }
        }
        if (!dup) trial_axes.push_back({{u[0], u[1], u[2]}});
      }
    }

    for (const auto& ta : trial_axes) {
      double u0[3] = {ta.u[0], ta.u[1], ta.u[2]};

      // Refine axis using covariance of all non-cap barrel triangles
      double cov[3][3] = {};
      size_t n_caps = 0, n_side = 0;
      bool oblique_bad = false;
      for (int32_t ti : tris) {
        const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
        const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
        const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
        double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        double nx = e1[1] * e2[2] - e1[2] * e2[1];
        double ny = e1[2] * e2[0] - e1[0] * e2[2];
        double nz = e1[0] * e2[1] - e1[1] * e2[0];
        double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl <= 1e-18) continue;
        double ux = nx / nl, uy = ny / nl, uz = nz / nl;
        double ad = std::abs(ux * u0[0] + uy * u0[1] + uz * u0[2]);
        if (ad > 0.999) {
          n_caps++;
        } else if (ad < 0.02) {
          n_side++;
          double w = 0.5 * nl;
          double uv[3] = {ux, uy, uz};
          for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) cov[r][c] += w * uv[r] * uv[c];
        } else {
          oblique_bad = true;
          break;
        }
      }
      if (oblique_bad || n_caps < 2 || n_side < 8) continue;

      double evals[3], evecs[3][3];
      sym_eigen_3x3(cov, evals, evecs);
      if (evals[2] <= 1e-18 || evals[0] > 1e-4 * evals[2] || evals[1] < 1e-2 * evals[2]) continue;
      double ax[3] = {evecs[0][0], evecs[1][0], evecs[2][0]};
      if (ax[0] * u0[0] + ax[1] * u0[1] + ax[2] * u0[2] < 0.0) {
        ax[0] = -ax[0]; ax[1] = -ax[1]; ax[2] = -ax[2];
      }

      double z_lo = INF_D, z_hi = -INF_D;
      for (int32_t vi : vset) {
        const double* p = &mi.vertices[3 * vi];
        double z = p[0] * ax[0] + p[1] * ax[1] + p[2] * ax[2];
        z_lo = std::min(z_lo, z);
        z_hi = std::max(z_hi, z);
      }
      double H = z_hi - z_lo;
      if (H <= 1e-6) continue;

      std::unordered_set<int32_t> side_v;
      bool caps_ok = true;
      for (int32_t ti : tris) {
        const double* p0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
        const double* p1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
        const double* p2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
        double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
        double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
        double nx = e1[1] * e2[2] - e1[2] * e2[1];
        double ny = e1[2] * e2[0] - e1[0] * e2[2];
        double nz = e1[0] * e2[1] - e1[1] * e2[0];
        double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl <= 1e-18) continue;
        double ad = std::abs((nx * ax[0] + ny * ax[1] + nz * ax[2]) / nl);
        if (ad > 0.999) {
          double xm = (p0[0] + p1[0] + p2[0]) / 3.0;
          double ym = (p0[1] + p1[1] + p2[1]) / 3.0;
          double zm = (p0[2] + p1[2] + p2[2]) / 3.0;
          double z = xm * ax[0] + ym * ax[1] + zm * ax[2];
          if (std::abs(z - z_lo) > tol && std::abs(z - z_hi) > tol) { caps_ok = false; break; }
        } else {
          for (int k = 0; k < 3; ++k) side_v.insert(mi.triangles[3 * ti + k]);
        }
      }
      if (!caps_ok || side_v.size() < 8) continue;

      double e1_ax[3], e2_ax[3];
      orthonormal_basis_from_axis(ax, e1_ax, e2_ax);
      std::vector<std::pair<double, double>> pts2;
      pts2.reserve(side_v.size());
      for (int32_t vi : side_v) {
        const double* p = &mi.vertices[3 * vi];
        pts2.emplace_back(
            p[0] * e1_ax[0] + p[1] * e1_ax[1] + p[2] * e1_ax[2],
            p[0] * e2_ax[0] + p[1] * e2_ax[1] + p[2] * e2_ax[2]);
      }
      double c1 = 0.0, c2 = 0.0, R = 0.0, max_res = 0.0;
      if (!fit_circle_2d_centered(pts2, c1, c2, R, max_res)) continue;
      double a_ana = 2.0 * PI * R * H + 2.0 * PI * R * R;
      double v_ana = PI * R * R * H;
      if (max_res > rel_tol * R ||
          std::abs(mesh_area - a_ana) > kMaxAreaRelErr * a_ana ||
          std::abs(mesh_vol_abs - v_ana) > kMaxVolRelErr * v_ana) {
        continue;
      }

      double p_base[3] = {
          c1 * e1_ax[0] + c2 * e2_ax[0] + z_lo * ax[0],
          c1 * e1_ax[1] + c2 * e2_ax[1] + z_lo * ax[1],
          c1 * e1_ax[2] + c2 * e2_ax[2] + z_lo * ax[2],
      };

      double dot_sum = 0.0;
      bool norm_ok = true;
      for (int32_t ti : tris) {
        const double* q0 = &mi.vertices[3 * mi.triangles[3 * ti + 0]];
        const double* q1 = &mi.vertices[3 * mi.triangles[3 * ti + 1]];
        const double* q2 = &mi.vertices[3 * mi.triangles[3 * ti + 2]];
        double d1[3] = {q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]};
        double d2[3] = {q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]};
        double nx = d1[1] * d2[2] - d1[2] * d2[1];
        double ny = d1[2] * d2[0] - d1[0] * d2[2];
        double nz = d1[0] * d2[1] - d1[1] * d2[0];
        double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (nl <= 1e-18) continue;
        double n_dot_ax = (nx * ax[0] + ny * ax[1] + nz * ax[2]) / nl;
        double d = 0.0;
        if (std::abs(n_dot_ax) > 0.999) {
          double xm = (q0[0] + q1[0] + q2[0]) / 3.0;
          double ym = (q0[1] + q1[1] + q2[1]) / 3.0;
          double zm = (q0[2] + q1[2] + q2[2]) / 3.0;
          double z = xm * ax[0] + ym * ax[1] + zm * ax[2];
          d = (z > 0.5 * (z_lo + z_hi)) ? n_dot_ax : (-n_dot_ax);
        } else {
          double xm = (q0[0] + q1[0] + q2[0]) / 3.0 - p_base[0];
          double ym = (q0[1] + q1[1] + q2[1]) / 3.0 - p_base[1];
          double zm = (q0[2] + q1[2] + q2[2]) / 3.0 - p_base[2];
          double z = xm * ax[0] + ym * ax[1] + zm * ax[2];
          double rx = xm - z * ax[0], ry = ym - z * ax[1], rz = zm - z * ax[2];
          double rl = std::sqrt(rx * rx + ry * ry + rz * rz);
          if (rl <= 1e-18) continue;
          d = (nx * rx + ny * ry + nz * rz) / (nl * rl);
        }
        if (std::abs(d) < kMinNormalCos || (dot_sum != 0.0 && d * dot_sum < 0.0)) { norm_ok = false; break; }
        dot_sum += d;
      }
      if (norm_ok && std::abs(dot_sum) > 0.5) {
        as.kind = AnalyticKind::GCYL;
        as.p0[0] = p_base[0]; as.p0[1] = p_base[1]; as.p0[2] = p_base[2];
        as.ax[0] = ax[0]; as.ax[1] = ax[1]; as.ax[2] = ax[2];
        as.len = H;
        as.r = R; as.r2 = R * R;
        as.zmin = 0.0; as.zmax = H;
        as.has_caps = true;
        as.has_sector = false;
        as.sign_fwd = (dot_sum > 0.0) ? 1.0 : -1.0;
        as.area = a_ana;
        as.signed_vol = as.sign_fwd * PI * R * R * H;
        set_general_cyl_aabb(as);
        return as;
      }
    }
  }

  // 3) EXACT AXISYMMETRIC SURFACE OF REVOLUTION AROUND Z-AXIS (TOKAMAK D-TORUS, VESSELS)
  {
    double q = std::max(1e-3 * diag, 1e-6);
    auto rz_key = [&](int32_t vi) -> std::pair<int64_t, int64_t> {
      double x = mi.vertices[3 * vi], y = mi.vertices[3 * vi + 1], z = mi.vertices[3 * vi + 2];
      return {static_cast<int64_t>(std::llround(std::sqrt(x * x + y * y) / q)),
              static_cast<int64_t>(std::llround(z / q))};
    };
    struct RingAcc { double r_sum = 0.0, z_sum = 0.0; int cnt = 0; };
    std::map<std::pair<int64_t, int64_t>, RingAcc> ring_acc;
    struct SegAcc { double nr_sum = 0.0, nz_sum = 0.0; int cnt = 0; };
    using SegKey = std::pair<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>>;
    std::map<SegKey, SegAcc> seg_acc;
    bool rev_ok = true;

    for (int32_t ti : tris) {
      int32_t vs[3] = {mi.triangles[3 * ti], mi.triangles[3 * ti + 1], mi.triangles[3 * ti + 2]};
      auto k0 = rz_key(vs[0]), k1 = rz_key(vs[1]), k2 = rz_key(vs[2]);
      if (k0 != k1 && k1 != k2 && k0 != k2) { rev_ok = false; break; }
      for (int k = 0; k < 3; ++k) {
        double x = mi.vertices[3 * vs[k]], y = mi.vertices[3 * vs[k] + 1], z = mi.vertices[3 * vs[k] + 2];
        auto& ra = ring_acc[rz_key(vs[k])];
        ra.r_sum += std::sqrt(x * x + y * y);
        ra.z_sum += z;
        ra.cnt++;
      }
      auto ka = k0, kb = (k1 != k0) ? k1 : k2;
      if (ka == kb) continue;
      if (kb < ka) std::swap(ka, kb);
      const double* p0 = &mi.vertices[3 * vs[0]];
      const double* p1 = &mi.vertices[3 * vs[1]];
      const double* p2 = &mi.vertices[3 * vs[2]];
      double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
      double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
      double nx = e1[1] * e2[2] - e1[2] * e2[1];
      double ny = e1[2] * e2[0] - e1[0] * e2[2];
      double nz = e1[0] * e2[1] - e1[1] * e2[0];
      double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
      if (nl <= 1e-18) continue;
      nx /= nl; ny /= nl; nz /= nl;
      double mx = (p0[0] + p1[0] + p2[0]) / 3.0;
      double my = (p0[1] + p1[1] + p2[1]) / 3.0;
      double mr = std::sqrt(mx * mx + my * my);
      double nr = (mr > 1e-12) ? (nx * mx + ny * my) / mr : 0.0;
      auto& sa = seg_acc[{ka, kb}];
      sa.nr_sum += nr;
      sa.nz_sum += nz;
      sa.cnt++;
    }

    if (rev_ok && ring_acc.size() >= 3 && ring_acc.size() * 8 < tris.size()) {
      double max_rz_res = 0.0;
      for (int32_t vi : vset) {
        double x = mi.vertices[3 * vi], y = mi.vertices[3 * vi + 1], z = mi.vertices[3 * vi + 2];
        double r = std::sqrt(x * x + y * y);
        const auto& ra = ring_acc[rz_key(vi)];
        double dr = r - ra.r_sum / ra.cnt, dz = z - ra.z_sum / ra.cnt;
        max_rz_res = std::max(max_rz_res, std::sqrt(dr * dr + dz * dz));
      }
      double a_ana = 0.0;
      double v_ana = 0.0;
      std::vector<FrustumSeg> segs;
      segs.reserve(seg_acc.size());
      double rmin_all = INF_D, rmax_all = 0.0, zmin_all = INF_D, zmax_all = -INF_D;
      for (const auto& kv : seg_acc) {
        const auto& ra = ring_acc[kv.first.first];
        const auto& rb = ring_acc[kv.first.second];
        FrustumSeg fs{};
        fs.r0 = ra.r_sum / ra.cnt; fs.z0 = ra.z_sum / ra.cnt;
        fs.r1 = rb.r_sum / rb.cnt; fs.z1 = rb.z_sum / rb.cnt;
        double dr = fs.r1 - fs.r0, dz = fs.z1 - fs.z0;
        double slen = std::sqrt(dr * dr + dz * dz);
        if (slen <= 1e-12) continue;
        a_ana += PI * (fs.r0 + fs.r1) * slen;
        double n_r = dz / slen, n_z = -dr / slen;
        if (n_r * kv.second.nr_sum + n_z * kv.second.nz_sum < 0.0) { n_r = -n_r; n_z = -n_z; }
        fs.nr = n_r; fs.nz = n_z;
        // Divergence theorem in cylindrical coords: V = (1/3) int (r*nr + z*nz) dA
        double r_avg = 0.5 * (fs.r0 + fs.r1);
        double r2_avg = (fs.r0 * fs.r0 + fs.r0 * fs.r1 + fs.r1 * fs.r1) / 3.0;
        double rz_avg = (2.0 * fs.r0 * fs.z0 + fs.r0 * fs.z1 + fs.r1 * fs.z0 + 2.0 * fs.r1 * fs.z1) / 6.0;
        v_ana += (2.0 * PI * slen / 3.0) * (r2_avg * n_r + rz_avg * n_z);
        (void)r_avg;
        fs.zmin = std::min(fs.z0, fs.z1); fs.zmax = std::max(fs.z0, fs.z1);
        fs.rmin = std::min(fs.r0, fs.r1); fs.rmax = std::max(fs.r0, fs.r1);
        fs.is_disk = (std::abs(dz) <= 1e-9 * diag);
        fs.slope = fs.is_disk ? 0.0 : (dr / dz);
        rmin_all = std::min(rmin_all, fs.rmin); rmax_all = std::max(rmax_all, fs.rmax);
        zmin_all = std::min(zmin_all, fs.zmin); zmax_all = std::max(zmax_all, fs.zmax);
        segs.push_back(fs);
      }
      double v_ana_abs = std::abs(v_ana);
      if (max_rz_res <= tol && !segs.empty() &&
          std::abs(mesh_area - a_ana) <= kMaxAreaRelErr * a_ana &&
          std::abs(mesh_vol_abs - v_ana_abs) <= kMaxVolRelErr * v_ana_abs) {
        as.kind = AnalyticKind::REVOLUTION_Z;
        as.segs = std::move(segs);
        as.area = a_ana;
        as.signed_vol = v_ana;
        as.rev_rmin = rmin_all; as.rev_rmax = rmax_all;
        as.rev_zmin = zmin_all; as.rev_zmax = zmax_all;
        as.bmin[0] = -rmax_all; as.bmax[0] = rmax_all;
        as.bmin[1] = -rmax_all; as.bmax[1] = rmax_all;
        as.bmin[2] = zmin_all; as.bmax[2] = zmax_all;
        return as;
      }
    }
  }
  return as;
}

// =============================================================================
// SIMD Analytic Pack Kernels (AVX-512 FP64 with Portable Scalar Fallback)
// =============================================================================

void intersect_sphere_pack8_vol(
    const SpherePack8& pk, const double org[3], const double dir[3],
    int ray_orientation, RayHit& best, float& t_best_f, double* hit_det_out) {
  if (ray_orientation == 1) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512d vox = _mm512_set1_pd(org[0]), voy = _mm512_set1_pd(org[1]), voz = _mm512_set1_pd(org[2]);
    __m512d vux = _mm512_set1_pd(dir[0]), vuy = _mm512_set1_pd(dir[1]), vuz = _mm512_set1_pd(dir[2]);
    __m512d dx = _mm512_sub_pd(vox, _mm512_load_pd(pk.cx));
    __m512d dy = _mm512_sub_pd(voy, _mm512_load_pd(pk.cy));
    __m512d dz = _mm512_sub_pd(voz, _mm512_load_pd(pk.cz));
    __m512d b = _mm512_fmadd_pd(dx, vux, _mm512_fmadd_pd(dy, vuy, _mm512_mul_pd(dz, vuz)));
    __m512d c = _mm512_sub_pd(_mm512_fmadd_pd(dx, dx, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dz, dz))),
                              _mm512_load_pd(pk.r2));
    __m512d disc = _mm512_fmsub_pd(b, b, c);
    __mmask8 m = _mm512_cmp_pd_mask(disc, _mm512_setzero_pd(), _CMP_GT_OQ);
    if (__builtin_expect(m == 0, 1)) return;
    __m512d sq = _mm512_sqrt_pd(_mm512_max_pd(disc, _mm512_setzero_pd()));
    __m512d sgn = _mm512_load_pd(pk.sign);
    __m512d t = _mm512_sub_pd(_mm512_mul_pd(sgn, sq), b);
    m &= _mm512_cmp_pd_mask(t, _mm512_set1_pd(-1e-11), _CMP_GE_OQ);
    if (best.dist < INF_D) m &= _mm512_cmp_pd_mask(t, _mm512_set1_pd(best.dist), _CMP_LT_OQ);
    if (m == 0) return;
    alignas(64) double ta[8];
    _mm512_store_pd(ta, t);
    uint32_t bits = static_cast<uint32_t>(m);
    while (bits) {
      int i = __builtin_ctz(bits);
      bits &= (bits - 1);
      if (pk.surf_idx[i] < 0) continue;
      double ti = (ta[i] < 0.0) ? 0.0 : ta[i];
      if (ti < best.dist) {
        best.dist = ti;
        best.surf_idx = pk.surf_idx[i];
        best.next_vol_idx = pk.next_vol[i];
        best.tri_id = -1;
        t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
        if (hit_det_out) *hit_det_out = 1.0;
      }
    }
    return;
#endif
  }
  // General orientation (ray_orientation == 0 or -1, or non-AVX512 fallback)
  for (int i = 0; i < pk.count; ++i) {
    if (pk.surf_idx[i] < 0) continue;
    double dx = org[0] - pk.cx[i], dy = org[1] - pk.cy[i], dz = org[2] - pk.cz[i];
    double b = dx * dir[0] + dy * dir[1] + dz * dir[2];
    double c = dx * dx + dy * dy + dz * dz - pk.r2[i];
    double disc = b * b - c;
    if (disc <= 0.0) continue;
    double sq = std::sqrt(disc);
    double roots[2] = {-b - sq, -b + sq};
    double ndots[2] = {-sq * pk.sign[i], sq * pk.sign[i]};
    for (int r = 0; r < 2; ++r) {
      double t = roots[r];
      double nd = ndots[r];
      if (ray_orientation > 0 && nd <= 0.0) continue;
      if (ray_orientation < 0 && nd >= 0.0) continue;
      if (t >= -1e-11 && t < best.dist) {
        double ti = (t < 0.0) ? 0.0 : t;
        best.dist = ti;
        best.surf_idx = pk.surf_idx[i];
        best.next_vol_idx = pk.next_vol[i];
        best.tri_id = -1;
        t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
        if (hit_det_out) *hit_det_out = nd;
      }
    }
  }
}

void intersect_cyl_pack8_vol(
    const CylPack8& pk, const double org[3], const double dir[3],
    int ray_orientation, RayHit& best, float& t_best_f, double* hit_det_out) {
  auto sector_ok = [&](int i, double hx, double hy, double hz) -> bool {
    if (!pk.has_sector[i]) return true;
    double rx = hx - pk.px[i], ry = hy - pk.py[i], rz = hz - pk.pz[i];
    double tol = -1e-10 * std::sqrt(std::max(0.0, pk.r2[i]));
    double d0 = rx * pk.sn0x[i] + ry * pk.sn0y[i] + rz * pk.sn0z[i];
    double d1 = rx * pk.sn1x[i] + ry * pk.sn1y[i] + rz * pk.sn1z[i];
    return (d0 >= tol && d1 >= tol);
  };

  if (ray_orientation == 1) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    __m512d vox = _mm512_set1_pd(org[0]), voy = _mm512_set1_pd(org[1]), voz = _mm512_set1_pd(org[2]);
    __m512d vdx = _mm512_set1_pd(dir[0]), vdy = _mm512_set1_pd(dir[1]), vdz = _mm512_set1_pd(dir[2]);
    __m512d ux = _mm512_load_pd(pk.ux), uy = _mm512_load_pd(pk.uy), uz = _mm512_load_pd(pk.uz);
    __m512d mx = _mm512_sub_pd(vox, _mm512_load_pd(pk.px));
    __m512d my = _mm512_sub_pd(voy, _mm512_load_pd(pk.py));
    __m512d mz = _mm512_sub_pd(voz, _mm512_load_pd(pk.pz));

    __m512d m_u = _mm512_fmadd_pd(mx, ux, _mm512_fmadd_pd(my, uy, _mm512_mul_pd(mz, uz)));
    __m512d d_u = _mm512_fmadd_pd(vdx, ux, _mm512_fmadd_pd(vdy, uy, _mm512_mul_pd(vdz, uz)));
    __m512d mpx = _mm512_fnmadd_pd(m_u, ux, mx);
    __m512d mpy = _mm512_fnmadd_pd(m_u, uy, my);
    __m512d mpz = _mm512_fnmadd_pd(m_u, uz, mz);
    __m512d vpx = _mm512_fnmadd_pd(d_u, ux, vdx);
    __m512d vpy = _mm512_fnmadd_pd(d_u, uy, vdy);
    __m512d vpz = _mm512_fnmadd_pd(d_u, uz, vdz);

    __m512d a = _mm512_fmadd_pd(vpx, vpx, _mm512_fmadd_pd(vpy, vpy, _mm512_mul_pd(vpz, vpz)));
    __mmask8 ma = _mm512_cmp_pd_mask(a, _mm512_set1_pd(1e-24), _CMP_GT_OQ);
    if (ma) {
      __m512d safe_a = _mm512_max_pd(a, _mm512_set1_pd(1e-24));
      __m512d inv_a = _mm512_div_pd(_mm512_set1_pd(1.0), safe_a);
      __m512d mp_vp = _mm512_fmadd_pd(mpx, vpx, _mm512_fmadd_pd(mpy, vpy, _mm512_mul_pd(mpz, vpz)));
      __m512d t_ca = _mm512_mul_pd(_mm512_sub_pd(_mm512_setzero_pd(), mp_vp), inv_a);
      __m512d wx = _mm512_fmadd_pd(t_ca, vpx, mpx);
      __m512d wy = _mm512_fmadd_pd(t_ca, vpy, mpy);
      __m512d wz = _mm512_fmadd_pd(t_ca, vpz, mpz);
      __m512d w2 = _mm512_fmadd_pd(wx, wx, _mm512_fmadd_pd(wy, wy, _mm512_mul_pd(wz, wz)));
      __m512d delta = _mm512_sub_pd(_mm512_load_pd(pk.r2), w2);
      __mmask8 m = ma & _mm512_cmp_pd_mask(delta, _mm512_setzero_pd(), _CMP_GT_OQ);
      if (m) {
        __m512d half_dt = _mm512_sqrt_pd(_mm512_mul_pd(_mm512_max_pd(delta, _mm512_setzero_pd()), inv_a));
        __m512d sgn = _mm512_load_pd(pk.sign);
        __m512d t = _mm512_fmadd_pd(sgn, half_dt, t_ca);
        __m512d zh = _mm512_fmadd_pd(t, d_u, m_u);
        __m512d len = _mm512_load_pd(pk.len);
        __m512d ztol = _mm512_mul_pd(_mm512_max_pd(_mm512_set1_pd(1.0), len), _mm512_set1_pd(1e-11));
        m &= _mm512_cmp_pd_mask(t, _mm512_set1_pd(-1e-11), _CMP_GE_OQ);
        m &= _mm512_cmp_pd_mask(zh, _mm512_sub_pd(_mm512_setzero_pd(), ztol), _CMP_GE_OQ);
        m &= _mm512_cmp_pd_mask(zh, _mm512_add_pd(len, ztol), _CMP_LE_OQ);
        if (best.dist < INF_D) m &= _mm512_cmp_pd_mask(t, _mm512_set1_pd(best.dist), _CMP_LT_OQ);
        if (m) {
          alignas(64) double ta[8];
          _mm512_store_pd(ta, t);
          uint32_t bits = static_cast<uint32_t>(m);
          while (bits) {
            int i = __builtin_ctz(bits);
            bits &= (bits - 1);
            if (pk.surf_idx[i] < 0) continue;
            double ti = (ta[i] < 0.0) ? 0.0 : ta[i];
            if (ti < best.dist &&
                sector_ok(i, org[0] + ta[i] * dir[0], org[1] + ta[i] * dir[1], org[2] + ta[i] * dir[2])) {
              best.dist = ti;
              best.surf_idx = pk.surf_idx[i];
              best.next_vol_idx = pk.next_vol[i];
              best.tri_id = -1;
              t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
              if (hit_det_out) *hit_det_out = 1.0;
            }
          }
        }
      }
    }
    for (int i = 0; i < pk.count; ++i) {
      if (!pk.has_caps[i] || pk.surf_idx[i] < 0) continue;
      double d_ui = dir[0] * pk.ux[i] + dir[1] * pk.uy[i] + dir[2] * pk.uz[i];
      if (std::abs(d_ui) <= 1e-15) continue;
      double mx = org[0] - pk.px[i], my = org[1] - pk.py[i], mz = org[2] - pk.pz[i];
      double m_ui = mx * pk.ux[i] + my * pk.uy[i] + mz * pk.uz[i];
      double zcap = (pk.sign[i] > 0.0) ? ((d_ui > 0.0) ? pk.len[i] : 0.0)
                                       : ((d_ui > 0.0) ? 0.0 : pk.len[i]);
      double tc = (zcap - m_ui) / d_ui;
      if (tc >= -1e-11 && tc < best.dist) {
        double cx = pk.px[i] + zcap * pk.ux[i];
        double cy = pk.py[i] + zcap * pk.uy[i];
        double cz = pk.pz[i] + zcap * pk.uz[i];
        double hx = org[0] + tc * dir[0] - cx;
        double hy = org[1] + tc * dir[1] - cy;
        double hz = org[2] + tc * dir[2] - cz;
        if (hx * hx + hy * hy + hz * hz <= pk.r2[i] * (1.0 + 1e-11)) {
          double ti = (tc < 0.0) ? 0.0 : tc;
          best.dist = ti;
          best.surf_idx = pk.surf_idx[i];
          best.next_vol_idx = pk.next_vol[i];
          best.tri_id = -1;
          t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
          if (hit_det_out) *hit_det_out = 1.0;
        }
      }
    }
    return;
#endif
  }

  for (int i = 0; i < pk.count; ++i) {
    if (pk.surf_idx[i] < 0) continue;
    double mx = org[0] - pk.px[i], my = org[1] - pk.py[i], mz = org[2] - pk.pz[i];
    double m_u = mx * pk.ux[i] + my * pk.uy[i] + mz * pk.uz[i];
    double d_u = dir[0] * pk.ux[i] + dir[1] * pk.uy[i] + dir[2] * pk.uz[i];
    double mpx = mx - m_u * pk.ux[i], mpy = my - m_u * pk.uy[i], mpz = mz - m_u * pk.uz[i];
    double vpx = dir[0] - d_u * pk.ux[i], vpy = dir[1] - d_u * pk.uy[i], vpz = dir[2] - d_u * pk.uz[i];
    double a = vpx * vpx + vpy * vpy + vpz * vpz;
    double ztol = 1e-11 * std::max(1.0, pk.len[i]);
    if (a > 1e-24) {
      double inv_a = 1.0 / a;
      double t_ca = -(mpx * vpx + mpy * vpy + mpz * vpz) * inv_a;
      double wx = mpx + t_ca * vpx, wy = mpy + t_ca * vpy, wz = mpz + t_ca * vpz;
      double delta = pk.r2[i] - (wx * wx + wy * wy + wz * wz);
      if (delta > 0.0) {
        double half_dt = std::sqrt(delta * inv_a);
        double roots[2] = {t_ca - half_dt, t_ca + half_dt};
        double nd_mag = a * half_dt;
        double ndots[2] = {-nd_mag * pk.sign[i], nd_mag * pk.sign[i]};
        for (int r = 0; r < 2; ++r) {
          double t = roots[r], nd = ndots[r];
          if (ray_orientation > 0 && nd <= 0.0) continue;
          if (ray_orientation < 0 && nd >= 0.0) continue;
          if (t >= -1e-11 && t < best.dist) {
            double zh = m_u + t * d_u;
            if (zh >= -ztol && zh <= pk.len[i] + ztol) {
              double hx = org[0] + t * dir[0];
              double hy = org[1] + t * dir[1];
              double hz = org[2] + t * dir[2];
              if (sector_ok(i, hx, hy, hz)) {
                double ti = (t < 0.0) ? 0.0 : t;
                best.dist = ti;
                best.surf_idx = pk.surf_idx[i];
                best.next_vol_idx = pk.next_vol[i];
                best.tri_id = -1;
                t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
                if (hit_det_out) *hit_det_out = nd;
              }
            }
          }
        }
      }
    }
    if (pk.has_caps[i] && std::abs(d_u) > 1e-15) {
      double zcaps[2] = {0.0, pk.len[i]};
      double cap_sgn[2] = {-pk.sign[i], pk.sign[i]};
      for (int c_i = 0; c_i < 2; ++c_i) {
        double nd = cap_sgn[c_i] * d_u;
        if (ray_orientation > 0 && nd <= 0.0) continue;
        if (ray_orientation < 0 && nd >= 0.0) continue;
        double tc = (zcaps[c_i] - m_u) / d_u;
        if (tc >= -1e-11 && tc < best.dist) {
          double cx = pk.px[i] + zcaps[c_i] * pk.ux[i];
          double cy = pk.py[i] + zcaps[c_i] * pk.uy[i];
          double cz = pk.pz[i] + zcaps[c_i] * pk.uz[i];
          double hx = org[0] + tc * dir[0] - cx;
          double hy = org[1] + tc * dir[1] - cy;
          double hz = org[2] + tc * dir[2] - cz;
          if (hx * hx + hy * hy + hz * hz <= pk.r2[i] * (1.0 + 1e-11)) {
            double ti = (tc < 0.0) ? 0.0 : tc;
            best.dist = ti;
            best.surf_idx = pk.surf_idx[i];
            best.next_vol_idx = pk.next_vol[i];
            best.tri_id = -1;
            t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
            if (hit_det_out) *hit_det_out = nd;
          }
        }
      }
    }
  }
}

void intersect_disk_pack8_vol(
    const DiskPack8& pk, const double org[3], const double dir[3],
    int ray_orientation, RayHit& best, float& t_best_f, double* hit_det_out) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
  __m512d nx = _mm512_load_pd(pk.nx), ny = _mm512_load_pd(pk.ny), nz = _mm512_load_pd(pk.nz);
  __m512d denom = _mm512_fmadd_pd(nx, _mm512_set1_pd(dir[0]),
                  _mm512_fmadd_pd(ny, _mm512_set1_pd(dir[1]), _mm512_mul_pd(nz, _mm512_set1_pd(dir[2]))));
  __mmask8 m = 0;
  if (ray_orientation > 0) m = _mm512_cmp_pd_mask(denom, _mm512_set1_pd(1e-15), _CMP_GT_OQ);
  else if (ray_orientation < 0) m = _mm512_cmp_pd_mask(denom, _mm512_set1_pd(-1e-15), _CMP_LT_OQ);
  else {
    __m512d abs_d = _mm512_abs_pd(denom);
    m = _mm512_cmp_pd_mask(abs_d, _mm512_set1_pd(1e-15), _CMP_GT_OQ);
  }
  if (!m) return;

  __m512d dx = _mm512_sub_pd(_mm512_load_pd(pk.px), _mm512_set1_pd(org[0]));
  __m512d dy = _mm512_sub_pd(_mm512_load_pd(pk.py), _mm512_set1_pd(org[1]));
  __m512d dz = _mm512_sub_pd(_mm512_load_pd(pk.pz), _mm512_set1_pd(org[2]));
  __m512d num = _mm512_fmadd_pd(dx, nx, _mm512_fmadd_pd(dy, ny, _mm512_mul_pd(dz, nz)));
  __m512d safe_den = _mm512_mask_blend_pd(m, _mm512_set1_pd(1.0), denom);
  __m512d t = _mm512_div_pd(num, safe_den);
  m &= _mm512_cmp_pd_mask(t, _mm512_set1_pd(-1e-11), _CMP_GE_OQ);
  if (best.dist < INF_D) m &= _mm512_cmp_pd_mask(t, _mm512_set1_pd(best.dist), _CMP_LT_OQ);
  if (!m) return;

  __m512d rx = _mm512_fmsub_pd(t, _mm512_set1_pd(dir[0]), dx);
  __m512d ry = _mm512_fmsub_pd(t, _mm512_set1_pd(dir[1]), dy);
  __m512d rz = _mm512_fmsub_pd(t, _mm512_set1_pd(dir[2]), dz);
  __m512d r2 = _mm512_fmadd_pd(rx, rx, _mm512_fmadd_pd(ry, ry, _mm512_mul_pd(rz, rz)));
  __m512d rlo = _mm512_sub_pd(_mm512_mul_pd(_mm512_load_pd(pk.r_in2), _mm512_set1_pd(1.0 - 1e-11)),
                               _mm512_set1_pd(1e-20));
  __m512d rhi = _mm512_add_pd(_mm512_mul_pd(_mm512_load_pd(pk.r_out2), _mm512_set1_pd(1.0 + 1e-11)),
                               _mm512_set1_pd(1e-20));
  m &= _mm512_cmp_pd_mask(r2, rlo, _CMP_GE_OQ) & _mm512_cmp_pd_mask(r2, rhi, _CMP_LE_OQ);
  if (!m) return;

  alignas(64) double ta[8], da[8];
  _mm512_store_pd(ta, t);
  _mm512_store_pd(da, denom);
  uint32_t bits = static_cast<uint32_t>(m);
  while (bits) {
    int i = __builtin_ctz(bits);
    bits &= (bits - 1);
    if (pk.surf_idx[i] < 0) continue;
    double ti = (ta[i] < 0.0) ? 0.0 : ta[i];
    if (ti < best.dist) {
      best.dist = ti;
      best.surf_idx = pk.surf_idx[i];
      best.next_vol_idx = pk.next_vol[i];
      best.tri_id = -1;
      t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
      if (hit_det_out) *hit_det_out = da[i];
    }
  }
#else
  for (int i = 0; i < pk.count; ++i) {
    if (pk.surf_idx[i] < 0) continue;
    double nd = pk.nx[i] * dir[0] + pk.ny[i] * dir[1] + pk.nz[i] * dir[2];
    if (ray_orientation > 0 && nd <= 1e-15) continue;
    if (ray_orientation < 0 && nd >= -1e-15) continue;
    if (std::abs(nd) <= 1e-15) continue;
    double t = ((pk.px[i] - org[0]) * pk.nx[i] +
                (pk.py[i] - org[1]) * pk.ny[i] +
                (pk.pz[i] - org[2]) * pk.nz[i]) / nd;
    if (t >= -1e-11 && t < best.dist) {
      double rx = org[0] + t * dir[0] - pk.px[i];
      double ry = org[1] + t * dir[1] - pk.py[i];
      double rz = org[2] + t * dir[2] - pk.pz[i];
      double rr2 = rx * rx + ry * ry + rz * rz;
      if (rr2 >= pk.r_in2[i] * (1.0 - 1e-11) - 1e-20 &&
          rr2 <= pk.r_out2[i] * (1.0 + 1e-11) + 1e-20) {
        double ti = (t < 0.0) ? 0.0 : t;
        best.dist = ti;
        best.surf_idx = pk.surf_idx[i];
        best.next_vol_idx = pk.next_vol[i];
        best.tri_id = -1;
        t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
        if (hit_det_out) *hit_det_out = nd;
      }
    }
  }
#endif
}

void intersect_frustum_pack8_vol(
    const FrustumPack8& pk, const double org[3], const double dir[3],
    int32_t exclude_tri_id, int ray_orientation, RayHit& best, float& t_best_f, double* hit_det_out) {
  const double ox = org[0], oy = org[1], oz = org[2];
  const double ux = dir[0], uy = dir[1], uz = dir[2];
  const double uxy2 = ux * ux + uy * uy;
  const double ouxy = ox * ux + oy * uy;
  const double oxy2 = ox * ox + oy * oy;

  auto test_root = [&](int i, double t) {
    if (pk.is_disk[i] || pk.surf_idx[i] < 0) return;
    if (t < -1e-10 || t >= best.dist) return;
    if (pk.seg_uid[i] == exclude_tri_id && t < 1e-9) return;
    double zh = oz + t * uz;
    if (zh < pk.zmin[i] || zh > pk.zmax[i]) return;
    double hx = ox + t * ux, hy = oy + t * uy;
    double hr = std::sqrt(hx * hx + hy * hy);
    double ndot = pk.nr[i] * (hx * ux + hy * uy) + pk.nz[i] * hr * uz;
    if (ray_orientation > 0 && ndot <= 0.0) return;
    if (ray_orientation < 0 && ndot >= 0.0) return;
    double ti = (t < 0.0) ? 0.0 : t;
    if (ti < best.dist) {
      best.dist = ti;
      best.surf_idx = pk.surf_idx[i];
      best.next_vol_idx = pk.next_vol[i];
      best.tri_id = pk.seg_uid[i];
      t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
      if (hit_det_out) *hit_det_out = ndot;
    }
  };

#if defined(__AVX512F__) && defined(__AVX512DQ__)
  __m512d sl = _mm512_load_pd(pk.slope);
  __m512d s = _mm512_mul_pd(sl, _mm512_set1_pd(uz));
  __m512d r0 = _mm512_fmadd_pd(sl, _mm512_sub_pd(_mm512_set1_pd(oz), _mm512_load_pd(pk.z0)), _mm512_load_pd(pk.r0));
  __m512d A = _mm512_fnmadd_pd(s, s, _mm512_set1_pd(uxy2));
  __m512d B = _mm512_fnmadd_pd(r0, s, _mm512_set1_pd(ouxy));
  __m512d C = _mm512_fnmadd_pd(r0, r0, _mm512_set1_pd(oxy2));
  __m512d disc = _mm512_fmsub_pd(B, B, _mm512_mul_pd(A, C));

  __mmask8 m = _mm512_cmp_pd_mask(disc, _mm512_setzero_pd(), _CMP_GE_OQ);
  if (m) {
    __m512d sq = _mm512_sqrt_pd(_mm512_max_pd(disc, _mm512_setzero_pd()));
    __m512d invA = _mm512_div_pd(_mm512_set1_pd(1.0), A);
    __m512d t1 = _mm512_mul_pd(_mm512_sub_pd(_mm512_sub_pd(_mm512_setzero_pd(), B), sq), invA);
    __m512d t2 = _mm512_mul_pd(_mm512_sub_pd(sq, B), invA);
    __m512d z1 = _mm512_fmadd_pd(t1, _mm512_set1_pd(uz), _mm512_set1_pd(oz));
    __m512d z2 = _mm512_fmadd_pd(t2, _mm512_set1_pd(uz), _mm512_set1_pd(oz));
    __m512d zmin = _mm512_load_pd(pk.zmin), zmax = _mm512_load_pd(pk.zmax);
    __m512d vneg = _mm512_set1_pd(-1e-10);
    __m512d vbest = _mm512_set1_pd(best.dist);

    __mmask8 m1 = m & _mm512_cmp_pd_mask(t1, vneg, _CMP_GE_OQ) & _mm512_cmp_pd_mask(t1, vbest, _CMP_LT_OQ)
                    & _mm512_cmp_pd_mask(z1, zmin, _CMP_GE_OQ) & _mm512_cmp_pd_mask(z1, zmax, _CMP_LE_OQ);
    __mmask8 m2 = m & _mm512_cmp_pd_mask(t2, vneg, _CMP_GE_OQ) & _mm512_cmp_pd_mask(t2, vbest, _CMP_LT_OQ)
                    & _mm512_cmp_pd_mask(z2, zmin, _CMP_GE_OQ) & _mm512_cmp_pd_mask(z2, zmax, _CMP_LE_OQ);
    if (m1 | m2) {
      alignas(64) double t1a[8], t2a[8];
      _mm512_store_pd(t1a, t1); _mm512_store_pd(t2a, t2);
      uint32_t b1 = static_cast<uint32_t>(m1);
      while (b1) { int i = __builtin_ctz(b1); b1 &= (b1 - 1); test_root(i, t1a[i]); }
      uint32_t b2 = static_cast<uint32_t>(m2);
      while (b2) { int i = __builtin_ctz(b2); b2 &= (b2 - 1); test_root(i, t2a[i]); }
    }
  }
#else
  for (int i = 0; i < pk.count; ++i) {
    if (pk.is_disk[i] || pk.surf_idx[i] < 0) continue;
    double s = pk.slope[i] * uz;
    double r0 = pk.r0[i] + pk.slope[i] * (oz - pk.z0[i]);
    double A = uxy2 - s * s;
    double B = ouxy - r0 * s;
    double C = oxy2 - r0 * r0;
    if (std::abs(A) > 1e-18) {
      double disc = B * B - A * C;
      if (disc >= 0.0) {
        double sq = std::sqrt(disc);
        test_root(i, (-B - sq) / A);
        test_root(i, (-B + sq) / A);
      }
    } else if (std::abs(B) > 1e-18) {
      test_root(i, -0.5 * C / B);
    }
  }
#endif
  if (std::abs(uz) > 1e-15) {
    for (int i = 0; i < pk.count; ++i) {
      if (!pk.is_disk[i] || pk.surf_idx[i] < 0) continue;
      double nd = pk.nz[i] * uz;
      if (ray_orientation > 0 && nd <= 0.0) continue;
      if (ray_orientation < 0 && nd >= 0.0) continue;
      double t = (pk.z0[i] - oz) / uz;
      if (t >= -1e-10 && t < best.dist) {
        if (pk.seg_uid[i] == exclude_tri_id && t < 1e-9) continue;
        double hx = ox + t * ux, hy = oy + t * uy;
        double hr2 = hx * hx + hy * hy;
        if (hr2 >= pk.rmin2[i] && hr2 <= pk.rmax2[i]) {
          double ti = (t < 0.0) ? 0.0 : t;
          best.dist = ti;
          best.surf_idx = pk.surf_idx[i];
          best.next_vol_idx = pk.next_vol[i];
          best.tri_id = pk.seg_uid[i];
          t_best_f = std::nextafter(static_cast<float>(ti), INF_F);
          if (hit_det_out) *hit_det_out = nd;
        }
      }
    }
  }
}

} // namespace

//==============================================================================
// AnalyticScene Implementation
//==============================================================================

void AnalyticScene::clear() {
  surfs_.clear();
  vols_.clear();
  sph_nodes_.clear(); sph_packs_.clear();
  cyl_nodes_.clear(); cyl_packs_.clear();
  fr_nodes_.clear(); fr_packs_.clear();
  disk_nodes_.clear(); disk_packs_.clear();
  g_sph_nodes_.clear(); g_sph_packs_.clear();
  g_cyl_nodes_.clear(); g_cyl_packs_.clear();
  g_fr_nodes_.clear(); g_fr_packs_.clear();
  g_disk_nodes_.clear(); g_disk_packs_.clear();
  num_distilled_surfs_ = 0;
  num_distilled_tris_ = 0;
}

bool AnalyticScene::distill(const MeshInput& input, double rel_tol) {
  clear();
  const int32_t ns = static_cast<int32_t>(input.surfaces.size());
  const int32_t nv = static_cast<int32_t>(input.volumes.size());
  const int32_t nt = static_cast<int32_t>(input.triangles.size() / 3);
  if (ns == 0 || nv == 0 || nt == 0) return false;

  std::vector<std::vector<int32_t>> surf_tris(ns);
  for (int32_t i = 0; i < nt; ++i) {
    int32_t s = input.tri_surf_idx[i];
    if (s >= 0 && s < ns) surf_tris[s].push_back(i);
  }

  surfs_.resize(ns);
  int32_t d_surfs = 0;
  int64_t d_tris = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : d_surfs, d_tris)
#endif
  for (int32_t s = 0; s < ns; ++s) {
    surfs_[s] = distill_single_surface(input, s, surf_tris[s], rel_tol);
    if (surfs_[s].kind != AnalyticKind::FREEFORM) {
      d_surfs++;
      d_tris += static_cast<int64_t>(surf_tris[s].size());
    }
  }
  // Build boundary topology + cross-surface edge adjacency when any surface was distilled
  if (d_surfs > 0) {
    struct SurfBox { double lo[3], hi[3]; bool valid = false; };
    std::vector<SurfBox> sbox(ns);
    std::vector<std::vector<int32_t>> vol_surfs(nv);
    std::vector<std::vector<std::pair<int32_t, int32_t>>> bnd_edges_by_surf(ns);
    struct EdgeTriRef { int32_t s; int32_t opp_v; };
    std::unordered_map<uint64_t, std::vector<EdgeTriRef>> edge_refs;

    for (int32_t s = 0; s < ns; ++s) {
      if (input.surfaces[s].fwd_vol_idx >= 0 && input.surfaces[s].fwd_vol_idx < nv)
        vol_surfs[input.surfaces[s].fwd_vol_idx].push_back(s);
      if (input.surfaces[s].bwd_vol_idx >= 0 && input.surfaces[s].bwd_vol_idx < nv &&
          input.surfaces[s].bwd_vol_idx != input.surfaces[s].fwd_vol_idx)
        vol_surfs[input.surfaces[s].bwd_vol_idx].push_back(s);
      if (surf_tris[s].empty()) continue;
      SurfBox sb{{INF_D, INF_D, INF_D}, {-INF_D, -INF_D, -INF_D}, true};
      for (int32_t ti : surf_tris[s]) {
        int32_t vs[3] = {
            input.triangles[3 * ti + 0],
            input.triangles[3 * ti + 1],
            input.triangles[3 * ti + 2],
        };
        for (int e = 0; e < 3; ++e) {
          edge_refs[make_edge_key(vs[e], vs[(e + 1) % 3])].push_back({s, vs[(e + 2) % 3]});
        }
        for (int k = 0; k < 3; ++k) {
          const double* p = &input.vertices[3 * vs[k]];
          for (int a = 0; a < 3; ++a) {
            sb.lo[a] = std::min(sb.lo[a], p[a]);
            sb.hi[a] = std::max(sb.hi[a], p[a]);
          }
        }
      }
      sbox[s] = sb;
      if (surfs_[s].kind != AnalyticKind::FREEFORM) {
        EdgeTopology topo = analyze_surface_topology(input, surf_tris[s]);
        bnd_edges_by_surf[s] = std::move(topo.bnd_edges);
      }
    }

    // Track surface pairs that share boundary edges (conformal mating seams)
    std::unordered_set<uint64_t> mating_pairs;
    for (int32_t s = 0; s < ns; ++s) {
      for (const auto& ed : bnd_edges_by_surf[s]) {
        auto it = edge_refs.find(make_edge_key(ed.first, ed.second));
        if (it == edge_refs.end()) continue;
        for (const auto& er : it->second) {
          if (er.s != s) mating_pairs.insert(make_edge_key(s, er.s));
        }
      }
    }

    auto boxes_overlap = [](const double a_lo[3], const double a_hi[3],
                            const double b_lo[3], const double b_hi[3], double pad) -> bool {
      return (a_lo[0] - pad <= b_hi[0] && a_hi[0] + pad >= b_lo[0] &&
              a_lo[1] - pad <= b_hi[1] && a_hi[1] + pad >= b_lo[1] &&
              a_lo[2] - pad <= b_hi[2] && a_hi[2] + pad >= b_lo[2]);
    };

    auto point_dist_to_frustum_seg = [](const FrustumSeg& fs, double r, double z) -> double {
      double dr = fs.r1 - fs.r0, dz = fs.z1 - fs.z0;
      double len2 = dr * dr + dz * dz;
      double t = (len2 > 0.0) ? std::clamp(((r - fs.r0) * dr + (z - fs.z0) * dz) / len2, 0.0, 1.0) : 0.0;
      double pr = fs.r0 + t * dr - r;
      double pz = fs.z0 + t * dz - z;
      return std::sqrt(pr * pr + pz * pz);
    };

    // Estimate each distilled surface's chord-sagitta radial expansion from its triangles
    auto compute_sagitta_band = [&](int32_t s, double& r_min_out, double& r_max_out, double& sag_out) {
      const auto& sf = surfs_[s];
      r_min_out = INF_D;
      r_max_out = -INF_D;
      sag_out = 0.0;
      if (sf.kind == AnalyticKind::SPHERE) {
        for (int32_t ti : surf_tris[s]) {
          const double* p0 = &input.vertices[3 * input.triangles[3 * ti + 0]];
          const double* p1 = &input.vertices[3 * input.triangles[3 * ti + 1]];
          const double* p2 = &input.vertices[3 * input.triangles[3 * ti + 2]];
          double samples[4][3] = {
              {0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])},
              {0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2])},
              {0.5 * (p2[0] + p0[0]), 0.5 * (p2[1] + p0[1]), 0.5 * (p2[2] + p0[2])},
              {(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0},
          };
          for (int k = 0; k < 4; ++k) {
            double dx = samples[k][0] - sf.cx, dy = samples[k][1] - sf.cy, dz = samples[k][2] - sf.cz;
            double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            r_min_out = std::min(r_min_out, d);
            r_max_out = std::max(r_max_out, d);
          }
        }
        sag_out = std::max(0.0, sf.r - r_min_out);
      } else if (sf.kind == AnalyticKind::GCYL) {
        for (int32_t ti : surf_tris[s]) {
          const double* p0 = &input.vertices[3 * input.triangles[3 * ti + 0]];
          const double* p1 = &input.vertices[3 * input.triangles[3 * ti + 1]];
          const double* p2 = &input.vertices[3 * input.triangles[3 * ti + 2]];
          double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
          double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
          double nx = e1y * e2z - e1z * e2y;
          double ny = e1z * e2x - e1x * e2z;
          double nz = e1x * e2y - e1y * e2x;
          double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
          if (nl > 1e-18 && std::abs((nx * sf.ax[0] + ny * sf.ax[1] + nz * sf.ax[2]) / nl) > 0.999) {
            continue;
          }
          double samples[4][3] = {
              {0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])},
              {0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2])},
              {0.5 * (p2[0] + p0[0]), 0.5 * (p2[1] + p0[1]), 0.5 * (p2[2] + p0[2])},
              {(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0},
          };
          for (int k = 0; k < 4; ++k) {
            double dx = samples[k][0] - sf.p0[0];
            double dy = samples[k][1] - sf.p0[1];
            double dz = samples[k][2] - sf.p0[2];
            double zloc = dx * sf.ax[0] + dy * sf.ax[1] + dz * sf.ax[2];
            double rx = dx - zloc * sf.ax[0];
            double ry = dy - zloc * sf.ax[1];
            double rz = dz - zloc * sf.ax[2];
            double d = std::sqrt(rx * rx + ry * ry + rz * rz);
            r_min_out = std::min(r_min_out, d);
            r_max_out = std::max(r_max_out, d);
          }
        }
        sag_out = std::max(0.0, sf.r - r_min_out);
      } else if (sf.kind == AnalyticKind::REVOLUTION_Z) {
        double max_d = 0.0;
        for (int32_t ti : surf_tris[s]) {
          const double* p0 = &input.vertices[3 * input.triangles[3 * ti + 0]];
          const double* p1 = &input.vertices[3 * input.triangles[3 * ti + 1]];
          const double* p2 = &input.vertices[3 * input.triangles[3 * ti + 2]];
          double mx = (p0[0] + p1[0] + p2[0]) / 3.0;
          double my = (p0[1] + p1[1] + p2[1]) / 3.0;
          double mz = (p0[2] + p1[2] + p2[2]) / 3.0;
          double mr = std::sqrt(mx * mx + my * my);
          double best_d = INF_D;
          for (const auto& fs : sf.segs) {
            double d = point_dist_to_frustum_seg(fs, mr, mz);
            if (d < best_d) best_d = d;
          }
          if (best_d > max_d) max_d = best_d;
        }
        sag_out = max_d;
      }
    };

    std::vector<uint8_t> reject(ns, 0);
    for (int32_t s = 0; s < ns; ++s) {
      const auto& sf = surfs_[s];
      if (sf.kind == AnalyticKind::FREEFORM || sf.kind == AnalyticKind::DISK) continue;

      double r_min_s = 0.0, r_max_s = 0.0, sag = 0.0;
      compute_sagitta_band(s, r_min_s, r_max_s, sag);
      double eps = std::max(1e-9, 1e-6 * sag);
      double pad = sag + eps;

      auto check_vol = [&](int32_t vid) -> bool {
        if (vid < 0 || vid >= nv) return false;
        for (int32_t o : vol_surfs[vid]) {
          if (o == s || !sbox[o].valid) continue;
          if (!boxes_overlap(sf.bmin, sf.bmax, sbox[o].lo, sbox[o].hi, pad)) continue;
          bool is_mate = (mating_pairs.count(make_edge_key(s, o)) > 0);
          // Skip analytic mating seams (e.g., DISK cap or split half-cylinder sharing boundary edges)
          if (is_mate && surfs_[o].kind != AnalyticKind::FREEFORM) continue;

          for (int32_t ti : surf_tris[o]) {
            const double* p0 = &input.vertices[3 * input.triangles[3 * ti + 0]];
            const double* p1 = &input.vertices[3 * input.triangles[3 * ti + 1]];
            const double* p2 = &input.vertices[3 * input.triangles[3 * ti + 2]];
            double pts[7][3] = {
                {p0[0], p0[1], p0[2]},
                {p1[0], p1[1], p1[2]},
                {p2[0], p2[1], p2[2]},
                {0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2])},
                {0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]), 0.5 * (p1[2] + p2[2])},
                {0.5 * (p2[0] + p0[0]), 0.5 * (p2[1] + p0[1]), 0.5 * (p2[2] + p0[2])},
                {(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0},
            };
            for (int k = 0; k < 7; ++k) {
              const double* pt = pts[k];
              if (sf.kind == AnalyticKind::SPHERE) {
                double dx = pt[0] - sf.cx, dy = pt[1] - sf.cy, dz = pt[2] - sf.cz;
                double d = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (d >= r_min_s - eps && d <= sf.r + eps) return true;
              } else if (sf.kind == AnalyticKind::GCYL) {
                double dx = pt[0] - sf.p0[0], dy = pt[1] - sf.p0[1], dz = pt[2] - sf.p0[2];
                double zloc = dx * sf.ax[0] + dy * sf.ax[1] + dz * sf.ax[2];
                // On a conformal hole rim in an un-distilled plate, skip only end-plane points at z=0/len
                if (is_mate && (std::abs(zloc) <= eps || std::abs(zloc - sf.len) <= eps)) continue;
                if (zloc < -eps || zloc > sf.len + eps) continue;
                double rx = dx - zloc * sf.ax[0];
                double ry = dy - zloc * sf.ax[1];
                double rz = dz - zloc * sf.ax[2];
                double d = std::sqrt(rx * rx + ry * ry + rz * rz);
                if (d >= r_min_s - eps && d <= sf.r + eps) return true;
              } else if (sf.kind == AnalyticKind::REVOLUTION_Z) {
                if (pt[2] < sf.rev_zmin - pad || pt[2] > sf.rev_zmax + pad) continue;
                double r = std::sqrt(pt[0] * pt[0] + pt[1] * pt[1]);
                if (r < sf.rev_rmin - pad || r > sf.rev_rmax + pad) continue;
                for (const auto& fs : sf.segs) {
                  if (point_dist_to_frustum_seg(fs, r, pt[2]) <= pad) return true;
                }
              }
            }
          }
        }
        return false;
      };

      if (check_vol(sf.fwd_vol) || check_vol(sf.bwd_vol)) {
        reject[s] = 1;
      }
    }

    for (int32_t s = 0; s < ns; ++s) {
      if (reject[s]) {
        surfs_[s].kind = AnalyticKind::FREEFORM;
        surfs_[s].segs.clear();
        d_surfs--;
        d_tris -= static_cast<int64_t>(surf_tris[s].size());
      }
    }

    // Cross-surface seam-closure co-certification loop (prevents wall/cap radial gaps or orphan patches)
    auto same_cyl_line = [&](const AnalyticSurf& a, const AnalyticSurf& b, double tol) -> bool {
      if (std::abs(a.ax[0] * b.ax[0] + a.ax[1] * b.ax[1] + a.ax[2] * b.ax[2]) < 0.9999) return false;
      double d[3] = {b.p0[0] - a.p0[0], b.p0[1] - a.p0[1], b.p0[2] - a.p0[2]};
      double dz = d[0] * a.ax[0] + d[1] * a.ax[1] + d[2] * a.ax[2];
      double px = d[0] - dz * a.ax[0], py = d[1] - dz * a.ax[1], pz = d[2] - dz * a.ax[2];
      return std::sqrt(px * px + py * py + pz * pz) <= tol;
    };

    bool changed = true;
    while (changed) {
      changed = false;
      for (int32_t s = 0; s < ns; ++s) {
        const auto& sf = surfs_[s];
        if (sf.kind == AnalyticKind::DISK) {
          // Verify every circular boundary loop (outer + optional inner) mates with a surviving coaxial GCYL
          double loop_radii[2] = {sf.r, sf.r_in};
          int n_req = (sf.r_in > 0.0) ? 2 : 1;
          bool loop_matched[2] = {false, false};
          double tol = std::max(1e-6, rel_tol * sf.r);
          for (const auto& ed : bnd_edges_by_surf[s]) {
            const double* pa = &input.vertices[3 * ed.first];
            double dx = pa[0] - sf.p0[0], dy = pa[1] - sf.p0[1], dz = pa[2] - sf.p0[2];
            double z = dx * sf.ax[0] + dy * sf.ax[1] + dz * sf.ax[2];
            double rp = std::sqrt(std::max(0.0, dx * dx + dy * dy + dz * dz - z * z));
            int li = (n_req == 2 && std::abs(rp - sf.r_in) < std::abs(rp - sf.r)) ? 1 : 0;
            auto it = edge_refs.find(make_edge_key(ed.first, ed.second));
            if (it == edge_refs.end()) continue;
            for (const auto& er : it->second) {
              if (er.s == s || surfs_[er.s].kind != AnalyticKind::GCYL) continue;
              const auto& csf = surfs_[er.s];
              if (std::abs(csf.r - loop_radii[li]) <= tol && same_cyl_line(sf, csf, tol)) {
                loop_matched[li] = true;
                break;
              }
            }
          }
          bool all_ok = true;
          for (int k = 0; k < n_req; ++k) if (!loop_matched[k]) all_ok = false;
          if (!all_ok) {
            surfs_[s].kind = AnalyticKind::FREEFORM;
            d_surfs--;
            d_tris -= static_cast<int64_t>(surf_tris[s].size());
            changed = true;
          }
        } else if (sf.kind == AnalyticKind::GCYL && !sf.has_caps) {
          double tol = std::max(1e-6, rel_tol * sf.r);
          bool keep = true;
          for (const auto& ed : bnd_edges_by_surf[s]) {
            const double* pa = &input.vertices[3 * ed.first];
            const double* pb = &input.vertices[3 * ed.second];
            double za = (pa[0] - sf.p0[0]) * sf.ax[0] + (pa[1] - sf.p0[1]) * sf.ax[1] + (pa[2] - sf.p0[2]) * sf.ax[2];
            double zb = (pb[0] - sf.p0[0]) * sf.ax[0] + (pb[1] - sf.p0[1]) * sf.ax[1] + (pb[2] - sf.p0[2]) * sf.ax[2];
            bool is_rim = (std::abs(za) <= tol && std::abs(zb) <= tol) ||
                          (std::abs(za - sf.len) <= tol && std::abs(zb - sf.len) <= tol);
            auto it = edge_refs.find(make_edge_key(ed.first, ed.second));
            if (it == edge_refs.end()) { keep = false; break; }

            if (!is_rim) {
              // Axial sector seam edge: must mate with a surviving coaxial GCYL of same radius
              bool found_cyl_mate = false;
              for (const auto& er : it->second) {
                if (er.s == s || surfs_[er.s].kind != AnalyticKind::GCYL) continue;
                const auto& o = surfs_[er.s];
                if (std::abs(o.r - sf.r) <= tol && same_cyl_line(sf, o, tol)) {
                  found_cyl_mate = true;
                  break;
                }
              }
              if (!found_cyl_mate) { keep = false; break; }
            } else {
              // Circular rim edge: partner must be analytic OR strictly outward hole triangles
              for (const auto& er : it->second) {
                if (er.s == s || surfs_[er.s].kind != AnalyticKind::FREEFORM) continue;
                const double* pc = &input.vertices[3 * er.opp_v];
                double dx = pc[0] - sf.p0[0], dy = pc[1] - sf.p0[1], dz = pc[2] - sf.p0[2];
                double zc = dx * sf.ax[0] + dy * sf.ax[1] + dz * sf.ax[2];
                double rx = dx - zc * sf.ax[0], ry = dy - zc * sf.ax[1], rz = dz - zc * sf.ax[2];
                double rc = std::sqrt(rx * rx + ry * ry + rz * rz);
                if (rc <= sf.r * (1.0 + 1e-5)) { keep = false; break; }
              }
              if (!keep) break;
            }
          }
          if (!keep) {
            surfs_[s].kind = AnalyticKind::FREEFORM;
            d_surfs--;
            d_tris -= static_cast<int64_t>(surf_tris[s].size());
            changed = true;
          }
        }
      }
    }
  }

  num_distilled_surfs_ = d_surfs;
  num_distilled_tris_ = d_tris;
  if (d_surfs == 0) return false;
  return build_hierarchies(nv, ns);
}

bool AnalyticScene::build_direct(const MeshInput& input) {
  clear();
  const int32_t ns = static_cast<int32_t>(input.surfaces.size());
  const int32_t nv = static_cast<int32_t>(input.volumes.size());
  if (ns == 0 || nv == 0 || input.analytic_patches.empty()) return false;

  surfs_.resize(ns);
  std::vector<bool> active(ns, false);

  for (const auto& patch : input.analytic_patches) {
    int32_t s = patch.surf_idx;
    if (s < 0 || s >= ns) { clear(); return false; }
    AnalyticSurf& sf = surfs_[s];

    if (patch.kind == AnalyticKind::SPHERE) {
      if (!std::isfinite(patch.r) || patch.r <= 0.0) { clear(); return false; }
      sf.kind = AnalyticKind::SPHERE;
      sf.surf_idx = s;
      sf.fwd_vol = input.surfaces[s].fwd_vol_idx;
      sf.bwd_vol = input.surfaces[s].bwd_vol_idx;
      sf.sign_fwd = (patch.sign_fwd >= 0.0) ? 1.0 : -1.0;
      sf.cx = patch.p0[0]; sf.cy = patch.p0[1]; sf.cz = patch.p0[2];
      sf.r = patch.r; sf.r2 = patch.r * patch.r;
      sf.area = 4.0 * PI * sf.r2;
      sf.signed_vol = sf.sign_fwd * (4.0 / 3.0) * PI * sf.r2 * sf.r;
      sf.bmin[0] = sf.cx - sf.r; sf.bmax[0] = sf.cx + sf.r;
      sf.bmin[1] = sf.cy - sf.r; sf.bmax[1] = sf.cy + sf.r;
      sf.bmin[2] = sf.cz - sf.r; sf.bmax[2] = sf.cz + sf.r;
      active[s] = true;
    } else if (patch.kind == AnalyticKind::GCYL) {
      double ax_len = std::sqrt(patch.ax[0] * patch.ax[0] + patch.ax[1] * patch.ax[1] + patch.ax[2] * patch.ax[2]);
      if (!std::isfinite(patch.r) || patch.r <= 0.0 || !std::isfinite(patch.len) || patch.len <= 0.0 || ax_len <= 1e-12) {
        clear();
        return false;
      }
      sf.kind = AnalyticKind::GCYL;
      sf.surf_idx = s;
      sf.fwd_vol = input.surfaces[s].fwd_vol_idx;
      sf.bwd_vol = input.surfaces[s].bwd_vol_idx;
      sf.sign_fwd = (patch.sign_fwd >= 0.0) ? 1.0 : -1.0;
      for (int a = 0; a < 3; ++a) {
        sf.p0[a] = patch.p0[a];
        sf.ax[a] = patch.ax[a] / ax_len;
        sf.sec_n0[a] = patch.sec_n0[a];
        sf.sec_n1[a] = patch.sec_n1[a];
      }
      sf.r = patch.r; sf.r2 = patch.r * patch.r;
      sf.len = patch.len;
      sf.zmin = 0.0; sf.zmax = patch.len;
      sf.has_caps = patch.has_caps;
      sf.has_sector = patch.has_sector;
      sf.area = 2.0 * PI * sf.r * sf.len + (sf.has_caps ? 2.0 * PI * sf.r2 : 0.0);
      sf.signed_vol = sf.sign_fwd * (sf.has_caps ? (PI * sf.r2 * sf.len) : ((2.0 / 3.0) * PI * sf.r2 * sf.len));
      set_general_cyl_aabb(sf);
      active[s] = true;
    } else if (patch.kind == AnalyticKind::DISK) {
      double ax_len = std::sqrt(patch.ax[0] * patch.ax[0] + patch.ax[1] * patch.ax[1] + patch.ax[2] * patch.ax[2]);
      if (!std::isfinite(patch.r) || patch.r <= 0.0 || !std::isfinite(patch.r_in) || patch.r_in < 0.0 ||
          patch.r_in >= patch.r || ax_len <= 1e-12) {
        clear();
        return false;
      }
      sf.kind = AnalyticKind::DISK;
      sf.surf_idx = s;
      sf.fwd_vol = input.surfaces[s].fwd_vol_idx;
      sf.bwd_vol = input.surfaces[s].bwd_vol_idx;
      sf.sign_fwd = (patch.sign_fwd >= 0.0) ? 1.0 : -1.0;
      for (int a = 0; a < 3; ++a) {
        sf.p0[a] = patch.p0[a];
        sf.ax[a] = patch.ax[a] / ax_len;
      }
      sf.cx = sf.p0[0]; sf.cy = sf.p0[1]; sf.cz = sf.p0[2];
      sf.r = patch.r; sf.r2 = sf.r * sf.r;
      sf.r_in = patch.r_in; sf.r_in2 = sf.r_in * sf.r_in;
      sf.area = PI * (sf.r2 - sf.r_in2);
      double p_dot_n = sf.sign_fwd * (sf.p0[0] * sf.ax[0] + sf.p0[1] * sf.ax[1] + sf.p0[2] * sf.ax[2]);
      sf.signed_vol = p_dot_n * sf.area / 3.0;
      for (int a = 0; a < 3; ++a) {
        double ext = sf.r * std::sqrt(std::max(0.0, 1.0 - sf.ax[a] * sf.ax[a]));
        sf.bmin[a] = sf.p0[a] - ext;
        sf.bmax[a] = sf.p0[a] + ext;
      }
      active[s] = true;
    } else if (patch.kind == AnalyticKind::REVOLUTION_Z) {
      double r0 = patch.ax[0], z0 = patch.ax[1], r1 = patch.ax[2], z1 = patch.len;
      double dr = r1 - r0, dz = z1 - z0;
      double slen = std::sqrt(dr * dr + dz * dz);
      if (!std::isfinite(r0) || !std::isfinite(z0) || !std::isfinite(r1) || !std::isfinite(z1) ||
          r0 < 0.0 || r1 < 0.0 || slen <= 1e-12) {
        clear();
        return false;
      }
      sf.kind = AnalyticKind::REVOLUTION_Z;
      sf.surf_idx = s;
      sf.fwd_vol = input.surfaces[s].fwd_vol_idx;
      sf.bwd_vol = input.surfaces[s].bwd_vol_idx;
      sf.sign_fwd = (patch.sign_fwd >= 0.0) ? 1.0 : -1.0;

      FrustumSeg fs{};
      fs.r0 = r0; fs.z0 = z0; fs.r1 = r1; fs.z1 = z1;
      double n_r = dz / slen, n_z = -dr / slen;
      if (dz < 0.0) { n_r = -n_r; n_z = -n_z; }
      fs.nr = sf.sign_fwd * n_r;
      fs.nz = sf.sign_fwd * n_z;
      fs.zmin = std::min(z0, z1); fs.zmax = std::max(z0, z1);
      fs.rmin = std::min(r0, r1); fs.rmax = std::max(r0, r1);
      fs.is_disk = (std::abs(dz) <= 1e-12);
      fs.slope = fs.is_disk ? 0.0 : (dr / dz);
      sf.segs.push_back(fs);

      double seg_area = PI * (r0 + r1) * slen;
      double r2_avg = (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
      double rz_avg = (2.0 * r0 * z0 + r0 * z1 + r1 * z0 + 2.0 * r1 * z1) / 6.0;
      sf.area += seg_area;
      sf.signed_vol += (2.0 * PI * slen / 3.0) * (r2_avg * fs.nr + rz_avg * fs.nz);

      if (!active[s]) {
        sf.rev_rmin = fs.rmin; sf.rev_rmax = fs.rmax;
        sf.rev_zmin = fs.zmin; sf.rev_zmax = fs.zmax;
      } else {
        sf.rev_rmin = std::min(sf.rev_rmin, fs.rmin);
        sf.rev_rmax = std::max(sf.rev_rmax, fs.rmax);
        sf.rev_zmin = std::min(sf.rev_zmin, fs.zmin);
        sf.rev_zmax = std::max(sf.rev_zmax, fs.zmax);
      }
      sf.bmin[0] = -sf.rev_rmax; sf.bmax[0] = sf.rev_rmax;
      sf.bmin[1] = -sf.rev_rmax; sf.bmax[1] = sf.rev_rmax;
      sf.bmin[2] = sf.rev_zmin;  sf.bmax[2] = sf.rev_zmax;
      active[s] = true;
    } else {
      clear();
      return false;
    }
  }

  int32_t d_surfs = 0;
  for (bool a : active) {
    if (a) d_surfs++;
  }
  num_distilled_surfs_ = d_surfs;
  num_distilled_tris_ = 0;
  if (d_surfs == 0) return false;
  return build_hierarchies(nv, ns);
}

bool AnalyticScene::build_hierarchies(int32_t nv, int32_t ns) {

  // Helper lambdas to build L1-resident BVH8 + 8-wide packs for spheres, cyls, frusta
  struct SphRec { int32_t s, nxt, bwd; double sign; };
  struct CylRec { int32_t s, nxt, bwd; double sign; };
  struct FrRec { FrustumSeg fs; int32_t s, nxt, bwd, uid; double side; };
  struct DiskRec { int32_t s, nxt, bwd; double sign; };

  auto build_sph_hier = [&](const std::vector<SphRec>& recs,
                            std::vector<ASDBVH8Node>& out_nodes,
                            std::vector<SpherePack8>& out_packs,
                            int32_t& node_off, int32_t& node_cnt,
                            int32_t& pack_off, int32_t& pack_cnt) {
    node_off = static_cast<int32_t>(out_nodes.size());
    pack_off = static_cast<int32_t>(out_packs.size());
    if (recs.empty()) { node_cnt = pack_cnt = 0; return; }

    auto emit_sph = [&](const std::vector<SphRec>& chunk) -> int32_t {
      int32_t local_idx = static_cast<int32_t>(out_packs.size()) - pack_off;
      SpherePack8 pk{};
      pk.count = static_cast<int32_t>(chunk.size());
      for (int k = 0; k < 8; ++k) {
        if (k < pk.count) {
          const auto& rc = chunk[k];
          const auto& sf = surfs_[rc.s];
          pk.cx[k] = sf.cx; pk.cy[k] = sf.cy; pk.cz[k] = sf.cz; pk.r2[k] = sf.r2;
          pk.sign[k] = rc.sign;
          pk.surf_idx[k] = rc.s;
          pk.next_vol[k] = rc.nxt;
          pk.bwd_vol[k] = rc.bwd;
        } else {
          pk.surf_idx[k] = -1; pk.r2[k] = -1.0;
        }
      }
      out_packs.push_back(pk);
      return local_idx;
    };

    if (recs.size() <= 8) {
      emit_sph(recs);
      node_cnt = 0;
      pack_cnt = 1;
      return;
    }

    std::vector<PrimBox> prims(recs.size());
    AABB64 gbb;
    for (size_t i = 0; i < recs.size(); ++i) {
      const auto& sf = surfs_[recs[i].s];
      prims[i].orig_idx = static_cast<int32_t>(i);
      prims[i].bb.expand(sf.bmin); prims[i].bb.expand(sf.bmax);
      gbb.expand(prims[i].bb);
      prims[i].c[0] = sf.cx; prims[i].c[1] = sf.cy; prims[i].c[2] = sf.cz;
    }
    double pad = 1e-5 * std::max({gbb.hi[0] - gbb.lo[0], gbb.hi[1] - gbb.lo[1], gbb.hi[2] - gbb.lo[2], 1.0});
    std::vector<BinNode> bn;
    int32_t root = build_bin_bvh(bn, prims, 0, static_cast<int32_t>(prims.size()));
    std::vector<ASDBVH8Node> local_nodes;
    collapse_asd_bvh8(bn, root, local_nodes, pad, [&](int32_t first, int32_t count) -> int32_t {
      std::vector<SphRec> chunk;
      chunk.reserve(count);
      for (int32_t i = 0; i < count; ++i) chunk.push_back(recs[prims[first + i].orig_idx]);
      return emit_sph(chunk);
    });
    out_nodes.insert(out_nodes.end(), local_nodes.begin(), local_nodes.end());
    node_cnt = static_cast<int32_t>(local_nodes.size());
    pack_cnt = static_cast<int32_t>(out_packs.size()) - pack_off;
  };

  auto build_cyl_hier = [&](const std::vector<CylRec>& recs,
                            std::vector<ASDBVH8Node>& out_nodes,
                            std::vector<CylPack8>& out_packs,
                            int32_t& node_off, int32_t& node_cnt,
                            int32_t& pack_off, int32_t& pack_cnt) {
    node_off = static_cast<int32_t>(out_nodes.size());
    pack_off = static_cast<int32_t>(out_packs.size());
    if (recs.empty()) { node_cnt = pack_cnt = 0; return; }

    auto emit_cyl = [&](const std::vector<CylRec>& chunk) -> int32_t {
      int32_t local_idx = static_cast<int32_t>(out_packs.size()) - pack_off;
      CylPack8 pk{};
      pk.count = static_cast<int32_t>(chunk.size());
      for (int k = 0; k < 8; ++k) {
        if (k < pk.count) {
          const auto& rc = chunk[k];
          const auto& sf = surfs_[rc.s];
          pk.px[k] = sf.p0[0]; pk.py[k] = sf.p0[1]; pk.pz[k] = sf.p0[2];
          pk.ux[k] = sf.ax[0]; pk.uy[k] = sf.ax[1]; pk.uz[k] = sf.ax[2];
          pk.r2[k] = sf.r2; pk.len[k] = sf.len;
          pk.sn0x[k] = sf.sec_n0[0]; pk.sn0y[k] = sf.sec_n0[1]; pk.sn0z[k] = sf.sec_n0[2];
          pk.sn1x[k] = sf.sec_n1[0]; pk.sn1y[k] = sf.sec_n1[1]; pk.sn1z[k] = sf.sec_n1[2];
          pk.has_caps[k] = sf.has_caps ? 1 : 0;
          pk.has_sector[k] = sf.has_sector ? 1 : 0;
          pk.sign[k] = rc.sign;
          pk.surf_idx[k] = rc.s;
          pk.next_vol[k] = rc.nxt;
          pk.bwd_vol[k] = rc.bwd;
        } else {
          pk.surf_idx[k] = -1; pk.r2[k] = -1.0; pk.uz[k] = 1.0;
        }
      }
      out_packs.push_back(pk);
      return local_idx;
    };

    if (recs.size() <= 8) {
      emit_cyl(recs);
      node_cnt = 0;
      pack_cnt = 1;
      return;
    }

    std::vector<PrimBox> prims(recs.size());
    AABB64 gbb;
    for (size_t i = 0; i < recs.size(); ++i) {
      const auto& sf = surfs_[recs[i].s];
      prims[i].orig_idx = static_cast<int32_t>(i);
      prims[i].bb.expand(sf.bmin); prims[i].bb.expand(sf.bmax);
      gbb.expand(prims[i].bb);
      prims[i].c[0] = sf.cx; prims[i].c[1] = sf.cy; prims[i].c[2] = sf.cz;
    }
    double pad = 1e-5 * std::max({gbb.hi[0] - gbb.lo[0], gbb.hi[1] - gbb.lo[1], gbb.hi[2] - gbb.lo[2], 1.0});
    std::vector<BinNode> bn;
    int32_t root = build_bin_bvh(bn, prims, 0, static_cast<int32_t>(prims.size()));
    std::vector<ASDBVH8Node> local_nodes;
    collapse_asd_bvh8(bn, root, local_nodes, pad, [&](int32_t first, int32_t count) -> int32_t {
      std::vector<CylRec> chunk;
      chunk.reserve(count);
      for (int32_t i = 0; i < count; ++i) chunk.push_back(recs[prims[first + i].orig_idx]);
      return emit_cyl(chunk);
    });
    out_nodes.insert(out_nodes.end(), local_nodes.begin(), local_nodes.end());
    node_cnt = static_cast<int32_t>(local_nodes.size());
    pack_cnt = static_cast<int32_t>(out_packs.size()) - pack_off;
  };

  auto build_fr_hier = [&](const std::vector<FrRec>& recs,
                           std::vector<ASDBVH8Node>& out_nodes,
                           std::vector<FrustumPack8>& out_packs,
                           int32_t& node_off, int32_t& node_cnt,
                           int32_t& pack_off, int32_t& pack_cnt) {
    node_off = static_cast<int32_t>(out_nodes.size());
    pack_off = static_cast<int32_t>(out_packs.size());
    if (recs.empty()) { node_cnt = pack_cnt = 0; return; }

    auto emit_fr = [&](const std::vector<FrRec>& chunk) -> int32_t {
      int32_t local_idx = static_cast<int32_t>(out_packs.size()) - pack_off;
      FrustumPack8 pk{};
      pk.count = static_cast<int32_t>(chunk.size());
      for (int k = 0; k < 8; ++k) {
        if (k < pk.count) {
          const auto& f = chunk[k];
          pk.r0[k] = f.fs.r0; pk.z0[k] = f.fs.z0; pk.slope[k] = f.fs.slope;
          pk.zmin[k] = f.fs.zmin - 1e-9; pk.zmax[k] = f.fs.zmax + 1e-9;
          pk.rmin2[k] = f.fs.rmin * f.fs.rmin * (1.0 - 1e-9);
          pk.rmax2[k] = f.fs.rmax * f.fs.rmax * (1.0 + 1e-9);
          pk.nr[k] = f.fs.nr * f.side; pk.nz[k] = f.fs.nz * f.side;
          pk.surf_idx[k] = f.s; pk.next_vol[k] = f.nxt; pk.bwd_vol[k] = f.bwd;
          pk.seg_uid[k] = f.uid;
          pk.is_disk[k] = f.fs.is_disk ? 1 : 0;
        } else {
          pk.surf_idx[k] = -1; pk.zmin[k] = 1e30; pk.zmax[k] = -1e30;
        }
      }
      out_packs.push_back(pk);
      return local_idx;
    };

    if (recs.size() <= 16) {
      for (size_t i = 0; i < recs.size(); i += 8) {
        std::vector<FrRec> chunk(recs.begin() + i, recs.begin() + std::min(recs.size(), i + 8));
        emit_fr(chunk);
      }
      node_cnt = 0;
      pack_cnt = static_cast<int32_t>(out_packs.size()) - pack_off;
      return;
    }

    std::vector<PrimBox> prims(recs.size());
    AABB64 gbb;
    for (size_t i = 0; i < recs.size(); ++i) {
      const auto& fs = recs[i].fs;
      prims[i].orig_idx = static_cast<int32_t>(i);
      double lo[3] = {-fs.rmax, -fs.rmax, fs.zmin};
      double hi[3] = {fs.rmax, fs.rmax, fs.zmax};
      prims[i].bb.expand(lo); prims[i].bb.expand(hi);
      gbb.expand(prims[i].bb);
      prims[i].c[0] = 0.0; prims[i].c[1] = 0.0; prims[i].c[2] = 0.5 * (fs.zmin + fs.zmax);
    }
    double pad = 1e-5 * std::max({gbb.hi[0] - gbb.lo[0], gbb.hi[1] - gbb.lo[1], gbb.hi[2] - gbb.lo[2], 1.0});
    std::vector<BinNode> bn;
    int32_t root = build_bin_bvh(bn, prims, 0, static_cast<int32_t>(prims.size()));
    std::vector<ASDBVH8Node> local_nodes;
    collapse_asd_bvh8(bn, root, local_nodes, pad, [&](int32_t first, int32_t count) -> int32_t {
      std::vector<FrRec> chunk;
      chunk.reserve(count);
      for (int32_t i = 0; i < count; ++i) chunk.push_back(recs[prims[first + i].orig_idx]);
      return emit_fr(chunk);
    });
    out_nodes.insert(out_nodes.end(), local_nodes.begin(), local_nodes.end());
    node_cnt = static_cast<int32_t>(local_nodes.size());
    pack_cnt = static_cast<int32_t>(out_packs.size()) - pack_off;
  };

  auto build_disk_hier = [&](const std::vector<DiskRec>& recs,
                             std::vector<ASDBVH8Node>& out_nodes,
                             std::vector<DiskPack8>& out_packs,
                             int32_t& node_off, int32_t& node_cnt,
                             int32_t& pack_off, int32_t& pack_cnt) {
    node_off = static_cast<int32_t>(out_nodes.size());
    pack_off = static_cast<int32_t>(out_packs.size());
    if (recs.empty()) { node_cnt = pack_cnt = 0; return; }

    auto emit_disk = [&](const std::vector<DiskRec>& chunk) -> int32_t {
      int32_t local_idx = static_cast<int32_t>(out_packs.size()) - pack_off;
      DiskPack8 pk{};
      pk.count = static_cast<int32_t>(chunk.size());
      for (int k = 0; k < 8; ++k) {
        if (k < pk.count) {
          const auto& rc = chunk[k];
          const auto& sf = surfs_[rc.s];
          pk.px[k] = sf.p0[0]; pk.py[k] = sf.p0[1]; pk.pz[k] = sf.p0[2];
          pk.nx[k] = rc.sign * sf.ax[0];
          pk.ny[k] = rc.sign * sf.ax[1];
          pk.nz[k] = rc.sign * sf.ax[2];
          pk.r_in2[k] = sf.r_in2;
          pk.r_out2[k] = sf.r2;
          pk.surf_idx[k] = rc.s;
          pk.next_vol[k] = rc.nxt;
          pk.bwd_vol[k] = rc.bwd;
        } else {
          pk.surf_idx[k] = -1; pk.r_out2[k] = -1.0; pk.nz[k] = 1.0;
        }
      }
      out_packs.push_back(pk);
      return local_idx;
    };

    if (recs.size() <= 8) {
      emit_disk(recs);
      node_cnt = 0;
      pack_cnt = 1;
      return;
    }

    std::vector<PrimBox> prims(recs.size());
    AABB64 gbb;
    for (size_t i = 0; i < recs.size(); ++i) {
      const auto& sf = surfs_[recs[i].s];
      prims[i].orig_idx = static_cast<int32_t>(i);
      prims[i].bb.expand(sf.bmin); prims[i].bb.expand(sf.bmax);
      gbb.expand(prims[i].bb);
      prims[i].c[0] = sf.p0[0]; prims[i].c[1] = sf.p0[1]; prims[i].c[2] = sf.p0[2];
    }
    double pad = 1e-5 * std::max({gbb.hi[0] - gbb.lo[0], gbb.hi[1] - gbb.lo[1], gbb.hi[2] - gbb.lo[2], 1.0});
    std::vector<BinNode> bn;
    int32_t root = build_bin_bvh(bn, prims, 0, static_cast<int32_t>(prims.size()));
    std::vector<ASDBVH8Node> local_nodes;
    collapse_asd_bvh8(bn, root, local_nodes, pad, [&](int32_t first, int32_t count) -> int32_t {
      std::vector<DiskRec> chunk;
      chunk.reserve(count);
      for (int32_t i = 0; i < count; ++i) chunk.push_back(recs[prims[first + i].orig_idx]);
      return emit_disk(chunk);
    });
    out_nodes.insert(out_nodes.end(), local_nodes.begin(), local_nodes.end());
    node_cnt = static_cast<int32_t>(local_nodes.size());
    pack_cnt = static_cast<int32_t>(out_packs.size()) - pack_off;
  };

  // Assign unique negative segment IDs for revolution frusta (<= -1000000)
  std::vector<int32_t> surf_seg_base(ns, 0);
  int32_t next_seg_uid = 0;
  for (int32_t s = 0; s < ns; ++s) {
    surf_seg_base[s] = next_seg_uid;
    next_seg_uid += static_cast<int32_t>(surfs_[s].segs.size());
  }

  // Build per-volume analytic hierarchies
  vols_.resize(nv);
  for (int32_t v = 0; v < nv; ++v) {
    std::vector<SphRec> vsph;
    std::vector<CylRec> vcyl;
    std::vector<FrRec> vfr;
    std::vector<DiskRec> vdisk;
    for (int32_t s = 0; s < ns; ++s) {
      if (surfs_[s].kind == AnalyticKind::FREEFORM) continue;
      double side = 0.0;
      int32_t nxt = -1;
      if (surfs_[s].fwd_vol == v) { side = 1.0; nxt = surfs_[s].bwd_vol; }
      else if (surfs_[s].bwd_vol == v) { side = -1.0; nxt = surfs_[s].fwd_vol; }
      else continue;

      if (surfs_[s].kind == AnalyticKind::SPHERE) {
        vsph.push_back({s, nxt, v, side * surfs_[s].sign_fwd});
      } else if (surfs_[s].kind == AnalyticKind::GCYL) {
        vcyl.push_back({s, nxt, v, side * surfs_[s].sign_fwd});
      } else if (surfs_[s].kind == AnalyticKind::REVOLUTION_Z) {
        int32_t base = surf_seg_base[s];
        for (size_t k = 0; k < surfs_[s].segs.size(); ++k) {
          vfr.push_back({surfs_[s].segs[k], s, nxt, v, -(1000000 + base + static_cast<int32_t>(k)), side});
        }
      } else if (surfs_[s].kind == AnalyticKind::DISK) {
        vdisk.push_back({s, nxt, v, side * surfs_[s].sign_fwd});
      }
    }
    auto& va = vols_[v];
    va.has_any = (!vsph.empty() || !vcyl.empty() || !vfr.empty() || !vdisk.empty());
    build_sph_hier(vsph, sph_nodes_, sph_packs_, va.sph_node_off, va.sph_node_cnt, va.sph_pack_off, va.sph_pack_cnt);
    build_cyl_hier(vcyl, cyl_nodes_, cyl_packs_, va.cyl_node_off, va.cyl_node_cnt, va.cyl_pack_off, va.cyl_pack_cnt);
    build_fr_hier(vfr, fr_nodes_, fr_packs_, va.fr_node_off, va.fr_node_cnt, va.fr_pack_off, va.fr_pack_cnt);
    build_disk_hier(vdisk, disk_nodes_, disk_packs_, va.disk_node_off, va.disk_node_cnt, va.disk_pack_off, va.disk_pack_cnt);
  }

  // Build global hierarchies (each distilled surface once, with fwd_vol orientation)
  std::vector<SphRec> gsph;
  std::vector<CylRec> gcyl;
  std::vector<FrRec> gfr;
  std::vector<DiskRec> gdisk;
  for (int32_t s = 0; s < ns; ++s) {
    if (surfs_[s].kind == AnalyticKind::SPHERE) {
      gsph.push_back({s, surfs_[s].fwd_vol, surfs_[s].bwd_vol, surfs_[s].sign_fwd});
    } else if (surfs_[s].kind == AnalyticKind::GCYL) {
      gcyl.push_back({s, surfs_[s].fwd_vol, surfs_[s].bwd_vol, surfs_[s].sign_fwd});
    } else if (surfs_[s].kind == AnalyticKind::REVOLUTION_Z) {
      int32_t base = surf_seg_base[s];
      for (size_t k = 0; k < surfs_[s].segs.size(); ++k) {
        gfr.push_back({surfs_[s].segs[k], s, surfs_[s].fwd_vol, surfs_[s].bwd_vol,
                       -(1000000 + base + static_cast<int32_t>(k)), 1.0});
      }
    } else if (surfs_[s].kind == AnalyticKind::DISK) {
      gdisk.push_back({s, surfs_[s].fwd_vol, surfs_[s].bwd_vol, surfs_[s].sign_fwd});
    }
  }
  int32_t d1, d2, d3, d4;
  build_sph_hier(gsph, g_sph_nodes_, g_sph_packs_, d1, d2, d3, d4);
  build_cyl_hier(gcyl, g_cyl_nodes_, g_cyl_packs_, d1, d2, d3, d4);
  build_fr_hier(gfr, g_fr_nodes_, g_fr_packs_, d1, d2, d3, d4);
  build_disk_hier(gdisk, g_disk_nodes_, g_disk_packs_, d1, d2, d3, d4);
  return true;
}

void AnalyticScene::ray_fire_volume(
    int32_t vol_idx, const double org[3], const double dir[3],
    int32_t exclude_tri_id, int ray_orientation, RayHit& best, double* hit_det_out) const {
  const auto& va = vols_[vol_idx];
  if (!va.has_any) return;

  float t_best_f = (best.dist < INF_D) ? std::nextafter(static_cast<float>(best.dist), INF_F) : INF_F;
  ASDRay ray;
  bool ray_inited = false;
  auto ensure_ray = [&]() {
    if (!ray_inited) { ray.init(org, dir); ray_inited = true; }
  };

  if (va.sph_pack_cnt > 0) {
    if (va.sph_node_cnt == 0) {
      for (int32_t p = 0; p < va.sph_pack_cnt; ++p)
        intersect_sphere_pack8_vol(sph_packs_[va.sph_pack_off + p], org, dir, ray_orientation, best, t_best_f, hit_det_out);
    } else {
      ensure_ray();
      const SpherePack8* base = &sph_packs_[va.sph_pack_off];
      traverse_asd_bvh8(&sph_nodes_[va.sph_node_off], va.sph_node_cnt, ray, t_best_f, [&](int32_t lp) {
        intersect_sphere_pack8_vol(base[lp], org, dir, ray_orientation, best, t_best_f, hit_det_out);
      });
    }
  }

  if (va.cyl_pack_cnt > 0) {
    if (va.cyl_node_cnt == 0) {
      for (int32_t p = 0; p < va.cyl_pack_cnt; ++p)
        intersect_cyl_pack8_vol(cyl_packs_[va.cyl_pack_off + p], org, dir, ray_orientation, best, t_best_f, hit_det_out);
    } else {
      ensure_ray();
      const CylPack8* base = &cyl_packs_[va.cyl_pack_off];
      traverse_asd_bvh8(&cyl_nodes_[va.cyl_node_off], va.cyl_node_cnt, ray, t_best_f, [&](int32_t lp) {
        intersect_cyl_pack8_vol(base[lp], org, dir, ray_orientation, best, t_best_f, hit_det_out);
      });
    }
  }

  if (va.fr_pack_cnt > 0) {
    if (va.fr_node_cnt == 0) {
      for (int32_t p = 0; p < va.fr_pack_cnt; ++p)
        intersect_frustum_pack8_vol(fr_packs_[va.fr_pack_off + p], org, dir, exclude_tri_id, ray_orientation, best, t_best_f, hit_det_out);
    } else {
      ensure_ray();
      const FrustumPack8* base = &fr_packs_[va.fr_pack_off];
      traverse_asd_bvh8(&fr_nodes_[va.fr_node_off], va.fr_node_cnt, ray, t_best_f, [&](int32_t lp) {
        intersect_frustum_pack8_vol(base[lp], org, dir, exclude_tri_id, ray_orientation, best, t_best_f, hit_det_out);
      });
    }
  }

  if (va.disk_pack_cnt > 0) {
    if (va.disk_node_cnt == 0) {
      for (int32_t p = 0; p < va.disk_pack_cnt; ++p)
        intersect_disk_pack8_vol(disk_packs_[va.disk_pack_off + p], org, dir, ray_orientation, best, t_best_f, hit_det_out);
    } else {
      ensure_ray();
      const DiskPack8* base = &disk_packs_[va.disk_pack_off];
      traverse_asd_bvh8(&disk_nodes_[va.disk_node_off], va.disk_node_cnt, ray, t_best_f, [&](int32_t lp) {
        intersect_disk_pack8_vol(base[lp], org, dir, ray_orientation, best, t_best_f, hit_det_out);
      });
    }
  }
}

void AnalyticScene::ray_fire_global(
    const double org[3], const double dir[3], double& best_dist, int32_t& best_vol) const {
  if (empty()) return;
  RayHit tmp;
  tmp.dist = best_dist;
  double det = 0.0;
  float t_best_f = (best_dist < INF_D) ? std::nextafter(static_cast<float>(best_dist), INF_F) : INF_F;
  ASDRay ray;
  ray.init(org, dir);

  auto record_hit = [&](double prev_d) {
    if (tmp.dist < prev_d && tmp.surf_idx >= 0) {
      best_dist = tmp.dist;
      const auto& sf = surfs_[tmp.surf_idx];
      best_vol = (det > 0.0) ? sf.fwd_vol : sf.bwd_vol;
    }
  };

  if (!g_sph_packs_.empty()) {
    if (g_sph_nodes_.empty()) {
      for (const auto& pk : g_sph_packs_) {
        double pd = tmp.dist;
        intersect_sphere_pack8_vol(pk, org, dir, 0, tmp, t_best_f, &det);
        record_hit(pd);
      }
    } else {
      traverse_asd_bvh8(g_sph_nodes_.data(), static_cast<int32_t>(g_sph_nodes_.size()), ray, t_best_f, [&](int32_t lp) {
        double pd = tmp.dist;
        intersect_sphere_pack8_vol(g_sph_packs_[lp], org, dir, 0, tmp, t_best_f, &det);
        record_hit(pd);
      });
    }
  }

  if (!g_cyl_packs_.empty()) {
    if (g_cyl_nodes_.empty()) {
      for (const auto& pk : g_cyl_packs_) {
        double pd = tmp.dist;
        intersect_cyl_pack8_vol(pk, org, dir, 0, tmp, t_best_f, &det);
        record_hit(pd);
      }
    } else {
      traverse_asd_bvh8(g_cyl_nodes_.data(), static_cast<int32_t>(g_cyl_nodes_.size()), ray, t_best_f, [&](int32_t lp) {
        double pd = tmp.dist;
        intersect_cyl_pack8_vol(g_cyl_packs_[lp], org, dir, 0, tmp, t_best_f, &det);
        record_hit(pd);
      });
    }
  }

  if (!g_fr_packs_.empty()) {
    if (g_fr_nodes_.empty()) {
      for (const auto& pk : g_fr_packs_) {
        double pd = tmp.dist;
        intersect_frustum_pack8_vol(pk, org, dir, -1, 0, tmp, t_best_f, &det);
        record_hit(pd);
      }
    } else {
      traverse_asd_bvh8(g_fr_nodes_.data(), static_cast<int32_t>(g_fr_nodes_.size()), ray, t_best_f, [&](int32_t lp) {
        double pd = tmp.dist;
        intersect_frustum_pack8_vol(g_fr_packs_[lp], org, dir, -1, 0, tmp, t_best_f, &det);
        record_hit(pd);
      });
    }
  }

  if (!g_disk_packs_.empty()) {
    if (g_disk_nodes_.empty()) {
      for (const auto& pk : g_disk_packs_) {
        double pd = tmp.dist;
        intersect_disk_pack8_vol(pk, org, dir, 0, tmp, t_best_f, &det);
        record_hit(pd);
      }
    } else {
      traverse_asd_bvh8(g_disk_nodes_.data(), static_cast<int32_t>(g_disk_nodes_.size()), ray, t_best_f, [&](int32_t lp) {
        double pd = tmp.dist;
        intersect_disk_pack8_vol(g_disk_packs_[lp], org, dir, 0, tmp, t_best_f, &det);
        record_hit(pd);
      });
    }
  }
}

double AnalyticScene::ray_fire_surface(
    int32_t surf_idx, const double org[3], const double dir[3]) const {
  if (!is_distilled(surf_idx)) return INF_D;
  const auto& sf = surfs_[surf_idx];
  RayHit best;
  float tf = INF_F;
  if (sf.kind == AnalyticKind::SPHERE) {
    SpherePack8 pk{}; pk.count = 1;
    pk.cx[0] = sf.cx; pk.cy[0] = sf.cy; pk.cz[0] = sf.cz; pk.r2[0] = sf.r2;
    pk.sign[0] = sf.sign_fwd; pk.surf_idx[0] = surf_idx; pk.next_vol[0] = -1;
    intersect_sphere_pack8_vol(pk, org, dir, 0, best, tf, nullptr);
  } else if (sf.kind == AnalyticKind::GCYL) {
    CylPack8 pk{}; pk.count = 1;
    pk.px[0] = sf.p0[0]; pk.py[0] = sf.p0[1]; pk.pz[0] = sf.p0[2];
    pk.ux[0] = sf.ax[0]; pk.uy[0] = sf.ax[1]; pk.uz[0] = sf.ax[2];
    pk.r2[0] = sf.r2; pk.len[0] = sf.len;
    pk.sn0x[0] = sf.sec_n0[0]; pk.sn0y[0] = sf.sec_n0[1]; pk.sn0z[0] = sf.sec_n0[2];
    pk.sn1x[0] = sf.sec_n1[0]; pk.sn1y[0] = sf.sec_n1[1]; pk.sn1z[0] = sf.sec_n1[2];
    pk.has_caps[0] = sf.has_caps ? 1 : 0;
    pk.has_sector[0] = sf.has_sector ? 1 : 0;
    pk.sign[0] = sf.sign_fwd; pk.surf_idx[0] = surf_idx; pk.next_vol[0] = -1;
    intersect_cyl_pack8_vol(pk, org, dir, 0, best, tf, nullptr);
  } else if (sf.kind == AnalyticKind::DISK) {
    DiskPack8 pk{}; pk.count = 1;
    pk.px[0] = sf.p0[0]; pk.py[0] = sf.p0[1]; pk.pz[0] = sf.p0[2];
    pk.nx[0] = sf.sign_fwd * sf.ax[0];
    pk.ny[0] = sf.sign_fwd * sf.ax[1];
    pk.nz[0] = sf.sign_fwd * sf.ax[2];
    pk.r_in2[0] = sf.r_in2; pk.r_out2[0] = sf.r2;
    pk.surf_idx[0] = surf_idx; pk.next_vol[0] = -1;
    intersect_disk_pack8_vol(pk, org, dir, 0, best, tf, nullptr);
  } else if (sf.kind == AnalyticKind::REVOLUTION_Z) {
    for (size_t i = 0; i < sf.segs.size(); i += 8) {
      FrustumPack8 pk{}; pk.count = static_cast<int32_t>(std::min<size_t>(8, sf.segs.size() - i));
      for (int k = 0; k < 8; ++k) {
        if (k < pk.count) {
          const auto& fs = sf.segs[i + k];
          pk.r0[k] = fs.r0; pk.z0[k] = fs.z0; pk.slope[k] = fs.slope;
          pk.zmin[k] = fs.zmin - 1e-9; pk.zmax[k] = fs.zmax + 1e-9;
          pk.rmin2[k] = fs.rmin * fs.rmin * (1.0 - 1e-9);
          pk.rmax2[k] = fs.rmax * fs.rmax * (1.0 + 1e-9);
          pk.nr[k] = fs.nr; pk.nz[k] = fs.nz;
          pk.surf_idx[k] = surf_idx; pk.next_vol[k] = -1; pk.seg_uid[k] = -1;
          pk.is_disk[k] = fs.is_disk ? 1 : 0;
        } else {
          pk.surf_idx[k] = -1; pk.zmin[k] = 1e30; pk.zmax[k] = -1e30;
        }
      }
      intersect_frustum_pack8_vol(pk, org, dir, -1, 0, best, tf, nullptr);
    }
  }
  return best.dist;
}

double AnalyticScene::closest_dist2_global(const double pt[3]) const {
  if (empty()) return INF_D;
  double best_d2 = INF_D;
  const double pr_xy = std::sqrt(pt[0] * pt[0] + pt[1] * pt[1]);
  for (const auto& sf : surfs_) {
    if (sf.kind == AnalyticKind::SPHERE) {
      double dx = pt[0] - sf.cx, dy = pt[1] - sf.cy, dz = pt[2] - sf.cz;
      double d = std::abs(std::sqrt(dx * dx + dy * dy + dz * dz) - sf.r);
      if (d * d < best_d2) best_d2 = d * d;
    } else if (sf.kind == AnalyticKind::GCYL) {
      double dx = pt[0] - sf.p0[0], dy = pt[1] - sf.p0[1], dz = pt[2] - sf.p0[2];
      double z = dx * sf.ax[0] + dy * sf.ax[1] + dz * sf.ax[2];
      double rx = dx - z * sf.ax[0], ry = dy - z * sf.ax[1], rz = dz - z * sf.ax[2];
      double r = std::sqrt(rx * rx + ry * ry + rz * rz);
      double dr = r - sf.r;
      double dz_out = (z < 0.0) ? (-z) : ((z > sf.len) ? (z - sf.len) : 0.0);
      double d2;
      if (sf.has_caps && dr <= 0.0 && dz_out == 0.0) {
        double dm = std::min(-dr, std::min(z, sf.len - z));
        d2 = dm * dm;
      } else {
        double dr_eff = sf.has_caps ? std::max(0.0, dr) : dr;
        d2 = dr_eff * dr_eff + dz_out * dz_out;
      }
      if (d2 < best_d2) best_d2 = d2;
    } else if (sf.kind == AnalyticKind::DISK) {
      double dx = pt[0] - sf.p0[0], dy = pt[1] - sf.p0[1], dz = pt[2] - sf.p0[2];
      double z = dx * sf.ax[0] + dy * sf.ax[1] + dz * sf.ax[2];
      double rx = dx - z * sf.ax[0], ry = dy - z * sf.ax[1], rz = dz - z * sf.ax[2];
      double r = std::sqrt(rx * rx + ry * ry + rz * rz);
      double dr = (r < sf.r_in) ? (sf.r_in - r) : ((r > sf.r) ? (r - sf.r) : 0.0);
      double d2 = dr * dr + z * z;
      if (d2 < best_d2) best_d2 = d2;
    } else if (sf.kind == AnalyticKind::REVOLUTION_Z) {
      // Exact distance in 2D (R, Z) meridional plane!
      for (const auto& fs : sf.segs) {
        double ab_r = fs.r1 - fs.r0, ab_z = fs.z1 - fs.z0;
        double ap_r = pr_xy - fs.r0, ap_z = pt[2] - fs.z0;
        double ab2 = ab_r * ab_r + ab_z * ab_z;
        double t = (ab2 > 1e-30) ? std::clamp((ap_r * ab_r + ap_z * ab_z) / ab2, 0.0, 1.0) : 0.0;
        double dr = ap_r - t * ab_r, dz = ap_z - t * ab_z;
        double d2 = dr * dr + dz * dz;
        if (d2 < best_d2) best_d2 = d2;
      }
    }
  }
  return best_d2;
}

bool AnalyticScene::get_normal(
    int32_t surf_idx, const double xyz[3], double normal_out[3], int32_t /*last_tri_id*/) const {
  if (!is_distilled(surf_idx)) return false;
  const auto& sf = surfs_[surf_idx];
  if (sf.kind == AnalyticKind::SPHERE) {
    double dx = xyz[0] - sf.cx, dy = xyz[1] - sf.cy, dz = xyz[2] - sf.cz;
    double l = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (l > 1e-18) {
      double inv = sf.sign_fwd / l;
      normal_out[0] = dx * inv; normal_out[1] = dy * inv; normal_out[2] = dz * inv;
      return true;
    }
  } else if (sf.kind == AnalyticKind::GCYL) {
    double dx = xyz[0] - sf.p0[0], dy = xyz[1] - sf.p0[1], dz = xyz[2] - sf.p0[2];
    double z = dx * sf.ax[0] + dy * sf.ax[1] + dz * sf.ax[2];
    double rx = dx - z * sf.ax[0], ry = dy - z * sf.ax[1], rz = dz - z * sf.ax[2];
    double r = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (sf.has_caps) {
      double dz_lo = std::abs(z);
      double dz_hi = std::abs(z - sf.len);
      double dr = std::abs(r - sf.r);
      if (dz_lo < dr && dz_lo <= dz_hi) {
        normal_out[0] = -sf.sign_fwd * sf.ax[0];
        normal_out[1] = -sf.sign_fwd * sf.ax[1];
        normal_out[2] = -sf.sign_fwd * sf.ax[2];
        return true;
      }
      if (dz_hi < dr && dz_hi < dz_lo) {
        normal_out[0] = sf.sign_fwd * sf.ax[0];
        normal_out[1] = sf.sign_fwd * sf.ax[1];
        normal_out[2] = sf.sign_fwd * sf.ax[2];
        return true;
      }
    }
    if (r > 1e-18) {
      double inv = sf.sign_fwd / r;
      normal_out[0] = rx * inv; normal_out[1] = ry * inv; normal_out[2] = rz * inv;
      return true;
    }
  } else if (sf.kind == AnalyticKind::DISK) {
    normal_out[0] = sf.sign_fwd * sf.ax[0];
    normal_out[1] = sf.sign_fwd * sf.ax[1];
    normal_out[2] = sf.sign_fwd * sf.ax[2];
    return true;
  } else if (sf.kind == AnalyticKind::REVOLUTION_Z) {
    double pr = std::sqrt(xyz[0] * xyz[0] + xyz[1] * xyz[1]);
    double best_d2 = INF_D;
    int best_k = -1;
    for (size_t k = 0; k < sf.segs.size(); ++k) {
      const auto& fs = sf.segs[k];
      double ab_r = fs.r1 - fs.r0, ab_z = fs.z1 - fs.z0;
      double ap_r = pr - fs.r0, ap_z = xyz[2] - fs.z0;
      double ab2 = ab_r * ab_r + ab_z * ab_z;
      double t = (ab2 > 1e-30) ? std::clamp((ap_r * ab_r + ap_z * ab_z) / ab2, 0.0, 1.0) : 0.0;
      double dr = ap_r - t * ab_r, dz = ap_z - t * ab_z;
      double d2 = dr * dr + dz * dz;
      if (d2 < best_d2) { best_d2 = d2; best_k = static_cast<int>(k); }
    }
    if (best_k >= 0) {
      const auto& fs = sf.segs[best_k];
      double inv_r = (pr > 1e-18) ? (1.0 / pr) : 0.0;
      normal_out[0] = fs.nr * xyz[0] * inv_r;
      normal_out[1] = fs.nr * xyz[1] * inv_r;
      normal_out[2] = fs.nz;
      return true;
    }
  }
  return false;
}

double AnalyticScene::analytic_area(int32_t surf_idx) const {
  if (!is_distilled(surf_idx)) return -1.0;
  return surfs_[surf_idx].area;
}

double AnalyticScene::analytic_signed_volume(int32_t surf_idx) const {
  if (!is_distilled(surf_idx)) return 0.0;
  return surfs_[surf_idx].signed_vol;
}

size_t AnalyticScene::memory_bytes() const {
  return sph_nodes_.size() * sizeof(ASDBVH8Node) + sph_packs_.size() * sizeof(SpherePack8) +
         cyl_nodes_.size() * sizeof(ASDBVH8Node) + cyl_packs_.size() * sizeof(CylPack8) +
         fr_nodes_.size() * sizeof(ASDBVH8Node) + fr_packs_.size() * sizeof(FrustumPack8) +
         disk_nodes_.size() * sizeof(ASDBVH8Node) + disk_packs_.size() * sizeof(DiskPack8) +
         g_sph_nodes_.size() * sizeof(ASDBVH8Node) + g_sph_packs_.size() * sizeof(SpherePack8) +
         g_cyl_nodes_.size() * sizeof(ASDBVH8Node) + g_cyl_packs_.size() * sizeof(CylPack8) +
         g_fr_nodes_.size() * sizeof(ASDBVH8Node) + g_fr_packs_.size() * sizeof(FrustumPack8) +
         g_disk_nodes_.size() * sizeof(ASDBVH8Node) + g_disk_packs_.size() * sizeof(DiskPack8);
}

} // namespace aethermc
