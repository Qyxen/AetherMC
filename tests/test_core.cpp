// Standalone zero-dependency C++ unit test for AetherMC core engine
#include "aethermc/aethermc.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

static aethermc::MeshInput make_nested_box_mesh() {
  // Inner cube [-1, 1]^3 (vol 0, "fuel") inside outer cube [-5, 5]^3 (vol 1, "moderator")
  // + implicit complement (vol 2, "void")
  aethermc::MeshInput m;
  m.volumes = {
      {1, "fuel", false, false},
      {2, "moderator", false, false},
      {3, "void", true, false},
  };
  m.surfaces = {
      {1, 0, 1, aethermc::BoundaryCondition::TRANSMISSION},
      {2, 1, 2, aethermc::BoundaryCondition::VACUUM},
  };

  auto add_box = [&](double a, int32_t surf_idx) {
    int32_t base = static_cast<int32_t>(m.vertices.size() / 3);
    double c[8][3] = {
        {-a, -a, -a}, {a, -a, -a}, {a, a, -a}, {-a, a, -a},
        {-a, -a, a},  {a, -a, a},  {a, a, a},  {-a, a, a}};
    for (int i = 0; i < 8; ++i) {
      m.vertices.push_back(c[i][0]);
      m.vertices.push_back(c[i][1]);
      m.vertices.push_back(c[i][2]);
    }
    int t[12][3] = {
        {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7},
        {0, 1, 5}, {0, 5, 4}, {2, 3, 7}, {2, 7, 6},
        {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5}};
    for (int i = 0; i < 12; ++i) {
      m.triangles.push_back(base + t[i][0]);
      m.triangles.push_back(base + t[i][1]);
      m.triangles.push_back(base + t[i][2]);
      m.tri_surf_idx.push_back(surf_idx);
    }
  };
  add_box(1.0, 0);
  add_box(5.0, 1);
  return m;
}

int main() {
  auto mesh = make_nested_box_mesh();
  aethermc::Engine eng;
  bool ok = eng.build(mesh);
  assert(ok);
  assert(eng.num_volumes() == 3);
  assert(eng.num_surfaces() == 2);
  assert(eng.stats().num_convex_volumes == 1); // inner box detected as convex!

  // Volume & area checks
  double v0 = eng.measure_volume(0);
  double v1 = eng.measure_volume(1);
  double a0 = eng.measure_area(0);
  double a1 = eng.measure_area(1);
  assert(std::abs(v0 - 8.0) < 1e-12);
  assert(std::abs(v1 - (1000.0 - 8.0)) < 1e-10);
  assert(std::abs(a0 - 24.0) < 1e-12);
  assert(std::abs(a1 - 600.0) < 1e-10);

  // find_volume checks
  double p_in[3] = {0.1, -0.2, 0.3};
  double p_mid[3] = {3.0, 0.0, 0.0};
  double p_out[3] = {10.0, 0.0, 0.0};
  assert(eng.find_volume(p_in) == 0);
  assert(eng.find_volume(p_mid) == 1);
  assert(eng.find_volume(p_out) == 2);

  // Ray fire + convex + CSDF short-circuit check
  double org[3] = {0.0, 0.0, 0.0};
  double dir[3] = {1.0, 0.0, 0.0};
  auto h1 = eng.ray_fire(0, org, dir);
  assert(h1.surf_idx == 0 && h1.next_vol_idx == 1 && std::abs(h1.dist - 1.0) < 1e-12);

  // Short-circuit inside safe sphere (radius 1.0 around origin, max_dist = 0.5)
  auto h_sc = eng.ray_fire(0, org, dir, 0.5);
  assert(h_sc.short_circuited && h_sc.surf_idx == -1);

  // Batch ray-fire test across 10,000 random rays in vol 0 and vol 1
  const int N = 10000;
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::vector<int32_t> vols(N);
  std::vector<double> orgs(3 * N), dirs(3 * N), dists(N);
  std::vector<int32_t> surfs(N), nexts(N);
  for (int i = 0; i < N; ++i) {
    double x = -4.9 + 9.8 * u01(rng);
    double y = -4.9 + 9.8 * u01(rng);
    double z = -4.9 + 9.8 * u01(rng);
    orgs[3*i] = x; orgs[3*i+1] = y; orgs[3*i+2] = z;
    double mu = 2.0 * u01(rng) - 1.0;
    double phi = 2.0 * M_PI * u01(rng);
    double s = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    dirs[3*i] = s * std::cos(phi); dirs[3*i+1] = s * std::sin(phi); dirs[3*i+2] = mu;
    vols[i] = eng.find_volume(&orgs[3*i], &dirs[3*i]);
  }
  eng.ray_fire_batch(N, vols.data(), orgs.data(), dirs.data(), nullptr, dists.data(), surfs.data(), nexts.data());
  for (int i = 0; i < N; ++i) {
    assert(surfs[i] >= 0 && std::isfinite(dists[i]) && dists[i] >= 0.0);
  }

  std::cout << "test_core PASSED (zero MOAB/DAGMC dependencies, 10000/10000 batch rays valid)\n";
  return 0;
}
