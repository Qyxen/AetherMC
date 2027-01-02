// Standalone zero-dependency C++ unit test for AetherMC core engine
#include "aethermc/aethermc.hpp"
#include "aethermc/aethermc_c.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#define CORE_CHECK(cond, msg)                                                   \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::cerr << "FAIL (" << __LINE__ << "): " << (msg) << "\n";              \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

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

  // .amc roundtrip + corruption/overflow validation + C ABI validation
  const std::string amc_path = "/tmp/test_core_valid.amc";
  CORE_CHECK(aethermc::save_amc(amc_path, mesh), "save_amc failed");
  aethermc::MeshInput loaded;
  CORE_CHECK(aethermc::load_amc(amc_path, loaded, 1.0), "load_amc failed");
  CORE_CHECK(loaded.volumes.size() == 3 && loaded.surfaces.size() == 2, ".amc roundtrip count mismatch");

  // Inflated n_verts in small .amc must be rejected cleanly before allocation
  {
    std::string bad_hdr = "/tmp/test_core_bad_hdr.amc";
    std::ofstream out(bad_hdr, std::ios::binary);
    out.write("AETHERMC", 8);
    uint32_t hdr[5] = {1u, 100000000u, 12u, 2u, 1u};
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.close();
    aethermc::MeshInput bad_in;
    CORE_CHECK(!aethermc::load_amc(bad_hdr, bad_in, 1.0), "Inflated .amc header should fail");
    std::remove(bad_hdr.c_str());
  }

  // Negative counts and out-of-range indices on C ABI must fail safely
  {
    AetherMCEngine* ceng = aethermc_create(nullptr);
    CORE_CHECK(ceng != nullptr, "aethermc_create failed");
    CORE_CHECK(aethermc_build(ceng, -5, mesh.vertices.data(), 12, mesh.triangles.data(),
                              mesh.tri_surf_idx.data(), 3, nullptr, nullptr, nullptr,
                              2, nullptr, nullptr, nullptr, nullptr) == 0,
               "Negative n_verts must fail safely");
    int32_t fwd[2] = {0, 1}, bwd[2] = {1, 2};
    CORE_CHECK(aethermc_build(ceng, 16, mesh.vertices.data(), -1, mesh.triangles.data(),
                              mesh.tri_surf_idx.data(), 3, nullptr, nullptr, nullptr,
                              2, nullptr, fwd, bwd, nullptr) == 0,
               "Negative n_tris must fail safely");
    CORE_CHECK(aethermc_load_file(ceng, amc_path.c_str(), 1.0) == 1, "C API load_file failed");
    CORE_CHECK(aethermc_volume_global_id(ceng, -1) == -1, "Negative vol_idx must return -1");
    CORE_CHECK(aethermc_volume_global_id(ceng, 999) == -1, "Out-of-range vol_idx must return -1");
    CORE_CHECK(std::strcmp(aethermc_volume_material(ceng, 999), "") == 0, "Out-of-range material must return empty");
    CORE_CHECK(aethermc_surface_global_id(ceng, -1) == -1, "Negative surf_idx must return -1");
    CORE_CHECK(aethermc_measure_volume(ceng, 999) == 0.0, "Out-of-range measure_volume must return 0");
    CORE_CHECK(aethermc_measure_area(ceng, 999) == 0.0, "Out-of-range measure_area must return 0");
    aethermc_destroy(ceng);
  }
  std::remove(amc_path.c_str());

  // Zero-triangle pure analytic .amc v2 + aethermc_build_analytic test
  {
    aethermc::MeshInput am;
    am.volumes = {
        {1, "fuel", false, false},
        {2, "water", false, false},
        {3, "void", true, false},
    };
    am.surfaces = {
        {1, 0, 1, aethermc::BoundaryCondition::TRANSMISSION},
        {2, 1, 2, aethermc::BoundaryCondition::VACUUM},
    };
    aethermc::AnalyticPatchMeta sp0{};
    sp0.surf_idx = 0; sp0.kind = aethermc::AnalyticKind::SPHERE; sp0.sign_fwd = 1.0; sp0.r = 3.0;
    aethermc::AnalyticPatchMeta sp1{};
    sp1.surf_idx = 1; sp1.kind = aethermc::AnalyticKind::SPHERE; sp1.sign_fwd = 1.0; sp1.r = 5.0;
    am.analytic_patches = {sp0, sp1};

    const std::string v2_path = "/tmp/test_core_v2.amc";
    CORE_CHECK(aethermc::save_amc(v2_path, am), "save_amc v2 zero-tri failed");
    aethermc::MeshInput am_in;
    CORE_CHECK(aethermc::load_amc(v2_path, am_in, 2.0), "load_amc v2 failed");
    CORE_CHECK(am_in.analytic_patches.size() == 2, "load_amc v2 patch count mismatch");
    CORE_CHECK(std::abs(am_in.analytic_patches[0].r - 6.0) < 1e-12, "load_amc v2 radius scaling mismatch");

    aethermc::Engine aeng;
    CORE_CHECK(aeng.build(am), "Engine::build zero-tri analytic failed");
    CORE_CHECK(aeng.is_watertight(), "Pure analytic CSG engine must be watertight");
    CORE_CHECK(std::abs(aeng.measure_volume(0) - (4.0 / 3.0) * M_PI * 27.0) < 1e-9, "Analytic sphere volume mismatch");
    double p0[3] = {0.0, 0.0, 0.0}, p1[3] = {4.0, 0.0, 0.0}, d[3] = {1.0, 0.0, 0.0};
    CORE_CHECK(aeng.find_volume(p0) == 0 && aeng.find_volume(p1) == 1, "Analytic find_volume mismatch");
    auto h = aeng.ray_fire(0, p0, d);
    CORE_CHECK(h.surf_idx == 0 && h.next_vol_idx == 1 && std::abs(h.dist - 3.0) < 1e-12, "Analytic ray_fire mismatch");

    AetherMCEngine* ce2 = aethermc_create(nullptr);
    int32_t fwd[2] = {0, 1}, bwd[2] = {1, 2};
    uint8_t bcs[2] = {0, 1};
    int8_t ic[3] = {0, 0, 1};
    AetherMCAnalyticPatch cp[2]{};
    cp[0].surf_idx = 0; cp[0].kind = 1; cp[0].sign_fwd = 1.0; cp[0].r = 3.0;
    cp[1].surf_idx = 1; cp[1].kind = 1; cp[1].sign_fwd = 1.0; cp[1].r = 5.0;
    CORE_CHECK(aethermc_build_analytic(ce2, 0, nullptr, 0, nullptr, nullptr,
                                       3, nullptr, ic, nullptr,
                                       2, nullptr, fwd, bwd, bcs, 2, cp) == 1,
               "aethermc_build_analytic failed");
    aethermc_destroy(ce2);
    std::remove(v2_path.c_str());
  }

  std::cout << "test_core PASSED (zero MOAB/DAGMC dependencies, 10000/10000 batch rays valid)\n";
  return 0;
}
