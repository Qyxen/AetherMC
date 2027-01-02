#include "aethermc/tetmesh.hpp"
#include "aethermc/tetmesh_c.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef AETHERMC_HAS_HDF5
#include <hdf5.h>
#endif

namespace {

#define CHECK(cond, msg)                                                      \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n";        \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

// Subdivide a regular (nx x ny x nz) box [lo, hi] into 6 conforming tets per voxel
// (Kuhn triangulation — all faces strictly conforming across voxel boundaries).
// Optionally skip voxels inside a central cavity to test non-convex re-entry!
void make_grid_tetmesh(
    const double lo[3], const double hi[3],
    int nx, int ny, int nz,
    std::vector<double>& verts,
    std::vector<int32_t>& tets,
    bool hollow_cavity = false) {
  verts.clear();
  tets.clear();
  auto vid = [&](int ix, int iy, int iz) -> int32_t {
    return (ix * (ny + 1) + iy) * (nz + 1) + iz;
  };
  verts.resize(static_cast<size_t>((nx + 1) * (ny + 1) * (nz + 1)) * 3);
  for (int ix = 0; ix <= nx; ++ix) {
    double x = lo[0] + (hi[0] - lo[0]) * (static_cast<double>(ix) / nx);
    for (int iy = 0; iy <= ny; ++iy) {
      double y = lo[1] + (hi[1] - lo[1]) * (static_cast<double>(iy) / ny);
      for (int iz = 0; iz <= nz; ++iz) {
        double z = lo[2] + (hi[2] - lo[2]) * (static_cast<double>(iz) / nz);
        int32_t id = vid(ix, iy, iz);
        verts[3 * id + 0] = x;
        verts[3 * id + 1] = y;
        verts[3 * id + 2] = z;
      }
    }
  }

  // 6 Kuhn tetrahedra sharing the main diagonal (000 -> 111) of each voxel
  for (int ix = 0; ix < nx; ++ix) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int iz = 0; iz < nz; ++iz) {
        if (hollow_cavity &&
            ix >= nx / 3 && ix < 2 * nx / 3 &&
            iy >= ny / 3 && iy < 2 * ny / 3 &&
            iz >= nz / 3 && iz < 2 * nz / 3) {
          continue;
        }
        int32_t v000 = vid(ix, iy, iz);
        int32_t v100 = vid(ix + 1, iy, iz);
        int32_t v010 = vid(ix, iy + 1, iz);
        int32_t v110 = vid(ix + 1, iy + 1, iz);
        int32_t v001 = vid(ix, iy, iz + 1);
        int32_t v101 = vid(ix + 1, iy, iz + 1);
        int32_t v011 = vid(ix, iy + 1, iz + 1);
        int32_t v111 = vid(ix + 1, iy + 1, iz + 1);

        const int32_t cube_tets[6][4] = {
            {v000, v100, v110, v111},
            {v000, v110, v010, v111},
            {v000, v010, v011, v111},
            {v000, v011, v001, v111},
            {v000, v001, v101, v111},
            {v000, v101, v100, v111},
        };
        for (int t = 0; t < 6; ++t) {
          for (int k = 0; k < 4; ++k) tets.push_back(cube_tets[t][k]);
        }
      }
    }
  }
}

// Exact analytical segment length inside axis-aligned box [lo, hi]
double box_chord_length(
    const double r0[3], const double r1[3],
    const double lo[3], const double hi[3]) {
  double d[3] = {r1[0] - r0[0], r1[1] - r0[1], r1[2] - r0[2]};
  double L = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  if (L <= 0.0) return 0.0;
  double tmin = 0.0, tmax = 1.0;
  for (int a = 0; a < 3; ++a) {
    if (std::abs(d[a]) < 1e-30) {
      if (r0[a] < lo[a] || r0[a] > hi[a]) return 0.0;
    } else {
      double t0 = (lo[a] - r0[a]) / d[a];
      double t1 = (hi[a] - r0[a]) / d[a];
      if (t0 > t1) std::swap(t0, t1);
      if (t0 > tmin) tmin = t0;
      if (t1 < tmax) tmax = t1;
      if (tmin >= tmax) return 0.0;
    }
  }
  return (tmax - tmin) * L;
}

void test_solid_box_exact_conservation() {
  std::cout << "[TEST] Solid 10x10x10x6 (6,000 tets) exact volume, point location & track-length conservation...\n";
  const double lo[3] = {-10.0, -10.0, -10.0};
  const double hi[3] = {10.0, 10.0, 10.0};
  std::vector<double> verts;
  std::vector<int32_t> tets;
  make_grid_tetmesh(lo, hi, 10, 10, 10, verts, tets, false);

  aethermc::TetMesh mesh;
  CHECK(mesh.build(static_cast<int32_t>(verts.size() / 3), verts.data(),
                   static_cast<int32_t>(tets.size() / 4), tets.data()),
        "TetMesh::build failed");

  const auto& st = mesh.stats();
  CHECK(st.num_tets == 6000, "Expected 6000 tets");
  CHECK(st.num_boundary_faces == 6 * 10 * 10 * 2, "Expected 1200 exterior boundary triangles");
  CHECK(std::abs(st.total_volume - 8000.0) < 1e-9, "Total box volume mismatch");

  // Random interior & exterior point location
  std::mt19937_64 rng(42);
  std::uniform_real_distribution<double> u_in(-9.999, 9.999);
  std::uniform_real_distribution<double> u_wide(-18.0, 18.0);

  for (int i = 0; i < 2000; ++i) {
    double p[3] = {u_in(rng), u_in(rng), u_in(rng)};
    int32_t tid = mesh.find_element(p);
    CHECK(tid >= 0 && tid < 6000, "Interior point not found");
  }
  double out_pt[3] = {15.0, 0.0, 0.0};
  CHECK(mesh.find_element(out_pt) == -1, "Exterior point must return -1");

  // Exact track-length conservation on 10,000 random rays (both interior and exterior endpoints)
  std::vector<int32_t> out_tets;
  std::vector<double> out_lens;
  double max_err = 0.0;
  int64_t total_crossings = 0;

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < 10000; ++i) {
    double r0[3] = {u_wide(rng), u_wide(rng), u_wide(rng)};
    double r1[3] = {u_wide(rng), u_wide(rng), u_wide(rng)};
    mesh.track_segments(r0, r1, out_tets, out_lens);
    double sum_l = 0.0;
    for (size_t k = 0; k < out_tets.size(); ++k) {
      CHECK(out_tets[k] >= 0 && out_tets[k] < 6000, "Invalid tet index");
      CHECK(out_lens[k] > 0.0, "Non-positive segment length");
      sum_l += out_lens[k];
    }
    total_crossings += static_cast<int64_t>(out_tets.size());
    double exact_l = box_chord_length(r0, r1, lo, hi);
    double err = std::abs(sum_l - exact_l);
    if (err > max_err) max_err = err;
    CHECK(err < 1e-8, "Track length conservation failed (err=" + std::to_string(err) + ")");
  }
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  double ns_per_cross = (ms * 1e6) / std::max<int64_t>(1, total_crossings);
  std::cout << "  [OK] 10,000 random rays, " << total_crossings << " tet crossings, max_err="
            << max_err << " cm, " << ns_per_cross << " ns/crossing\n";

  // Also test axis-aligned rays lying directly along shared voxel/tet edges & faces!
  const double edge_rays[][6] = {
      {-15.0, 0.0, 0.0, 15.0, 0.0, 0.0},
      {0.0, -15.0, 0.0, 0.0, 15.0, 0.0},
      {-15.0, -15.0, -15.0, 15.0, 15.0, 15.0},
      {-10.0, 2.0, 4.0, 10.0, 2.0, 4.0},
  };
  for (const auto& er : edge_rays) {
    double r0[3] = {er[0], er[1], er[2]};
    double r1[3] = {er[3], er[4], er[5]};
    mesh.track_segments(r0, r1, out_tets, out_lens);
    double sum_l = 0.0;
    for (double l : out_lens) sum_l += l;
    double exact_l = box_chord_length(r0, r1, lo, hi);
    CHECK(std::abs(sum_l - exact_l) < 1e-6, "Edge-aligned ray conservation failed");
  }
  std::cout << "  [OK] Shared-edge & shared-vertex grazing rays conserved\n";
}

void test_nonconvex_hollow_cavity() {
  std::cout << "[TEST] Non-convex hollow box (central cavity re-entry)...\n";
  // 9x9x9 grid over [-9, 9]^3 with central 3x3x3 cavity [-3, 3]^3 removed
  const double lo[3] = {-9.0, -9.0, -9.0};
  const double hi[3] = {9.0, 9.0, 9.0};
  const double cav_lo[3] = {-3.0, -3.0, -3.0};
  const double cav_hi[3] = {3.0, 3.0, 3.0};

  std::vector<double> verts;
  std::vector<int32_t> tets;
  make_grid_tetmesh(lo, hi, 9, 9, 9, verts, tets, true);

  aethermc::TetMesh mesh;
  CHECK(mesh.build(static_cast<int32_t>(verts.size() / 3), verts.data(),
                   static_cast<int32_t>(tets.size() / 4), tets.data()),
        "Hollow TetMesh::build failed");

  double expected_vol = (18.0 * 18.0 * 18.0) - (6.0 * 6.0 * 6.0);
  CHECK(std::abs(mesh.stats().total_volume - expected_vol) < 1e-8, "Hollow box volume mismatch");

  // Center of cavity must be outside mesh
  double center[3] = {0.0, 0.0, 0.0};
  CHECK(mesh.find_element(center) == -1, "Point in cavity must return -1");

  // 5,000 random rays traversing outer shell -> cavity -> outer shell
  std::mt19937_64 rng(1234);
  std::uniform_real_distribution<double> u_wide(-15.0, 15.0);
  std::vector<int32_t> out_tets;
  std::vector<double> out_lens;
  double max_err = 0.0;
  int reentered_count = 0;

  for (int i = 0; i < 5000; ++i) {
    double r0[3] = {u_wide(rng), u_wide(rng), u_wide(rng)};
    double r1[3] = {u_wide(rng), u_wide(rng), u_wide(rng)};
    mesh.track_segments(r0, r1, out_tets, out_lens);
    double sum_l = 0.0;
    for (double l : out_lens) sum_l += l;
    double exact_outer = box_chord_length(r0, r1, lo, hi);
    double exact_cav = box_chord_length(r0, r1, cav_lo, cav_hi);
    double exact_l = exact_outer - exact_cav;
    if (exact_cav > 0.1) ++reentered_count;
    double err = std::abs(sum_l - exact_l);
    if (err > max_err) max_err = err;
    CHECK(err < 1e-7, "Hollow cavity track length mismatch (err=" + std::to_string(err) + ")");
  }
  CHECK(reentered_count > 500, "Expected many rays traversing the cavity");
  std::cout << "  [OK] 5,000 rays (" << reentered_count << " cavity re-entries), max_err=" << max_err << " cm\n";
}

void test_io_and_c_api() {
  std::cout << "[TEST] .amsh, .vtk (with cell data), C ABI, and .h5m roundtrips...\n";
  const double lo[3] = {0.0, 0.0, 0.0};
  const double hi[3] = {4.0, 4.0, 4.0};
  std::vector<double> verts;
  std::vector<int32_t> tets;
  make_grid_tetmesh(lo, hi, 4, 4, 4, verts, tets, false);

  aethermc::TetMesh mesh;
  CHECK(mesh.build(static_cast<int32_t>(verts.size() / 3), verts.data(),
                   static_cast<int32_t>(tets.size() / 4), tets.data()),
        "Build failed");

  // .amsh roundtrip
  std::string amsh_path = "/tmp/test_aethermc_mesh.amsh";
  CHECK(mesh.save_amsh(amsh_path), "save_amsh failed");
  aethermc::TetMesh mesh_amsh;
  CHECK(mesh_amsh.load_file(amsh_path, 2.0), "load_file(.amsh) failed");
  CHECK(mesh_amsh.num_tets() == mesh.num_tets(), ".amsh tet count mismatch");
  CHECK(std::abs(mesh_amsh.stats().total_volume - mesh.stats().total_volume * 8.0) < 1e-9,
        "length_multiplier=2.0 should scale volume by 8x");

  // .vtk write with scalar cell data & reload
  std::string vtk_path = "/tmp/test_aethermc_mesh.vtk";
  std::vector<double> flux(mesh.num_tets(), 1.2345);
  CHECK(mesh.write_vtk(vtk_path, {{"flux", flux}}), "write_vtk failed");
  aethermc::TetMesh mesh_vtk;
  CHECK(mesh_vtk.load_file(vtk_path), "load_file(.vtk) failed");
  CHECK(mesh_vtk.num_tets() == mesh.num_tets(), ".vtk tet count mismatch");
  CHECK(std::abs(mesh_vtk.stats().total_volume - 64.0) < 1e-9, ".vtk volume mismatch");

  // C ABI smoke test
  AetherMCTetMesh* cm = aethermc_tetmesh_create();
  CHECK(aethermc_tetmesh_load_file(cm, amsh_path.c_str(), 1.0) == 1, "C API load_file failed");
  CHECK(aethermc_tetmesh_num_tets(cm) == 384, "C API num_tets mismatch");
  double r0[3] = {-1.0, 1.5, 2.5}, r1[3] = {5.0, 1.5, 2.5};
  int32_t tids[128];
  double lens[128];
  int32_t n = aethermc_tetmesh_track_segments(cm, r0, r1, tids, lens, 128);
  CHECK(n > 0 && n <= 128, "C API track_segments failed");
  double s = 0.0;
  for (int32_t i = 0; i < n; ++i) s += lens[i];
  CHECK(std::abs(s - 4.0) < 1e-9, "C API chord length mismatch");
  aethermc_tetmesh_destroy(cm);

#ifdef AETHERMC_HAS_HDF5
  // Write a genuine MOAB-schema .h5m Tet4 file via pure HDF5 and load via TetMesh::load_file
  std::string h5m_path = "/tmp/test_aethermc_mesh.h5m";
  {
    hid_t f = H5Fcreate(h5m_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    CHECK(f >= 0, "H5Fcreate failed");
    hid_t g_tstt = H5Gcreate2(f, "/tstt", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t g_nodes = H5Gcreate2(f, "/tstt/nodes", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t g_elems = H5Gcreate2(f, "/tstt/elements", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t g_tet4 = H5Gcreate2(f, "/tstt/elements/Tet4", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t cdims[2] = {verts.size() / 3, 3};
    hid_t sc = H5Screate_simple(2, cdims, nullptr);
    hid_t dc = H5Dcreate2(g_nodes, "coordinates", H5T_NATIVE_DOUBLE, sc, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dc, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, verts.data());
    uint64_t start_id = 100;
    hid_t sa = H5Screate(H5S_SCALAR);
    hid_t attr = H5Acreate2(dc, "start_id", H5T_NATIVE_UINT64, sa, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attr, H5T_NATIVE_UINT64, &start_id);
    H5Aclose(attr); H5Sclose(sa); H5Dclose(dc); H5Sclose(sc);

    std::vector<uint64_t> conn64(tets.size());
    for (size_t i = 0; i < tets.size(); ++i) conn64[i] = static_cast<uint64_t>(tets[i]) + start_id;
    hsize_t tdims[2] = {tets.size() / 4, 4};
    hid_t st = H5Screate_simple(2, tdims, nullptr);
    hid_t dt = H5Dcreate2(g_tet4, "connectivity", H5T_NATIVE_UINT64, st, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(dt, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, conn64.data());
    H5Dclose(dt); H5Sclose(st);

    H5Gclose(g_tet4); H5Gclose(g_elems); H5Gclose(g_nodes); H5Gclose(g_tstt); H5Fclose(f);
  }
  aethermc::TetMesh mesh_h5m;
  CHECK(mesh_h5m.load_file(h5m_path), "load_file(.h5m) failed");
  CHECK(mesh_h5m.num_tets() == mesh.num_tets(), ".h5m tet count mismatch");
  CHECK(std::abs(mesh_h5m.stats().total_volume - 64.0) < 1e-9, ".h5m volume mismatch");
  std::remove(h5m_path.c_str());
  std::cout << "  [OK] Pure-HDF5 .h5m Tet4 load verified (with start_id=100)\n";
#endif

  std::remove(amsh_path.c_str());
  std::remove(vtk_path.c_str());

  // Negative/malformed input and corrupt .amsh file validation
  {
    std::vector<int32_t> bad_tets = {0, 1, 2, 99999}; // out-of-range vertex index
    aethermc::TetMesh m_bad;
    CHECK(!m_bad.build(static_cast<int32_t>(verts.size() / 3), verts.data(), 1, bad_tets.data()),
          "Out-of-range tet vertex index must fail");

    AetherMCTetMesh* bm = aethermc_tetmesh_create();
    CHECK(aethermc_tetmesh_build(bm, -4, verts.data(), 1, tets.data(), 1.0) == 0,
          "Negative n_verts must fail");
    CHECK(aethermc_tetmesh_volume(bm, -1) == 0.0, "Negative tet_idx must return 0.0");
    CHECK(aethermc_tetmesh_volume(bm, 99999) == 0.0, "OOB tet_idx must return 0.0");
    aethermc_tetmesh_destroy(bm);

    std::string bad_amsh = "/tmp/test_aethermc_bad.amsh";
    std::ofstream out(bad_amsh, std::ios::binary);
    out.write("AETHMSH1", 8);
    uint32_t hdr[2] = {50000000u, 100u}; // huge count in tiny 16-byte file
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.close();
    aethermc::TetMesh m_corrupt;
    CHECK(!m_corrupt.load_file(bad_amsh), "Inflated/truncated .amsh must fail cleanly");
    std::remove(bad_amsh.c_str());
  }

  std::cout << "  [OK] .amsh, .vtk, and C ABI roundtrips verified\n";
}

} // namespace

int main() {
  test_solid_box_exact_conservation();
  test_nonconvex_hollow_cavity();
  test_io_and_c_api();
  std::cout << "\nALL AETHERMC TETMESH TESTS PASSED!\n";
  return 0;
}
