// Standalone zero-MOAB C++ raw CAD ray-tracing benchmark (Section 1 of docs/benchmarks.md).
//
// Measures 1-thread and 16-thread finite-MFP & unbounded (INF) ray-fire throughput,
// build time, memory footprint, and zero-miss watertightness across AetherMC's
// reproducible .h5m reactor models in both:
//   - Strict Faceted Mode (`enable_analytic_surfaces = false`, QuadPack8 + NC-BVH8)
//   - Full Mode (`enable_analytic_surfaces = true`, Aether-ASD + QuadPack8 + NC-BVH8)
//
// Build & Run (after building libaethermc in build/aethermc/):
//   g++ -O3 -std=c++17 -march=native -fopenmp -Iinclude \
//     benchmarks/run_raw_raytracing.cpp \
//     -Lbuild/aethermc -laethermc -Wl,-rpath,$PWD/build/aethermc \
//     -o build/run_raw_raytracing
//   ./build/run_raw_raytracing bench_models/pwr_assembly.h5m 1.5
//   ./build/run_raw_raytracing bench_models/tokamak_blanket.h5m 12.0
//   ./build/run_raw_raytracing bench_models/pebble_bed.h5m 8.0

#include "aethermc/aethermc.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

static void run_mode(const std::string& path, double mfp, bool enable_asd, int n_rays, int max_threads) {
  aethermc::Config cfg;
  cfg.enable_analytic_surfaces = enable_asd;
  aethermc::Engine eng(cfg);
  if (!eng.load_and_build(path)) {
    std::cerr << "ERROR: Failed to load " << path << "\n";
    std::exit(1);
  }

  double gmin[3] = {1e30, 1e30, 1e30};
  double gmax[3] = {-1e30, -1e30, -1e30};
  for (int v = 0; v < eng.num_volumes(); ++v) {
    const auto& vd = eng.volume(v);
    if (vd.is_implicit_complement || vd.is_graveyard || (vd.num_tris == 0 && !vd.has_analytic)) {
      continue;
    }
    for (int a = 0; a < 3; ++a) {
      gmin[a] = std::min(gmin[a], vd.bbox_min[a]);
      gmax[a] = std::max(gmax[a], vd.bbox_max[a]);
    }
  }

  std::mt19937_64 rng(777);
  std::uniform_real_distribution<double> ux(gmin[0], gmax[0]);
  std::uniform_real_distribution<double> uy(gmin[1], gmax[1]);
  std::uniform_real_distribution<double> uz(gmin[2], gmax[2]);
  std::uniform_real_distribution<double> umu(-1.0, 1.0);
  std::uniform_real_distribution<double> uphi(0.0, 6.283185307179586);
  std::exponential_distribution<double> expd(1.0 / mfp);

  std::vector<double> pts(n_rays * 3), dirs(n_rays * 3), maxd_fin(n_rays);
  std::vector<int32_t> vols(n_rays);
  for (int i = 0; i < n_rays; ++i) {
    pts[3 * i + 0] = ux(rng);
    pts[3 * i + 1] = uy(rng);
    pts[3 * i + 2] = uz(rng);
    double mu = umu(rng);
    double ph = uphi(rng);
    double s = std::sqrt(std::max(0.0, 1.0 - mu * mu));
    dirs[3 * i + 0] = s * std::cos(ph);
    dirs[3 * i + 1] = s * std::sin(ph);
    dirs[3 * i + 2] = mu;
    maxd_fin[i] = expd(rng);
  }
  eng.find_volume_batch(n_rays, pts.data(), dirs.data(), vols.data());

  std::vector<double> vpts, vdirs, vmd_fin, vmd_inf;
  std::vector<int32_t> vvols;
  for (int i = 0; i < n_rays; ++i) {
    if (vols[i] >= 0 && !eng.volume(vols[i]).is_graveyard) {
      vvols.push_back(vols[i]);
      for (int a = 0; a < 3; ++a) {
        vpts.push_back(pts[3 * i + a]);
        vdirs.push_back(dirs[3 * i + a]);
      }
      vmd_fin.push_back(maxd_fin[i]);
      vmd_inf.push_back(1e300);
    }
  }
  const int64_t M = static_cast<int64_t>(vvols.size());
  std::vector<double> od(M);
  std::vector<int32_t> os(M), on(M);

  // 1 Thread
  omp_set_num_threads(1);
  eng.ray_fire_batch(M, vvols.data(), vpts.data(), vdirs.data(), vmd_fin.data(), od.data(), os.data(), on.data());
  auto t0 = std::chrono::high_resolution_clock::now();
  eng.ray_fire_batch(M, vvols.data(), vpts.data(), vdirs.data(), vmd_fin.data(), od.data(), os.data(), on.data());
  double ns1_fin = std::chrono::duration<double, std::nano>(std::chrono::high_resolution_clock::now() - t0).count() / M;

  t0 = std::chrono::high_resolution_clock::now();
  eng.ray_fire_batch(M, vvols.data(), vpts.data(), vdirs.data(), vmd_inf.data(), od.data(), os.data(), on.data());
  double ns1_inf = std::chrono::duration<double, std::nano>(std::chrono::high_resolution_clock::now() - t0).count() / M;
  int64_t misses = 0;
  for (int64_t i = 0; i < M; ++i) {
    if (os[i] < 0) misses++;
  }

  // Multi-thread (max available OpenMP threads)
  omp_set_num_threads(max_threads);
  eng.ray_fire_batch(M, vvols.data(), vpts.data(), vdirs.data(), vmd_fin.data(), od.data(), os.data(), on.data());
  t0 = std::chrono::high_resolution_clock::now();
  for (int r = 0; r < 5; ++r) {
    eng.ray_fire_batch(M, vvols.data(), vpts.data(), vdirs.data(), vmd_fin.data(), od.data(), os.data(), on.data());
  }
  double mr_fin = (5.0 * M) / std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() / 1e6;

  t0 = std::chrono::high_resolution_clock::now();
  for (int r = 0; r < 5; ++r) {
    eng.ray_fire_batch(M, vvols.data(), vpts.data(), vdirs.data(), vmd_inf.data(), od.data(), os.data(), on.data());
  }
  double mr_inf = (5.0 * M) / std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() / 1e6;

  const auto& st = eng.stats();
  std::cout << std::fixed << std::setprecision(1)
            << "  " << (enable_asd ? "AetherMC Full (ASD)   " : "AetherMC Faceted (Q8) ")
            << " | 1T fin=" << std::setw(5) << ns1_fin << " ns"
            << " | 1T INF=" << std::setw(5) << ns1_inf << " ns"
            << " | " << max_threads << "T fin=" << std::setw(5) << mr_fin << " Mray/s"
            << " | " << max_threads << "T INF=" << std::setw(5) << mr_inf << " Mray/s"
            << " | build=" << std::setw(5) << st.build_time_total_ms << " ms"
            << " | mem=" << std::setw(5) << (st.memory_bytes / (1024.0 * 1024.0)) << " MB"
            << " | miss=" << misses << "\n";
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <model.h5m> <mfp_cm> [n_rays=250000]\n";
    return 1;
  }
  std::string path = argv[1];
  double mfp = std::stod(argv[2]);
  int n_rays = (argc >= 4) ? std::stoi(argv[3]) : 250000;

  const int max_threads = omp_get_max_threads();
  std::cout << "=== " << path << " (MFP=" << mfp << " cm, N=" << n_rays << ") ===\n";
  run_mode(path, mfp, false, n_rays, max_threads);
  run_mode(path, mfp, true, n_rays, max_threads);
  return 0;
}
