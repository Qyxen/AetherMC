# AetherMC

[![CI](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml/badge.svg)](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml)
[![Docs](https://github.com/Qyxen/AetherMC/actions/workflows/docs.yml/badge.svg)](https://qyxen.github.io/AetherMC/)

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, watertight CAD geometry and unstructured tetrahedral mesh tally engine for high-performance Monte Carlo neutron and photon transport, with native OpenMC integration (`openmc.AetherMCUniverse` and `openmc.UnstructuredMesh(..., library="aethermc")`).

It natively loads **`.h5m`** (pure HDF5), **binary/ASCII `.stl`** assemblies, **`.amc`** CAD containers, and **`.amsh` / `.vtk` / `.h5m`** tetrahedral volume meshes with **zero MOAB, zero DAGMC, zero Embree, and zero libMesh dependencies**.

**Documentation:** [Home](https://qyxen.github.io/AetherMC/) · [Installation](https://qyxen.github.io/AetherMC/installation/) · [Examples](https://qyxen.github.io/AetherMC/examples/) · [Benchmarks](https://github.com/Qyxen/benchmark_AetherMC/blob/main/docs/benchmarks.md)

---

## Highlights

- **Fast:** Up to **70.7×** faster raw ray tracing than MOAB DAGMC (**9.6×** vs. Double-Down Embree 4.4), **8×–22×** faster full continuous-energy OpenMC transport (**1.32× faster than native CSG** on PWR 7×7), and up to **37×** faster unstructured tetrahedral mesh tallies than MOAB.
- **Higher Geometric Quality (`Aether-ASD`):** Automatically certifies and distills closed spheres, cylinders, and axisymmetric surfaces of revolution per CAD surface into L1/L2-resident AVX-512 analytic primitives — eliminating polygonal chord-sagitta volume bias (`0.0 pcm` vs. analytic CSG) while preserving bit-exact faceted parity (`AETHERMC_ANALYTIC=0`).
- **Watertight & Compact (`QuadPack8` + `NC-BVH8`):** 16-triangle shared-diagonal FP64 watertight leaves (`fp-contract=off`, **2.6×** less RAM) with zero-overhead quantized normal-cone culling and ~3 ns CSDF collision short-circuiting (**0 / 60,000** edge/vertex misses, **0** lost OpenMC particles).
- **Zero MOAB / DAGMC / Embree / libMesh:** Pure C++17 + OpenMP core with C ABI, Python package (`aethermc`), native `.vtk` tally export, and clean out-of-source OpenMC integration.

## License

[MIT License](LICENSE) — Copyright © 2026 Hridoy Kabiraj & AetherMC Contributors.
