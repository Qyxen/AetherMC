# AetherMC

[![CI](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml/badge.svg)](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml)
[![Docs](https://github.com/Qyxen/AetherMC/actions/workflows/docs.yml/badge.svg)](https://qyxen.github.io/AetherMC/)

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, watertight CAD geometry engine for high-performance Monte Carlo neutron and photon transport, with native OpenMC integration (`openmc.AetherMCUniverse`).

It natively loads **`.h5m`** (pure HDF5), **binary/ASCII `.stl`** assemblies, and **`.amc`** containers with **zero MOAB, zero DAGMC, and zero Embree dependencies**.

**Documentation:** [Home](https://qyxen.github.io/AetherMC/) · [Installation](https://qyxen.github.io/AetherMC/installation/) · [Examples](https://qyxen.github.io/AetherMC/examples/) · [Benchmarks](https://qyxen.github.io/AetherMC/benchmarks/)

---

## Highlights

- **Fast:** Up to **61×** faster raw ray tracing than MOAB DAGMC (**8.3×** vs. Double-Down Embree 4.4) and **6×–20×** faster full continuous-energy OpenMC transport.
- **Watertight:** Single-pass AVX-512 FP64 Woop-8 + conservative BVH8 (`fp-contract=off`) verified with **0 / 60,000** edge/vertex misses and **0** lost OpenMC particles.
- **Physics–Geometry Co-Design:** Anisotropic $64^3$ Conservative Signed-Distance Field (CSDF) + inscribed primitives short-circuit interior collisions in ~3 ns with exact surface tracking.
- **Zero MOAB / DAGMC / Embree:** Pure C++17 + OpenMP core with C ABI, Python package, and clean out-of-source OpenMC integration.

## License

[MIT License](LICENSE) — Copyright © 2026 Hridoy Kabiraj & AetherMC Contributors.
