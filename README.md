# AetherMC

[![CI](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml/badge.svg)](https://github.com/Qyxen/AetherMC/actions/workflows/ci.yml)
[![Docs](https://github.com/Qyxen/AetherMC/actions/workflows/docs.yml/badge.svg)](https://qyxen.github.io/AetherMC/)

**AetherMC** (*Adaptive Exact Topological Hierarchy with Explicit Radii*) is a standalone, watertight CAD geometry and unstructured tetrahedral mesh tally engine for high-performance Monte Carlo neutron and photon transport, with native OpenMC integration (`openmc.AetherMCUniverse` and `openmc.UnstructuredMesh(..., library="aethermc")`).

It natively loads **`.h5m`** (pure HDF5), **binary/ASCII `.stl`** assemblies, **`.amc`** CAD containers, and **`.amsh` / `.vtk` / `.h5m`** tetrahedral volume meshes with **zero MOAB, zero DAGMC, zero Embree, and zero libMesh dependencies**.

**Documentation:** [Home](https://qyxen.github.io/AetherMC/) · [Installation](https://qyxen.github.io/AetherMC/installation/) · [Examples](https://qyxen.github.io/AetherMC/examples/) · [Benchmarks](https://github.com/Qyxen/benchmark_AetherMC/blob/main/docs/benchmarks.md)

---

## Highlights

- **Fast (Default Faceted `QuadPack8` + `NC-BVH8` + CSDF):** Up to **44.3×** faster `1T` ray tracing than MOAB DAGMC (**1.87×–3.44×** faster than Double-Down Embree 4.4 and up to **4.00×** faster than XDG 0.14.1 on a freeform twisted W7-X stellarator), and **9.3×–26.8×** faster full continuous-energy ENDF/B-VIII.0 OpenMC transport than MOAB (**1.41×–2.08×** vs. Double-Down; **2.69×** faster than native CSG on PWR 7×7 while matching faceted MOAB/DD physics bitwise).
- **Even Faster with Opt-in Analytic Distillation (`Aether-ASD`, `AETHERMC_ANALYTIC=1`):** Up to **67.0×** (`1T`) / **172×** (`16T`) faster ray tracing than MOAB DAGMC, **3.56×–6.57×** faster `1T` ray tracing than Double-Down with **3.8×–6.7×** lower peak RSS (`5.6–8.4 MiB` vs. `21.3–56.2 MiB`), and **3.26×** faster full OpenMC transport than native CSG on PWR 7×7 (**839k p/s** on Pebble-Bed HTGR, **2.82×** vs. Double-Down), while eliminating chord-sagitta bias (`+0.0 pcm` vs. analytic CSG sphere) and rejecting polygon false-positives (`< 6e-16` volume error on hex/oct prisms).
- **Unstructured Tet4 Mesh Tallies (`AetherMesh`):** Up to **38.1×** faster than MOAB `UnstructuredMesh`, **3.95×** faster than XDG 0.14.1 `XDGMesh` (`Embree 4`), up to **68×** faster mesh initialization (`0.06 s` vs. `4.08 s` at 82,944 tets), and **14.0× / 2.93×** faster than MOAB / XDG on non-convex hollow-cavity annular meshes (`r = 1.000000`, `5.39e-10` conservation error).
- **Watertight & Zero External Geometry Stack:** `fp-contract=off` shared-diagonal `QuadPack8` leaves with conservative normal-cone culling (**0 / 80,000** adversarial edge/vertex torture misses, **0 / 800,000** parity mismatches vs. Embree 4 across all four CAD models, **0** lost OpenMC particles) — zero MOAB, DAGMC, Embree, or libMesh required.

## License

[MIT License](LICENSE) — Copyright © 2026 Hridoy Kabiraj & AetherMC Contributors.
