Benchmarks & Verification
=========================

This page summarizes AetherMC's geometric exactness, raw ray-tracing throughput,
and full continuous-energy OpenMC transport performance compared against
**MOAB DAGMC (OBBTree)**, **Double-Down (Intel Embree 4.4.0)**, and **native
analytic OpenMC CSG**.

Hardware & Software Environment
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Parameter
     - Configuration
   * - CPU
     - AMD Ryzen 7 8745H (8 cores / 16 threads, Zen 4, AVX-512)
   * - Compiler
     - GCC 15.2.0 (``-O3 -march=native``, OpenMP)
   * - Monte Carlo Engine
     - OpenMC 0.16.0 (continuous-energy ENDF/B-VIII.0)
   * - Baselines
     - MOAB DAGMC (OBBTree) and Double-Down + Intel Embree 4.4.0
   * - AetherMC Build
     - Standalone zero-MOAB, zero-DAGMC, zero-Embree (``libaethermc.so``)

Benchmark CAD Models
^^^^^^^^^^^^^^^^^^^^

1. **PWR 7×7 Fuel Assembly** (``pwr_assembly.h5m``) — 35,316 triangles, 102
   volumes (49 fuel pins, hollow Zircaloy cladding, water moderator, steel
   shroud, graveyard).
2. **ITER-Style D-Torus Fusion Tokamak** (``tokamak_blanket.h5m``) — 102,424
   triangles, 7 volumes, **100% non-convex** toroidal shells (tungsten first
   wall, LiPb breeding blanket, steel shield, graveyard).
3. **Pebble-Bed HTGR Core** (``pebble_bed.h5m``) — 177,000+ triangles, 220
   volumes (216 tessellated UO₂ fuel pebbles in helium coolant and graphite
   reflector).
4. **OpenMC Official Reflective CAD Test**
   (``contrib/openmc/tests/regression_tests/dagmc/refl/dagmc.h5m``) — upstream
   OpenMC regression model exercising reflective CAD boundary conditions.

1. Raw Ray-Tracing Throughput & Watertightness
----------------------------------------------

Measured across **150,000 random interior rays** (cross-checked ray-for-ray
against Double-Down / Embree 4.4) plus **60,000 adversarial rays aimed directly
at shared triangle vertices and edges**.

Accuracy & Watertightness
^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 62 38

   * - Verification Check
     - Result
   * - Random rays missed (150,000 rays)
     - **0**
   * - Surface ID / next-volume mismatches
     - **0**
   * - CSDF false-positive short-circuits
     - **0**
   * - Max relative distance error vs. Embree 4.4
     - :math:`2.8 \times 10^{-13}` – :math:`6.2 \times 10^{-12}`
   * - Vertex- and edge-aimed torture rays missed (60,000 rays)
     - **0 / 60,000**

Raw Ray-Tracing Speed (1 Thread & 16 Threads)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 26 14 15 14 15 16

   * - CAD Model
     - MOAB DAGMC (1T)
     - Double-Down Embree 4.4 (1T)
     - AetherMC Full (1T)
     - Speedup (vs DAGMC / DD)
     - 16T: DD → AetherMC
   * - **PWR 7×7 Assembly** (35k tris)
     - 2,862 ns/ray
     - 256.3 ns/ray
     - **121.6 ns/ray**
     - **23.5× / 2.11×**
     - 30.0 → **86.9 Mray/s (2.90×)**
   * - **ITER D-Torus Tokamak** (102k tris)
     - 4,690 ns/ray
     - 636.7 ns/ray
     - **76.4 ns/ray**
     - **61.4× / 8.33×**
     - 23.5 → **140.7 Mray/s (6.00×)**
   * - **Pebble-Bed HTGR** (177k tris)
     - 2,872 ns/ray
     - 343.8 ns/ray
     - **77.1 ns/ray**
     - **37.2× / 4.46×**
     - 35.3 → **172.2 Mray/s (4.87×)**

.. note::

   CSDF + inscribed-primitive short-circuit rate on finite collision steps:
   **69.7%** on ITER D-Torus Tokamak and **54.6%** on Pebble-Bed HTGR.

2. Full End-to-End OpenMC Transport (16 Threads, ENDF/B-VIII.0)
---------------------------------------------------------------

Every engine runs the **exact same ``.h5m`` mesh**, ENDF/B-VIII.0 materials,
source distribution, tallies, and RNG seed (``12345``). Tracking rates are
OpenMC's reported active-batch ``particles/second`` (including cross-section
lookups, collision physics, and tallies).

.. list-table::
   :header-rows: 1
   :widths: 26 12 14 14 14 20

   * - OpenMC Simulation
     - MOAB DAGMC
     - Double-Down (Embree 4.4)
     - AetherMC (Zero-MOAB)
     - Speedup (vs DAGMC / DD)
     - Physics Check (``0`` lost)
   * - **ITER D-Torus Tokamak** (14.1 MeV D-T, TBR)
     - 4,793 p/s
     - 51,154 p/s
     - **95,516 p/s**
     - **19.93× / 1.87×**
     - TBR = ``0.68144 ± 0.00216`` (exact match)
   * - **Pebble-Bed HTGR** (Eigenvalue :math:`k_{\text{eff}}`)
     - 18,374 p/s
     - 152,011 p/s
     - **280,521 p/s**
     - **15.27× / 1.85×**
     - :math:`k_{\text{eff}}` = ``0.47414 ± 0.00158`` (exact match)
   * - **PWR 7×7 Assembly** (Eigenvalue :math:`k_{\text{eff}}`)
     - 67,045 p/s
     - 264,928 p/s
     - **419,341 p/s** [1]_
     - **6.25× / 1.58×**
     - :math:`k_{\text{eff}}` = ``0.15426 ± 0.00066`` (exact match)
   * - *Native Analytic OpenMC CSG Reference (PWR 7×7)*
     - —
     - —
     - *411,606 p/s*
     - *AetherMC* :math:`\ge` **1.02×** *of CSG*
     - :math:`k_{\text{eff}}` = ``0.15283 ± 0.00102``
   * - **OpenMC Reflective Test** (``refl/dagmc.h5m``)
     - —
     - 168,050 p/s
     - **317,386 p/s**
     - **— / 1.89×**
     - :math:`k_{\text{eff}}` = ``1.39454 ± 0.00225`` (``0`` lost)

.. [1] On the standalone zero-MOAB ``GeometryType::AETHER`` binary (removing
       DAGMC wrapper dispatch completely), PWR 7×7 reached **527,111 p/s**
       (:math:`k_{\text{eff}}` = ``0.15426 ± 0.00066``, ``0`` lost).

3. Pure ``.stl`` → ``.amc`` Zero-MOAB Verification
--------------------------------------------------

To verify the end-to-end CAD workflow without ``.h5m`` or MOAB anywhere in the
pipeline, ``tests/test_openmc_integration.py`` generates a two-part binary
``.stl`` assembly (water-reflected HEU sphere), stitches shared faces into
``.amc`` via ``aethermc.from_stl()``, and compares against an analytic CSG
sphere model in OpenMC:

.. list-table::
   :header-rows: 1
   :widths: 44 22 20 14

   * - Model
     - :math:`k_{\text{eff}}`
     - Tracking Rate (16T)
     - Lost Particles
   * - **STL → .amc → OpenMC (<aether_universe>)**
     - ``1.42114 ± 0.00411``
     - 509,822 p/s
     - **0**
   * - **Analytic OpenMC CSG Reference**
     - ``1.43230 ± 0.00350``
     - 1,035,280 p/s
     - **0**

*(The ~0.7% :math:`k_{\text{eff}}` offset corresponds directly to the
finite-tessellation volume ratio of a subdivision-3 icosphere relative to an
exact sphere.)*

4. Reproducing the Benchmarks
-----------------------------

End-to-End Integration & Physics Verification
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   ./scripts/build_openmc.sh --jobs $(nproc)
   OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
     python tests/test_openmc_integration.py --threads $(nproc)

Full 3-Reactor OpenMC Benchmark Suite
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run AetherMC alone:

.. code-block:: bash

   OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
     python tests/run_openmc_benchmarks.py --threads $(nproc)

Optionally compare side-by-side against your own pre-built MOAB DAGMC and/or
Double-Down OpenMC executables:

.. code-block:: bash

   OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
     python tests/run_openmc_benchmarks.py \
       --openmc-aether ./build/openmc/bin/openmc \
       --openmc-moab /path/to/openmc_moab \
       --openmc-dd /path/to/openmc_double_down \
       --threads $(nproc)
