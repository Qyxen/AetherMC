# Examples

Explore **full end-to-end Jupyter Notebook examples** covering AetherMC's Python ray-tracing API, multi-part `.stl` assemblies, fusion & fission `.h5m` reactor transport in zero-MOAB OpenMC, hybrid CSG + CAD models, and standalone C embedding. Every notebook includes complete runnable cells, live executed outputs, and inline 2D cross-section plots (with a one-click download button at the top of each page).

<div class="grid cards" markdown>

-   :material-ray-start-arrow:{ .lg .middle } **01 · Standalone Python Ray Tracing**

    ---

    Load `.h5m`, measure exact volumes & areas, trace 500k rays in parallel, and rasterize a 600×600 CAD slice in **milliseconds**.

    [:octicons-arrow-right-24: Open Notebook](01_python_raytracing.ipynb)

-   :material-cube-scan:{ .lg .middle } **02 · Pure `.stl` Assembly → OpenMC**

    ---

    Generate & stitch multi-part binary `.stl` parts into `.amc`, run zero-MOAB OpenMC, and achieve **0.0 pcm** $k_{\text{eff}}$ parity with analytic CSG (with opt-in `Aether-ASD`).

    [:octicons-arrow-right-24: Open Notebook](02_stl_to_openmc.ipynb)

-   :material-fire-circle:{ .lg .middle } **03 · Fusion Tokamak TBR (`.h5m`)**

    ---

    14.1 MeV D-T plasma ring inside a 102k-triangle non-convex D-torus blanket computing Tritium Breeding Ratio (`0.68147 ± 0.00249`).

    [:octicons-arrow-right-24: Open Notebook](03_tokamak_tbr.ipynb)

-   :material-reactor:{ .lg .middle } **04 · PWR 7×7 & Reflective CAD**

    ---

    102-volume PWR assembly eigenvalue (`k = 0.15261`, matching native CSG!) plus OpenMC's official reflective CAD test (`refl/dagmc.h5m`).

    [:octicons-arrow-right-24: Open Notebook](04_fission_and_reflective.ipynb)

-   :material-layers-triple:{ .lg .middle } **05 · Hybrid CSG + CAD & C API**

    ---

    Nest an `<aether_universe>` inside a native CSG box (no CAD graveyard needed) and compile & run a standalone C embedding demo.

    [:octicons-arrow-right-24: Open Notebook](05_hybrid_csg_and_c_api.ipynb)

-   :material-cube-outline:{ .lg .middle } **06 · Unstructured Tet Mesh Tally**

    ---

    Score track-length neutron flux & fission over an unstructured tetrahedral volume mesh (`AetherMesh`) with native `.vtk` export and zero MOAB.

    [:octicons-arrow-right-24: Open Notebook](06_unstructured_mesh_tally.ipynb)

</div>
