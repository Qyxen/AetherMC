# Examples

Explore runnable, end-to-end examples covering AetherMC's Python ray-tracing API, multi-part `.stl` assemblies, fusion & fission `.h5m` reactor transport in zero-MOAB OpenMC, hybrid CSG + CAD models, and standalone C embedding. Every output and cross-section plot below was generated directly by the corresponding script in [`examples/`](https://github.com/Qyxen/AetherMC/tree/main/examples).

<div class="grid cards" markdown>

-   :material-ray-start-arrow:{ .lg .middle } **01 · Standalone Python Ray Tracing**

    ---

    Load `.h5m`/`.stl`/`.amc`, measure exact volumes, trace 500k rays in parallel, and rasterize a 600×600 CAD slice in **5.6 ms**.

    [:octicons-arrow-right-24: View Example](python_raytracing.md)

-   :material-cube-scan:{ .lg .middle } **02 · Pure `.stl` Assembly → OpenMC**

    ---

    Stitch multi-part binary `.stl` parts into `.amc`, run zero-MOAB OpenMC, and verify $k_{\text{eff}}$ against analytic CSG (`+0.00026` delta).

    [:octicons-arrow-right-24: View Example](stl_to_openmc.md)

-   :material-fire-circle:{ .lg .middle } **03 · Fusion Tokamak TBR (`.h5m`)**

    ---

    14.1 MeV D-T plasma ring inside a 102k-triangle non-convex D-torus blanket computing Tritium Breeding Ratio (`0.68144 ± 0.00216`).

    [:octicons-arrow-right-24: View Example](tokamak_tbr.md)

-   :material-reactor:{ .lg .middle } **04 · PWR 7×7 & Reflective CAD**

    ---

    102-volume PWR assembly eigenvalue (`k = 0.15426`, **400k+ p/s**) plus OpenMC's official reflective CAD test (`refl/dagmc.h5m`).

    [:octicons-arrow-right-24: View Example](fission_and_reflective.md)

-   :material-layers-triple:{ .lg .middle } **05 · Hybrid CSG + CAD & C API**

    ---

    Nest an `<aether_universe>` inside a native CSG box (no CAD graveyard needed) and embed `libaethermc.so` directly from C.

    [:octicons-arrow-right-24: View Example](hybrid_and_c_api.md)

</div>
