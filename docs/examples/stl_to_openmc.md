# Example 02: Pure `.stl` Assembly → Zero-MOAB OpenMC

This example demonstrates a complete CAD-to-OpenMC eigenvalue workflow using **only `.stl` files** — **no MOAB, no DAGMC, no Cubit, and no `.h5m` files anywhere in the pipeline**:

1. Builds two watertight binary `.stl` parts: an HEU fuel sphere ($R = 12\text{ cm}$) and an $\text{H}_2\text{O}$ reflector shell ($R = 20\text{ cm}$ with an inner cavity).
2. Welds shared vertices, verifies outward face orientation, stitches the shared fuel/water interface into a single two-sided topological surface, and generates an automatic vacuum graveyard using `aethermc.from_stl()`.
3. Exports a compact 71 KB `.amc` binary file and runs zero-MOAB OpenMC via `<aether_universe>`.
4. Cross-checks $k_{\text{eff}}$ directly against an analytic OpenMC CSG sphere model.

**Source script:** [`examples/02_stl_to_openmc.py`](https://github.com/Qyxen/AetherMC/blob/main/examples/02_stl_to_openmc.py)

---

## Code Highlights

=== "Python Assembly & Export"

    ```python
    import aethermc

    # Weld vertices, stitch shared fuel/water surface, add automatic graveyard
    eng = aethermc.from_stl(
        {"fuel": "fuel.stl", "water": "water.stl"},
        auto_orient=True,
        auto_graveyard=True,
        graveyard_padding=5.0,
    )
    eng.export_amc("reflected_sphere.amc")
    ```

=== "OpenMC `geometry.xml`"

    ```xml
    <?xml version='1.0' encoding='utf-8'?>
    <geometry>
      <aether_universe id="1" filename="reflected_sphere.amc" />
    </geometry>
    ```

---

## Run Command

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python examples/02_stl_to_openmc.py --threads 16 --plot-out stl_sphere.png
```

## Verified Output

```text
Assembled STL -> reflected_sphere.amc (71.0 KB): 4 vols, 4 stitched surfs, 2,584 unique tris

AetherMC (STL->.amc): k_eff = 1.42688 +/- 0.00144 | 630,684 p/s | lost = 0
Analytic CSG Ref:     k_eff = 1.42662 +/- 0.00171 | 962,664 p/s | lost = 0
Tessellation delta:   +0.00026 (subdiv=3 icosphere volume ratio ~ 0.992)
```

| Model | $k_{\text{eff}}$ | Tracking Rate (16T) | Lost Particles |
|---|---:|---:|---:|
| **AetherMC (`.stl` → `.amc`, Zero-MOAB)** | `1.42688 ± 0.00144` | 630,684 p/s | **0** |
| **Analytic OpenMC CSG Reference** | `1.42662 ± 0.00171` | 962,664 p/s | **0** |

---

## Visual Output

![Equatorial slice of STL to .amc water-reflected HEU sphere vs analytic CSG](../assets/examples/02_stl_sphere.png)
