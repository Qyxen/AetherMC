# Example 04: PWR 7×7 Assembly & Reflective CAD Boundaries

This example covers two fission-reactor transport workflows in zero-MOAB OpenMC:

1. **Part A — 7×7 PWR Fuel Assembly (`pwr_assembly.h5m`)**: 102 CAD volumes (49 UO₂ fuel pins, 49 hollow Zircaloy cladding tubes, H₂O moderator, steel shroud, graveyard; 35,316 triangles) running a continuous-energy eigenvalue simulation.
2. **Part B — Reflective CAD Boundary Conditions (`refl/dagmc.h5m`)**: OpenMC's official upstream reflective CAD regression model loaded directly via pure-HDF5 `<aether_universe auto_geom_ids="true" />`.

**Source script:** [`examples/04_fission_and_reflective.py`](https://github.com/Qyxen/AetherMC/blob/main/examples/04_fission_and_reflective.py)

---

## Code Highlights

=== "Part A: PWR 7×7 `geometry.xml`"

    ```xml
    <?xml version='1.0' encoding='utf-8'?>
    <geometry>
      <aether_universe id="1" filename="pwr_assembly.h5m" />
    </geometry>
    ```

=== "Part B: Reflective CAD `geometry.xml`"

    ```xml
    <?xml version='1.0' encoding='utf-8'?>
    <geometry>
      <aether_universe id="1" filename="dagmc.h5m" auto_geom_ids="true" />
    </geometry>
    ```

!!! tip "Per-Cell Material, Temperature & Density Overrides"
    `<aether_universe>` supports the same nested `<cell>` override syntax as OpenMC's `<dagmc_universe>`:
    ```xml
    <aether_universe id="1" filename="pwr_assembly.h5m">
      <cell id="3" material="1" temperature="900.0" density="10.4" />
    </aether_universe>
    ```

---

## Run Command

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python examples/04_fission_and_reflective.py --threads 16 --plot-out pwr_7x7.png
```

## Verified Output

```text
[A] PWR 7x7 Assembly:  k_eff = 0.15426 +/- 0.00066 | 400,191 p/s | lost = 0
[B] Reflective CAD:    k_eff = 1.39454 +/- 0.00225 | 322,214 p/s | lost = 0
```

| Case | Triangles | $k_{\text{eff}}$ | Tracking Rate (16T) | Lost Particles |
|---|---:|---:|---:|---:|
| **PWR 7×7 Assembly** (`pwr_assembly.h5m`) | 35,316 | `0.15426 ± 0.00066` | 400,191 p/s | **0** |
| **Reflective CAD** (`refl/dagmc.h5m`) | 10,800 | `1.39454 ± 0.00225` | 322,214 p/s | **0** |

---

## Visual Output

![XY midplane cross-section of the 7x7 PWR CAD assembly](../assets/examples/04_pwr_7x7.png)
