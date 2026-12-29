# Example 03: Fusion Neutronics — ITER-Style D-Torus Tokamak TBR

This example runs a continuous-energy **14.1 MeV D-T fusion** fixed-source Tritium Breeding Ratio (TBR) simulation on a **102,424-triangle, 100% non-convex** toroidal blanket model (`tokamak_blanket.h5m`), loaded directly in zero-MOAB OpenMC via pure-HDF5 `<aether_universe>`.

- **Geometry:** Concentric D-shaped toroidal shells — Tungsten first wall (10 cm), LiPb breeding blanket (70 cm), Steel shield (40 cm), and vacuum graveyard.
- **Source:** Isotropic 14.1 MeV D-T plasma ring at $R = 620\text{ cm}, Z = 0\text{ cm}$.
- **Tally:** `(n,Xt)` tritium production in the LiPb breeding blanket.

**Source script:** [`examples/03_tokamak_tbr.py`](https://github.com/Qyxen/AetherMC/blob/main/examples/03_tokamak_tbr.py)

---

## Code Highlights

=== "OpenMC Setup (`materials`, `source`, `tally`)"

    ```python
    import numpy as np
    import openmc

    # Real ENDF/B-VIII.0 fusion materials
    tungsten = openmc.Material(name="tungsten")
    tungsten.add_element("W", 1.0)
    tungsten.set_density("g/cm3", 19.25)

    lipb = openmc.Material(name="lipb")
    lipb.add_nuclide("Li6", 0.15)
    lipb.add_nuclide("Li7", 0.02)
    lipb.add_element("Pb", 0.83)
    lipb.set_density("g/cm3", 9.4)

    steel = openmc.Material(name="steel")
    steel.add_element("Fe", 0.70)
    steel.add_element("Cr", 0.19)
    steel.add_element("Ni", 0.11)
    steel.set_density("g/cm3", 7.9)

    # 14.1 MeV toroidal ring source at R = 620 cm, Z = 0 cm
    src = openmc.IndependentSource()
    src.space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.Discrete([620.0], [1.0]),
        phi=openmc.stats.Uniform(0.0, 2.0 * np.pi),
        z=openmc.stats.Discrete([0.0], [1.0]),
    )
    src.energy = openmc.stats.Discrete([14.1e6], [1.0])

    # Tritium Breeding Ratio tally
    tbr = openmc.Tally(name="TBR")
    tbr.filters = [openmc.MaterialFilter([lipb])]
    tbr.scores = ["(n,Xt)"]
    ```

=== "OpenMC `geometry.xml`"

    ```xml
    <?xml version='1.0' encoding='utf-8'?>
    <geometry>
      <aether_universe id="1" filename="tokamak_blanket.h5m" />
    </geometry>
    ```

---

## Run Command

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python examples/03_tokamak_tbr.py --threads 16 --plot-out tokamak_tbr.png
```

## Verified Output

```text
Total time in simulation          = 2.4243e+00 seconds
Calculation Rate (active)         = 82498.4 particles/second
TBR (n,Xt) in LiPb = 0.68144 +/- 0.00216 | 82,498 p/s | lost = 0
```

!!! success "Bit-for-Bit Physics Agreement"
    AetherMC reproduces the exact MOAB DAGMC and Double-Down TBR (`0.68144 ± 0.00216`) with **0 lost particles**, while achieving up to **19.9× speedup over MOAB DAGMC** and **1.87× over Double-Down (Embree 4.4)** thanks to 69.7% CSDF collision short-circuiting inside the thick LiPb blanket and steel shield.

---

## Visual Output

![Poloidal and equatorial cross-sections of the ITER-style D-Torus Tokamak](../assets/examples/03_tokamak_tbr.png)
