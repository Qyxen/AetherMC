# Example 05: Hybrid CSG + CAD & Standalone C Embedding

This page demonstrates two advanced integration patterns:

1. **Part A — Hybrid CSG + CAD Geometry**: Nesting an `<aether_universe>` (with **no CAD graveyard**) inside a native OpenMC CSG cell surrounded by a CSG reflector and vacuum boundary planes.
2. **Part B — Standalone C Embedding**: Linking `libaethermc.so` directly from a 45-line C program using `include/aethermc/aethermc_c.h`.

**Source files:**
- [`examples/05_hybrid_csg_and_c_api/hybrid_csg_cad.py`](https://github.com/Qyxen/AetherMC/blob/main/examples/05_hybrid_csg_and_c_api/hybrid_csg_cad.py)
- [`examples/05_hybrid_csg_and_c_api/embed_aethermc.c`](https://github.com/Qyxen/AetherMC/blob/main/examples/05_hybrid_csg_and_c_api/embed_aethermc.c)

---

## Part A: Hybrid CSG + CAD (No CAD Graveyard Required)

Because AetherMC implements OpenMC's `Universe` interface cleanly (`GeometryType::AETHER`), any `.h5m` or `.amc` CAD universe can be placed as the `fill` of a native CSG cell. Particles seamlessly cross between CAD triangle surfaces and analytic CSG planes.

### `geometry.xml`

```xml
<?xml version='1.0' encoding='utf-8'?>
<geometry>
  <!-- Inner CSG box (±12 cm) filled with an AetherMC CAD universe -->
  <surface id="1"  type="x-plane" coeffs="-12.0" />
  <surface id="2"  type="x-plane" coeffs="12.0" />
  <surface id="3"  type="y-plane" coeffs="-12.0" />
  <surface id="4"  type="y-plane" coeffs="12.0" />
  <surface id="5"  type="z-plane" coeffs="-12.0" />
  <surface id="6"  type="z-plane" coeffs="12.0" />

  <!-- Outer CSG reflector (±18 cm) with analytic vacuum boundaries -->
  <surface id="11" type="x-plane" coeffs="-18.0" boundary="vacuum" />
  <surface id="12" type="x-plane" coeffs="18.0"  boundary="vacuum" />
  <surface id="13" type="y-plane" coeffs="-18.0" boundary="vacuum" />
  <surface id="14" type="y-plane" coeffs="18.0"  boundary="vacuum" />
  <surface id="15" type="z-plane" coeffs="-18.0" boundary="vacuum" />
  <surface id="16" type="z-plane" coeffs="18.0"  boundary="vacuum" />

  <!-- STL -> .amc fuel sphere built with auto_graveyard=False -->
  <aether_universe id="10" filename="fuel_sphere.amc" auto_geom_ids="true" />

  <cell id="100" universe="0" fill="10" region="1 -2 3 -4 5 -6" />
  <cell id="101" universe="0" material="2" region="(11 -12 13 -14 15 -16) ~(1 -2 3 -4 5 -6)" />
</geometry>
```

### Run Command & Verified Output

```bash
OPENMC_CROSS_SECTIONS=/path/to/cross_sections.xml \
  python examples/05_hybrid_csg_and_c_api/hybrid_csg_cad.py --threads 16 --plot-out hybrid.png
```

```text
Hybrid CSG + CAD: k_eff = 1.20710 +/- 0.00176 | 572,789 p/s | lost = 0
```

![Hybrid CSG + CAD cross-section showing an AetherMC CAD fuel sphere inside a CSG reflector](../assets/examples/05_hybrid_csg_cad.png)

---

## Part B: Embedding `libaethermc` in C / C++

Any C, C++, Rust, Fortran, or Julia transport code can embed AetherMC directly through its stable C ABI (`include/aethermc/aethermc_c.h`) with zero MOAB or DAGMC dependencies.

### Code (`embed_aethermc.c`)

```c
#include "aethermc/aethermc_c.h"
#include <math.h>
#include <stdio.h>

int main(int argc, char** argv) {
  AetherMCConfig cfg = aethermc_default_config();
  AetherMCEngine* eng = aethermc_create(&cfg);
  if (!eng || !aethermc_load_file(eng, argv[1], 1.0)) return 1;

  AetherMCStats st = aethermc_stats(eng);
  printf("Loaded '%s': %d volumes, %d surfaces, %d tris (%.2f MB, built in %.1f ms)\n",
         argv[1], st.num_volumes, st.num_surfaces, st.num_unique_tris,
         (double)st.memory_bytes / (1024.0 * 1024.0), st.build_time_total_ms);

  double pos[3] = {620.0, 0.0, 0.0}, dir[3] = {1.0, 0.0, 0.0};
  int32_t vol = aethermc_find_volume(eng, pos, dir);
  printf("Start volume: %d (material='%s')\n", vol, aethermc_volume_material(eng, vol));

  int32_t excl_tri = -1;
  for (int step = 0; step < 4 && vol >= 0; ++step) {
    AetherMCRayHit hit = aethermc_ray_fire(eng, vol, pos, dir, INFINITY, excl_tri, 1);
    if (hit.surf_idx < 0) break;
    for (int k = 0; k < 3; ++k) pos[k] += hit.dist * dir[k];
    printf("  step %d: d = %8.3f cm -> surf %2d -> next_vol %2d ('%s')\n",
           step + 1, hit.dist, hit.surf_idx, hit.next_vol_idx,
           aethermc_volume_material(eng, hit.next_vol_idx));
    vol = hit.next_vol_idx;
    excl_tri = hit.tri_id;
  }

  aethermc_destroy(eng);
  return 0;
}
```

### Compile, Run & Verified Output

```bash
gcc -O2 examples/05_hybrid_csg_and_c_api/embed_aethermc.c \
    -Iinclude -Lbuild/aethermc -Wl,-rpath,build/aethermc -laethermc -lm -o embed_demo
./embed_demo bench_models/tokamak_blanket.h5m
```

```text
Loaded 'bench_models/tokamak_blanket.h5m': 7 volumes, 6 surfaces, 102424 tris (37.30 MB, built in 155.8 ms)
Start volume: 0 (material='void')
  step 1: d =  200.000 cm -> surf  0 -> next_vol  1 ('tungsten')
  step 2: d =   10.000 cm -> surf  1 -> next_vol  2 ('lipb')
  step 3: d =   70.000 cm -> surf  2 -> next_vol  3 ('steel')
  step 4: d =   40.000 cm -> surf  3 -> next_vol  4 ('void')
```
