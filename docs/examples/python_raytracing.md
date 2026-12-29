# Example 01: Standalone Python Ray Tracing & Slice Plotting

This example demonstrates AetherMC's standalone Python API (`pip install -e .`) with **zero MOAB, zero DAGMC, and zero OpenMC runtime required**:

- Loading a 102k-triangle `.h5m` CAD file via pure HDF5 (`aethermc.load()`)
- Inspecting BVH8, convex fast-path, and anisotropic CSDF statistics
- Computing exact cell volumes via the divergence theorem (`measure_volume()`)
- Tracing single rays step-by-step across material boundaries and running an OpenMP-parallel 500,000-ray batch (`ray_fire_batch()`)
- Rasterizing a 600×600 (360,000-point) 2D cross-section in **5.6 ms** using `find_volume_batch()`

**Source script:** [`examples/01_python_raytracing.py`](https://github.com/Qyxen/AetherMC/blob/main/examples/01_python_raytracing.py)

---

## Code Highlights

```python
import time
import numpy as np
import aethermc

# 1. Load .h5m, .amc, or .stl (zero MOAB/DAGMC)
eng = aethermc.load("bench_models/tokamak_blanket.h5m")
st = eng.stats()
print(f"{st.num_volumes} volumes, {st.num_surfaces} surfaces, {st.num_unique_tris:,} tris")

# 2. Exact volume measurement & step-by-step ray trace
origin = np.array([620.0, 0.0, 0.0])
direction = np.array([1.0, 0.0, 0.0])
vol = eng.find_volume(origin, direction)

pos, excl_tri = origin.copy(), -1
for step in range(4):
    hit = eng.ray_fire(vol, pos, direction, exclude_tri_id=excl_tri)
    pos = pos + hit.dist * direction
    print(f"step {step + 1}: d={hit.dist:8.3f} cm -> next_vol={hit.next_vol_idx} ({eng.volumes[hit.next_vol_idx].material})")
    vol, excl_tri = hit.next_vol_idx, hit.tri_id

# 3. OpenMP-parallel 500k-ray batch fire
rng = np.random.default_rng(42)
dirs = rng.normal(size=(500_000, 3))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
orgs = np.broadcast_to(origin, (500_000, 3)).copy()
v_ids = np.full(500_000, eng.find_volume(origin), dtype=np.int32)

t0 = time.perf_counter()
dists, surfs, _, _ = eng.ray_fire_batch(v_ids, orgs, dirs)
print(f"Throughput: {500_000 / (time.perf_counter() - t0) / 1e6:.2f} Mray/s")
```

---

## Run Command

```bash
python examples/01_python_raytracing.py \
  bench_models/tokamak_blanket.h5m \
  --plot-out slice.png
```

## Verified Output

```text
Model:    tokamak_blanket.h5m
Topology: 7 volumes, 6 surfaces, 102,424 unique triangles
Accel:    BVH8=6, convex=0, CSDF=64x64x64 (66.1% interior)
Build:    152.8 ms | Memory: 37.30 MB

Volume summary (first 6 volumes):
  vol[ 0] id=  1  mat=void        V=  775015406.29 cm^3
  vol[ 1] id=  2  mat=tungsten    V=   78295559.44 cm^3
  vol[ 2] id=  3  mat=lipb        V=  649455839.21 cm^3
  vol[ 3] id=  4  mat=steel       V=  449409664.28 cm^3
  vol[ 4] id=  5  mat=void        V= 3780823530.77 cm^3
  vol[ 5] id=  6  mat=graveyard   V=   99251000.00 cm^3 [graveyard]

Ray trace from [620.0, 0.0, 0.0] along +X (start vol=0, mat=void):
  step 1: d= 200.000 cm -> surf= 0 -> next_vol= 1 (tungsten)
  step 2: d=  10.000 cm -> surf= 1 -> next_vol= 2 (lipb)
  step 3: d=  70.000 cm -> surf= 2 -> next_vol= 3 (steel)
  step 4: d=  40.000 cm -> surf= 3 -> next_vol= 4 (void)

Batch ray_fire (500,000 rays, OpenMP): 16.18 ms -> 30.89 Mray/s (hits=500,000/500,000, mean dist=361.02 cm)
Rasterized 600x600 (360,000 pts) slice in 5.6 ms (64.3 Mpts/s)
```

---

## Visual Output

![Poloidal cross-section rasterized by AetherMC find_volume_batch](../assets/examples/01_python_slice.png)
