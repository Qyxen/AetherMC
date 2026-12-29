"""Example 01: Standalone Python Ray Tracing & Geometry Inspection (Zero MOAB/DAGMC)."""

from pathlib import Path
import time
import numpy as np
import aethermc

# 1. Load a CAD file (.h5m, .amc, or .stl) directly — no MOAB or DAGMC required
model_path = Path(__file__).resolve().parent.parent / "bench_models" / "tokamak_blanket.h5m"
eng = aethermc.load(model_path)

st = eng.stats()
csdf_pct = 100.0 * st.csdf_interior_voxels / max(st.csdf_total_voxels, 1)
print(f"Loaded {model_path.name}: {st.num_volumes} volumes, {st.num_surfaces} surfaces, "
      f"{st.num_unique_tris:,} tris")
print(f"CSDF {st.csdf_shape} ({csdf_pct:.1f}% interior) | "
      f"{st.memory_bytes / 1024**2:.2f} MB | built in {st.build_time_total_ms:.1f} ms\n")

# 2. Exact volume measurement (divergence theorem)
for i, v in enumerate(eng.volumes):
    if not v.is_implicit_complement:
        print(f"  vol[{i}] mat={v.material or 'void':<10s}  V = {eng.measure_volume(i):14.2f} cm^3")

# 3. Single-ray trace outward along +X from the plasma center
origin = np.array([620.0, 0.0, 0.0])
direction = np.array([1.0, 0.0, 0.0])
vol = eng.find_volume(origin, direction)

print(f"\nRay trace from {origin.tolist()} along +X:")
pos, excl_tri = origin.copy(), -1
for step in range(4):
    hit = eng.ray_fire(vol, pos, direction, exclude_tri_id=excl_tri)
    if hit.surf_idx < 0:
        break
    pos = pos + hit.dist * direction
    nxt = eng.volumes[hit.next_vol_idx].material
    print(f"  step {step + 1}: d = {hit.dist:7.3f} cm -> surf {hit.surf_idx} -> vol[{hit.next_vol_idx}] ({nxt})")
    vol, excl_tri = hit.next_vol_idx, hit.tri_id

# 4. OpenMP-parallel batch ray-fire (500,000 rays)
n_rays = 500_000
rng = np.random.default_rng(42)
dirs = rng.normal(size=(n_rays, 3))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
orgs = np.broadcast_to(origin, (n_rays, 3)).copy()
v_ids = np.full(n_rays, eng.find_volume(origin), dtype=np.int32)

t0 = time.perf_counter()
dists, surfs, next_vols, _ = eng.ray_fire_batch(v_ids, orgs, dirs)
dt = time.perf_counter() - t0
print(f"\nBatch ray_fire: {n_rays:,} rays in {dt * 1e3:.2f} ms ({n_rays / dt / 1e6:.2f} Mray/s)")
