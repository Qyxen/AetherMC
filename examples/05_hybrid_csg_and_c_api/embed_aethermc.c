/* Example 05b: Minimal Standalone C Program Embedding libaethermc.
 *
 * Demonstrates zero-MOAB, zero-DAGMC C ABI usage: loads any .h5m or .amc file,
 * prints engine statistics, locates a starting volume, and traces a ray across
 * successive CAD surfaces.
 *
 * Compile & run (after building libaethermc via ./scripts/build_openmc.sh or CMake):
 *   gcc -O2 examples/05_hybrid_csg_and_c_api/embed_aethermc.c \
 *       -Iinclude -Lbuild/aethermc -Wl,-rpath,build/aethermc -laethermc -o embed_demo
 *   ./embed_demo bench_models/tokamak_blanket.h5m
 */

#include "aethermc/aethermc_c.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "Usage: %s <model.h5m|model.amc>\n", argv[0]);
    return 1;
  }

  AetherMCConfig cfg = aethermc_default_config();
  AetherMCEngine* eng = aethermc_create(&cfg);
  if (!eng || !aethermc_load_file(eng, argv[1], 1.0)) {
    fprintf(stderr, "Failed to load %s\n", argv[1]);
    aethermc_destroy(eng);
    return 1;
  }

  AetherMCStats st = aethermc_stats(eng);
  printf("Loaded '%s': %d volumes, %d surfaces, %d tris (%.2f MB, built in %.1f ms)\n",
         argv[1], st.num_volumes, st.num_surfaces, st.num_unique_tris,
         (double)st.memory_bytes / (1024.0 * 1024.0), st.build_time_total_ms);

  double pos[3] = {620.0, 0.0, 0.0};
  double dir[3] = {1.0, 0.0, 0.0};
  int32_t vol = aethermc_find_volume(eng, pos, dir);
  if (vol < 0) {
    pos[0] = pos[1] = pos[2] = 0.0;
    vol = aethermc_find_volume(eng, pos, dir);
  }
  printf("Start volume: %d (material='%s')\n", vol, aethermc_volume_material(eng, vol));

  int32_t excl_tri = -1;
  for (int step = 0; step < 4 && vol >= 0; ++step) {
    AetherMCRayHit hit = aethermc_ray_fire(eng, vol, pos, dir, INFINITY, excl_tri, 1);
    if (hit.surf_idx < 0) break;
    pos[0] += hit.dist * dir[0];
    pos[1] += hit.dist * dir[1];
    pos[2] += hit.dist * dir[2];
    const char* nxt_mat = (hit.next_vol_idx >= 0) ? aethermc_volume_material(eng, hit.next_vol_idx) : "none";
    printf("  step %d: d = %8.3f cm -> surf %2d -> next_vol %2d ('%s')\n",
           step + 1, hit.dist, hit.surf_idx, hit.next_vol_idx, nxt_mat);
    if (hit.next_vol_idx < 0 || aethermc_volume_is_graveyard(eng, hit.next_vol_idx)) break;
    vol = hit.next_vol_idx;
    excl_tri = hit.tri_id;
  }

  aethermc_destroy(eng);
  return 0;
}
