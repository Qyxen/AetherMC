# Unstructured Tetrahedral Mesh Tracking (`AetherMesh`)

Scoring high-resolution 3D neutron flux, tritium production, or nuclear heating in complex fusion and fission components requires tallying track lengths over **hundreds of thousands of unstructured tetrahedra** (e.g., 544,543 tetrahedra in a tokamak breeding blanket).

Conventional unstructured mesh tally backends (MOAB `UnstructuredMesh` and libMesh) traverse heavyweight entity-database graphs or build pointer-chasing OBBTrees, taking tens of seconds to initialize and throttling OpenMC transport by $10\times\text{--}37\times$. **AetherMesh** eliminates MOAB and libMesh completely with a cache-engineered, SIMD-vectorized tetrahedral stepping engine.

![AetherMesh 30-Bit Morton Z-Order Layout and AVX2 4-Plane Stepping](../assets/theory/aethermesh_stepping.svg)

---

## 1. 30-Bit Morton Z-Order Locality & Hot/Cold Decomposition

When a neutron crosses a tetrahedral mesh, it walks from one tetrahedron to an immediately adjacent face neighbor. In raw CAD/mesher output (`.h5m` or `.vtk`), spatially adjacent tetrahedra are often scattered randomly across memory, causing an L2/L3 cache miss on nearly every face crossing.

At build time, `AetherMesh` transforms the mesh in three steps:

1. **Positive orientation & precomputed face planes:** Every tetrahedron's 4 vertices $(v_0, v_1, v_2, v_3)$ are verified for positive signed volume (swapping two vertices if inverted). Its 4 outward unit face normals $\mathbf{n}_f$ and plane offsets $d_f = \mathbf{n}_f \cdot \mathbf{p}_f$ are precomputed once in FP64.
2. **30-bit 3D Morton Z-order permutation:** Each tetrahedron's centroid is normalized to $[0, 1]^3$, quantized to 10 bits per axis ($0 \dots 1023$), and bit-interleaved into a 30-bit Morton code:
   $$
   M(x, y, z) = \operatorname{expand}_{10}(x) \ll 2 \;\Big|\; \operatorname{expand}_{10}(y) \ll 1 \;\Big|\; \operatorname{expand}_{10}(z).
   $$
   Sorting the hot stepping arrays by $M$ maps spatially neighboring tetrahedra to contiguous memory addresses, keeping consecutive face hops inside L1/L2 cache.
3. **Hot/Cold memory split with invariant external bin IDs:**
   - **Hot `TetPlanes` (`128 B` = exact 2 cache lines, `alignas(64)`):** `double nx[4], ny[4], nz[4], d[4]` — the *only* geometry read during stepping.
   - **Hot `TetTopo` (`20 B`):** `int32_t nbr[4]` (Morton indices of the 4 face neighbors, or `-1` on exterior boundaries) plus `int32_t orig_id` (the user's original 0-based element ID, guaranteeing **100% invariant OpenMC tally bin indexing**!).
   - **Cold `TetGeom`:** vertex indices `v[4]`, element volume, and AABB — **never touched during transport**, used only during initialization and native `.vtk` export.

---

## 2. Branchless AVX2 4-Plane Exit Stepping & Prefetching

Because every tetrahedron is a **4-plane convex simplex**, a ray $\mathbf{r}(t) = \mathbf{r}_0 + t\mathbf{u}$ currently inside tetrahedron $m$ exits through the unique face $f^* \in \{0, 1, 2, 3\}$ with minimum positive plane distance:

$$
t_{\text{exit}} = \min_{\substack{f \in \{0,1,2,3\} \\ \mathbf{n}_f \cdot \mathbf{u} > 0}} \frac{d_f - \mathbf{n}_f \cdot \mathbf{r}_0}{\mathbf{n}_f \cdot \mathbf{u}},
\qquad
f^* = \arg\min_{\substack{f \in \{0,1,2,3\} \\ \mathbf{n}_f \cdot \mathbf{u} > 0}} t_f.
$$

### Hardware-Co-Designed Inner Loop
- **One 4-wide AVX2 FP64 pass:** All four numerators $d_f - \mathbf{n}_f \cdot \mathbf{r}_0$ and four denominators $\mathbf{n}_f \cdot \mathbf{u}$ live in contiguous 256-bit `ymm` registers (`TetPlanes`), computing all 4 face distances simultaneously with zero branching.
- **$O(1)$ face-neighbor hop:** Once $f^*$ is found, the next tetrahedron is an immediate array lookup `nxt = topo_[m].nbr[f*]`, requiring **zero tree traversal**.
- **Software L1 prefetching:** Immediately after identifying `nxt >= 0`, AetherMesh issues `_mm_prefetch(&planes_[nxt], _MM_HINT_T0)` and `_mm_prefetch(&planes_[nxt] + 64, _MM_HINT_T0)` to pull both cache lines of the next tetrahedron into L1 cache *while* recording `(topo_[m].orig_id, seg_len)` into the caller's output buffer.
- **Zero-copy OpenMC bridge:** `aethermc_tetmesh_track_segments_norm` writes `(orig_id, seg_len / L)` directly into OpenMC's pre-allocated tally scratch vectors with zero intermediate heap allocations.

---

## 3. Thread-Local Hint Cache & Non-Convex Cavity Re-Entry

### 3.1 $O(1)$ Thread-Local Start-Element Hint Cache
In Monte Carlo transport, a particle's next flight segment starts at the **exact endpoint** of its previous flight segment. AetherMesh maintains a lock-free `thread_local` hint (`ThreadTetHint`) storing `(mesh_uid, last_morton_tet)`. When `find_element(r0, dir)` is called:

1. Check `tl_hint.tet` via a single 4-plane AVX2 containment test ($\mathbf{n}_f \cdot \mathbf{r}_0 \le d_f + \varepsilon$).
2. If not inside, check its 4 immediate face neighbors `topo_[h].nbr[0..3]` in $O(1)$.
3. Only if all 5 checks miss (e.g., new source particle or after crossing a void cavity) does AetherMesh descend its compact 8-wide element `TetBVH8`.

### 3.2 Watertight Exterior Boundary BVH8 for Non-Convex Meshes
Fusion reactor meshes (such as toroidal tokamak blankets surrounding a hollow plasma chamber) are deeply **non-convex**: a single straight neutron track can exit the inboard blanket (`nbr[f*] == -1`), fly across the empty plasma cavity, and **re-enter** the outboard blanket.

AetherMesh indexes *only* the exterior boundary faces (those with `nbr[f] == -1`, typically $< 3\%$ of all faces) into a compact watertight `BndTriPack8` BVH8:

- When a segment starts outside the mesh, or exits through a boundary face with remaining flight length $t < L$, AetherMesh fires a single bounded ray against the exterior boundary BVH8 to find the exact entry/re-entry tetrahedron `m_entry` and resumes 4-plane walking immediately.
- Across **10,000,000 histories** on a **544,543-tetrahedron** 180° tokamak blanket, this achieves a per-element flux Pearson correlation of **$r = 0.999999999832$** against MOAB, a track-length conservation error of **`0.00006%`** (~1,000× tighter than XDG `0.0594%`), and up to **37.1×** faster track-length tallying than MOAB (**2.1×** faster than XDG 0.14.1).
