# 4 · Unstructured Tetrahedral Tracking (`AetherMesh`)

Neutronics design often tallies 3D flux, nuclear heating, or tritium breeding over hundreds of thousands of unstructured tetrahedra (for instance, **544,543 tetrahedra** across a $180^\circ$ fusion blanket).

Standard unstructured-mesh tally engines (MOAB `UnstructuredMesh` and libMesh) traverse pointer-heavy entity adjacency graphs and OBBTrees, taking tens of seconds to initialize and slowing down Monte Carlo stepping by an order of magnitude. **AetherMesh** achieves up to **37.1× higher throughput than MOAB** (**2.1× faster than XDG 0.14.1**) with a flat, Morton-ordered, cache-aligned tetrahedral engine.

![AetherMesh 30-Bit Morton Z-Order and Branchless 4-Plane Stepping](../assets/theory/aethermesh_stepping.svg)

---

## Memory Engineering: 30-Bit Morton Order & Hot/Cold Split

In a tetrahedral mesh walk, exiting face $f^*$ of tetrahedron $m$ immediately transitions into its adjacent face neighbor $\text{nbr}[f^*]$. When raw mesh files store elements in arbitrary generator order, every hop between neighboring tetrahedra triggers an L2/L3 cache miss.

At load time, `TetMesh::build` eliminates pointer chasing in three steps:

1. **Positive orientation & precomputed face planes:** Each tetrahedron's 4 vertex indices are checked for positive signed volume (swapping two vertices if inverted). All 4 outward unit face normals $\mathbf{n}_f$ and plane offsets $d_f = \mathbf{n}_f \cdot \mathbf{p}_f$ are precomputed once in FP64.
2. **30-bit 3D Morton Z-order permutation:** Each element centroid is mapped into $[0, 1]^3$, quantized to 10 bits per axis ($0 \dots 1023$), and bit-interleaved into a 30-bit Z-order code:
   $$
   M(x, y, z) = \operatorname{expand}_{10}(x) \ll 2 \;\Big|\; \operatorname{expand}_{10}(y) \ll 1 \;\Big|\; \operatorname{expand}_{10}(z).
   $$
   Sorting the stepping arrays by $M$ ensures that neighboring tetrahedra sit close together in physical RAM so consecutive face crossings hit warm L1/L2 cache lines.
3. **Hot/Cold memory split with invariant tally IDs:**

| Array | Size / Tet | Alignment & Access | Contents |
| :--- | :---: | :--- | :--- |
| **`TetPlanes`** *(Hot)* | **`128 B`** (2 lines) | `alignas(64)`, read on every step | `double nx[4], ny[4], nz[4], d[4]` |
| **`TetTopo`** *(Hot)* | **`20 B`** | Read only at face exit | `int32 nbr[4]` (Morton neighbor or `-1`) + **`orig_id`** (preserves caller's exact bin ID!) |
| **`TetGeom`** *(Cold)* | Cold | **Never touched in transport** | Vertex indices `v[4]`, element volume, AABB (used for init & direct C++ `.vtk` export) |

Storing `orig_id` inside `TetTopo` lets `AetherMesh` freely reorder hot memory for CPU locality while reporting 100% unchanged element indices to OpenMC tallies.

---

## Branchless AVX2 4-Plane Exit Stepping & L1 Prefetching

Because every tetrahedron is a **4-plane convex simplex**, a ray $\mathbf{r}(t) = \mathbf{r}_0 + t\mathbf{u}$ starting inside element $m$ exits through the unique outward-facing plane ($\mathbf{n}_f \cdot \mathbf{u} > 0$) with smallest positive distance:

$$
t_{\text{exit}} = \min_{\substack{f \in \{0,1,2,3\} \\ \mathbf{n}_f \cdot \mathbf{u} > 0}} \frac{d_f - \mathbf{n}_f \cdot \mathbf{r}_0}{\mathbf{n}_f \cdot \mathbf{u}},
\qquad
f^* = \arg\min_{\substack{f \in \{0,1,2,3\} \\ \mathbf{n}_f \cdot \mathbf{u} > 0}} t_f.
$$

Inside the hot stepping loop:

- **One AVX2 FP64 pass:** The 4 numerators $d_f - \mathbf{n}_f \cdot \mathbf{r}_0$ and 4 denominators $\mathbf{n}_f \cdot \mathbf{u}$ load directly from `TetPlanes` into 256-bit `ymm` registers and evaluate all 4 faces without branching.
- **$O(1)$ neighbor jump + software prefetching:** Immediately upon resolving exit face $f^*$, AetherMesh reads `nxt = topo_[m].nbr[f*]`. When `nxt >= 0`, it issues `_mm_prefetch(&planes_[nxt], _MM_HINT_T0)` and `_mm_prefetch(&planes_[nxt] + 64, _MM_HINT_T0)` to stream the next tetrahedron's 2 cache lines into L1 *while* appending `(topo_[m].orig_id, seg_len)` to the track buffer.
- **Zero-copy OpenMC integration:** `aethermc_tetmesh_track_segments_norm` writes normalized chord fractions `(orig_id, seg_len / L)` straight into OpenMC's pre-allocated tally buffers with zero heap allocations.

---

## Start-Element Hint Cache & Non-Convex Cavity Re-Entry

### Thread-Local Start Hint (`ThreadTetHint`)
Sequential particle segments in Monte Carlo begin at the exact endpoint of the preceding step (or scatter point inside the same/neighboring element). Each thread keeps `(mesh_uid, last_morton_tet)`:

1. Test `tl_hint.tet` with a single 4-plane containment check ($\mathbf{n}_f \cdot \mathbf{r}_0 \le d_f + \varepsilon$).
2. If missed, test its 4 immediate face neighbors `topo_[h].nbr[0..3]`.
3. Only if all 5 $O(1)$ checks miss does `find_element` fall back to the compact 8-wide element `TetBVH8Node` tree.

### Watertight Exterior Boundary BVH8
Fusion reactor blankets surround hollow vacuum chambers (plasma cavities), making the tetrahedral domain **non-convex**: a straight neutron track can exit the inboard blanket (`nbr[f*] == -1`), cross empty space, and **re-enter** the outboard blanket with remaining flight length $t < L$.

AetherMesh indexes **only the exterior boundary faces** (`nbr[f] == -1`, typically $< 3\%$ of all element faces) into a compact watertight boundary `TetBVH8Node` + `BndTriPack8` accelerator:

- When a segment starts outside the mesh or hits an exterior boundary face before covering $L$, AetherMesh fires a bounded ray against the exterior boundary `BVH8` to locate the exact entry/re-entry tetrahedron and immediately resumes 4-plane walking.
- Verified on a **544,543-tetrahedron** tokamak breeding blanket over 10 million histories, this conserves exact straight-line track length ($\sum \ell_k = \|\mathbf{r}_1 - \mathbf{r}_0\|_2$) to **`0.00006%`** (~1,000× tighter than XDG `0.0594%`) with a per-tetrahedron flux Pearson correlation of **$r = 0.999999999832$** against MOAB.
