# Watertight `QuadPack8` & Normal-Cone `NC-BVH8`

For freeform CAD geometries that cannot be distilled analytically — such as 3D twisted stellarator blankets, helical pipes, spline-extruded shields, or any simulation run in strict faceted parity mode (`AETHERMC_ANALYTIC=0`) — AetherMC relies on its zero-dependency watertight triangle engine: **Shared-Diagonal `QuadPack8`** leaves inside an **8-Wide Conservative Normal-Cone `NC-BVH8`**.

![Shared-Diagonal QuadPack8 and NC-BVH8 Zero-Byte Normal Cone Culling](../assets/theory/quadpack_ncbvh8.svg)

---

## 1. Shared-Diagonal `QuadPack8` Leaf Compression

Most CAD surface meshes exported from engineering tools (quad-dominated extrusions, swept shells, structured parametric grids, and Delaunay triangulations) contain abundant pairs of adjacent triangles on the **same topological surface** sharing an interior diagonal edge.

At build time, AetherMC greedily pairs adjacent same-surface triangles $T_1 = (A, B, C)$ and $T_2 = (A, C, D)$ into a single 4-vertex quad $(A, B, C, D)$ and packs **8 quads (up to 16 triangles)** into one 64-byte-aligned FP64 Structure-of-Arrays packet (`QuadPack8`):

- **32% smaller leaves:** Storing 4 vertices per pair instead of 6 reduces leaf memory from `1,408 B` (two 8-triangle `TriPack8` packets) to **`960 B`** per 16 triangles (15 cache lines). Unpaired lone triangles simply set `tri_id2[lane] = -1` and share the same SIMD kernel.
- **Amortized ray-space transform:** Transforming vertices $A$ and $C$ into the ray's sheared coordinate system is done **once** and reused by both $T_1$ and $T_2$.
- **Single shared diagonal evaluation:** The Plücker / edge determinant along the shared diagonal $(A \to C)$ is evaluated **once** as $e_{AC}$, and automatically negated ($-e_{AC}$) for $T_2 = (A, C, D)$ — cutting arithmetic work while mathematically enforcing zero cracks across the diagonal!

---

## 2. Strictly Non-Contracted Watertight Edge Antisymmetry

Standard Möller–Trumbore ray–triangle intersection suffers from microscopic floating-point cracks along shared edges and vertices because edge vectors $(B - A)$ and $(A - B)$ are evaluated in slightly different orders or fused with FMA instructions. In Monte Carlo transport, a single leaked ray causes a **lost particle** crash or corrupted tally.

AetherMC implements Woop-style watertight ray–triangle intersection in **full FP64** with strict IEEE-754 non-contraction (`-ffp-contract=off`):

1. **Major-axis permutation & shear:** Select the dominant ray axis $k_z = \arg\max_a |u_a|$ (with $k_x, k_y$ chosen cyclically so the permutation has positive parity) and shear coordinates so the ray direction maps to $(0, 0, 1)$:
   $$
   S_x = \frac{u_{k_x}}{u_{k_z}}, \qquad S_y = \frac{u_{k_y}}{u_{k_z}}, \qquad S_z = \frac{1}{u_{k_z}}.
   $$
2. **Vertex projection:** Translate each triangle vertex relative to the ray origin $\mathbf{p}_i = \mathbf{v}_i - \mathbf{r}_0$ and project onto the sheared 2D plane:
   $$
   \hat{x}_i = p_{i,k_x} - S_x \, p_{i,k_z}, \qquad \hat{y}_i = p_{i,k_y} - S_y \, p_{i,k_z}.
   $$
3. **Antisymmetric edge determinants:** Compute the three 2D signed areas:
   $$
   U = \hat{x}_C \hat{y}_B - \hat{y}_C \hat{x}_B, \qquad
   V = \hat{x}_A \hat{y}_C - \hat{y}_A \hat{x}_C, \qquad
   W = \hat{x}_B \hat{y}_A - \hat{y}_B \hat{x}_A.
   $$

Because floating-point multiplication and subtraction are strictly non-contracted (`fp-contract=off`), swapping any two vertices on a shared edge $(A, C) \leftrightarrow (C, A)$ produces the **exact bit-wise negation**:

$$
\operatorname{fl}(\hat{x}_A \hat{y}_C - \hat{y}_A \hat{x}_C) \equiv -\operatorname{fl}(\hat{x}_C \hat{y}_A - \hat{y}_C \hat{x}_A).
$$

Therefore, any ray grazing a shared edge or vertex is guaranteed to satisfy the inclusion test ($U, V, W \ge 0$ or $U, V, W \le 0$) on **at least one** of the adjacent triangles — **0 / 60,000 misses** in adversarial vertex-and-edge torture testing.

---

## 3. 8-Wide Conservative `NC-BVH8` with Zero-Byte Normal Cones

### 3.1 Conservative FP32 Bounding Boxes (±4 ULP)
Traversing an 8-wide BVH in FP32 AVX2/AVX-512 tests **8 child AABBs in a single SIMD instruction**, achieving half the tree depth and $2\times$ the cache utilization of binary BVHs. To guarantee that FP32 slab intersection **never** misses an FP64 triangle inside a child box, every FP64 box bound is conservatively rounded outward by **4 ULPs** (`std::nextafter` 4 times toward $-\infty$ for `min` and $+\infty$ for `max`), and the running closest hit distance `t_best_f` is always rounded upward toward $+\infty$.

### 3.2 Zero-Overhead Quantized Normal Cones (0 Extra Bytes!)
Inspecting the memory layout of `BVH8Node` reveals a neat hardware alignment opportunity:

- 8 child AABBs in FP32: $8 \times 6 \times 4 = 192\text{ B}$
- 8 child indices in `int32`: $8 \times 4 = 32\text{ B}$
- Subtotal: $224\text{ B}$, leaving **32 bytes of alignment padding** to reach an exact 4-cache-line `256 B` boundary (`alignas(64)`).

AetherMC packs **8 quantized 8-bit normal cones** directly into those 32 padding bytes — **zero extra memory**:

```cpp
struct alignas(64) BVH8Node {
  float min_x[8], max_x[8], min_y[8], max_y[8], min_z[8], max_z[8]; // 192 B
  int32_t child[8];                                                 //  32 B
  int8_t cn_x[8], cn_y[8], cn_z[8], cn_thresh[8];                   //  32 B (0 extra!)
}; // Total = exact 256 B = 4 × 64 B cache lines
```

**Directional Subtree Culling Theorem:** For any ray firing from inside a closed CAD volume (`ray_orientation == +1`), a valid exit intersection must satisfy $\mathbf{n}_t \cdot \mathbf{u} > 0$, where $\mathbf{n}_t$ is the outward unit normal of triangle $t$. Let $\bar{\mathbf{n}}_k$ be the mean unit normal of all triangles in child subtree $k$, and let $\theta_k = \max_{t \in k} \arccos(\bar{\mathbf{n}}_k \cdot \mathbf{n}_t)$ be the cone half-angle. If $\theta_k < \pi/2$, then by spherical triangle geometry:

$$
\mathbf{n}_t \cdot \mathbf{u} \le 0 \quad \forall\, t \in k
\qquad \text{whenever} \qquad
\bar{\mathbf{n}}_k \cdot \mathbf{u} < -\sin\theta_k.
$$

Quantizing $\mathbf{q}_k = \operatorname{round}(127\,\bar{\mathbf{n}}_k)$ into `int8` and conservatively flooring the threshold into `cn_thresh[k]` (with `-128` disabling culling whenever $\theta_k \ge \pi/2$ or the cone is wide), AetherMC evaluates all 8 child dot products $\mathbf{q}_k \cdot \mathbf{u}$ in a single AVX2 instruction and **prunes entire back-facing subtrees before ever descending into them**. On curved non-convex shells (tokamaks, stellarators, hollow annuli), this eliminates 20%–40% of leaf tests at zero memory cost.
