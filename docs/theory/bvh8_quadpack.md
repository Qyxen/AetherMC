# 3 · Watertight `QuadPack8` & Normal-Cone `NC-BVH8`

When CAD surfaces are genuinely freeform—such as twisted stellarator blankets, helical cooling channels, or B-spline shields—or when strict faceted parity mode is active (`AETHERMC_ANALYTIC=0`), every ray reaches AetherMC's general triangle kernel: **Shared-Diagonal `QuadPack8`** leaves indexed by an **8-Wide Conservative Normal-Cone `NC-BVH8`**.

![QuadPack8 Shared-Edge Antisymmetry and Two-Normal Cone Culling](../assets/theory/quadpack_ncbvh8.svg)

---

## Shared-Diagonal `QuadPack8` Leaf Compression

### Why Pair Triangles into Quads?
CAD surface meshes are full of quad strips split along interior diagonals. Storing every triangle independently duplicates vertices on shared diagonals and forces ray tracers to transform and intersect that diagonal edge twice.

At build time, AetherMC greedily pairs adjacent triangles $T_1 = (A, B, C)$ and $T_2 = (A, C, D)$ that lie on the **exact same topological surface and volume interface** into one 4-vertex quad $(A, B, C, D)$, packing **8 quads (up to 16 triangles)** into a single 64-byte-aligned FP64 Structure-of-Arrays packet (`QuadPack8`):

- **32% smaller memory footprint:** Packing 4 vertices per pair shrinks leaf size from `1,408 B` (two 8-triangle `TriPack8` leaves) to **`960 B`** per 16 triangles (`15 × 64 B` cache lines). Unpaired triangles simply set `tri_id2[lane] = -1` and share the same SIMD path.
- **Amortized shear & diagonal evaluation:** Vertices $A$ and $C$ are projected into ray coordinates **once**, and the shared-diagonal Plücker edge determinant $e_{AC}$ is evaluated **once** and negated ($-e_{AC}$) for $T_2$.

---

## Strictly Non-Contracted Watertight Edge Antisymmetry

Standard Möller–Trumbore ray–triangle intersection suffers from microscopic cracks along shared triangle edges because subtracting vertices in opposite orders ($B - A$ vs. $A - B$) or fusing multiply-adds (FMA) breaks exact floating-point symmetry. In Monte Carlo transport, a single leaked ray out of millions triggers a fatal lost-particle crash.

AetherMC implements Woop's watertight intersection algorithm in **full FP64** inside a translation unit compiled with strict IEEE-754 non-contraction (`-ffp-contract=off`):

1. **Major-axis permutation:** Choose dominant ray axis $k_z = \arg\max_a |u_a|$ (with $k_x, k_y$ picked cyclically to preserve positive coordinate parity) so dividing by $u_{k_z}$ is always well-conditioned ($|u_{k_z}| \ge 1/\sqrt{3}$).
2. **Coordinate shear:** Shift triangle vertices by the ray origin $\mathbf{p}_i = \mathbf{v}_i - \mathbf{r}_0$ and project onto the sheared 2D plane perpendicular to the ray:
   $$
   S_x = \frac{u_{k_x}}{u_{k_z}}, \qquad
   S_y = \frac{u_{k_y}}{u_{k_z}}, \qquad
   \hat{x}_i = p_{i,k_x} - S_x p_{i,k_z}, \qquad
   \hat{y}_i = p_{i,k_y} - S_y p_{i,k_z}.
   $$
3. **2D edge inclusion test:** Evaluate the three Plücker signed edge areas:
   $$
   U = \hat{x}_C \hat{y}_B - \hat{y}_C \hat{x}_B, \qquad
   V = \hat{x}_A \hat{y}_C - \hat{y}_A \hat{x}_C, \qquad
   W = \hat{x}_B \hat{y}_A - \hat{y}_B \hat{x}_A.
   $$

Because `(x_A * y_C) - (y_A * x_C)` executes without FMA contraction (`fp-contract=off`), IEEE-754 rounding is strictly antisymmetric under operand reversal:

$$
\operatorname{fl}(\hat{x}_A \hat{y}_C - \hat{y}_A \hat{x}_C) \equiv -\operatorname{fl}(\hat{x}_C \hat{y}_A - \hat{y}_C \hat{x}_A).
$$

Whenever a ray hits right on shared edge $(A \leftrightarrow C)$, one side sees $V \ge 0$ and the adjacent triangle sees $-V \le 0$—never dropping both. Across 60,000 adversarial rays aimed directly at vertices and edge midpoints on spherical meshes, AetherMC records **0 / 60,000 misses**.

---

## Conservative `NC-BVH8` with Two-Normal Cone Culling

### Conservative ±4 ULP FP32 Bounds
AetherMC collapses its build-time binary BVH into an **8-wide BVH (`BVH8Node`)** whose child axis-aligned bounding boxes (AABBs) are stored in FP32 so AVX2/AVX-512 tests **all 8 child boxes simultaneously**. To prevent FP32 truncation from clipping any FP64 triangle, every box bound is pushed outward by **4 ULPs** (`std::nextafter` toward $\mp\infty$), and the running hit distance `t_best_f` is conservatively rounded upward toward $+\infty$.

### Packing 8 Normal Cones Into Padding Bytes (0 Extra RAM)
Inspecting `BVH8Node`'s hardware alignment reveals 32 unused padding bytes before a 4-cache-line (`256 B`) boundary:

| Field | Elements | Size | Purpose |
| :--- | :---: | :---: | :--- |
| `min_x..max_z` | `8 × 6` `float` | `192 B` | Conservative $\pm 4$ ULP child AABBs |
| `child[8]` | `8 × int32` | `32 B` | Child node index or encoded `QuadPack8` leaf |
| `cn_x, cn_y, cn_z, cn_thresh` | `8 × 4` `int8` | **`32 B`** | **Quantized 8-bit normal cones (0 extra bytes!)** |

Total size is an exact **`256 B` (`4 × 64 B` cache lines)**.

### Corrected Two-Normal Cone Culling Theorem
When firing an exiting ray from inside a closed CAD volume (`ray_orientation == +1`), a ray $\mathbf{u}$ can only validly exit through a triangle $t$ if $\mathbf{u}$ points outward across that triangle: $\mathbf{n}_t \cdot \mathbf{u} > 0$.

For each child subtree $k$, `collapse_to_bvh8` constructs a certified normal cone bounding **every individual triangle normal in the subtree—including *both* `normal` ($T_1$) and `normal2` ($T_2$) of every paired quad**:

1. **Quantized cone axis:** Sum both `normal` and `normal2` across all leaf spans in child $k$, normalize, quantize $\mathbf{q}_k = \operatorname{round}(120\,\bar{\mathbf{n}}_k) \in [-120, 120]^3$, and verify $\|\mathbf{q}_k\|_2 \ge 10$.
2. **Exact two-normal cone half-angle:** Compute the minimum cosine against the *actual quantized unit axis* $\hat{\mathbf{q}}_k = \mathbf{q}_k / \|\mathbf{q}_k\|_2$ over **all** constituent triangle normals ($T_1$ and $T_2$):
   $$
   \cos\theta_k = \min_{t \in k} \big(\mathbf{n}_t \cdot \hat{\mathbf{q}}_k\big), \qquad \sin\theta_k = \sqrt{\max(0, 1 - \cos^2\theta_k)}.
   $$
   *(Why both quad normals? Using only a quad's average normal underestimates $\theta_k$ on curved meshes like spheres and tori, which can accidentally cull grazing exiting rays across folded diagonals.)*
3. **Conservative threshold & sentinel:** Require $\cos\theta_k > 0.02$ (cone strictly narrower than a hemisphere), apply a `-2.5` conservative quantization margin ($\approx -1.2^\circ$), and store:
   $$
   \text{cn\_thresh}[k] = \left\lfloor -\|\mathbf{q}_k\|_2 \sin\theta_k - 2.5 \right\rfloor \in [-127, 127],
   $$
   setting `-128` to disable culling whenever a subtree contains back-facing or nearly opposite normals.

At runtime, all 8 quantized dot products $\mathbf{q}_k \cdot \mathbf{u}$ are evaluated in AVX2 integer arithmetic: if $\mathbf{q}_k \cdot \mathbf{u} < \text{cn\_thresh}[k]$, then $\mathbf{n}_t \cdot \mathbf{u} \le 0$ for *every* triangle in child $k$, so the entire back-facing subtree is **safely pruned** before touching its boxes or leaves. On curved shells such as tokamak first walls and annular ducts, this skips 20%–40% of leaf tests with zero extra memory footprint.
