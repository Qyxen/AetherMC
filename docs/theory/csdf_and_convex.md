# 1 · Collision-First Short-Circuiting (CSDF) & Convex Polytopes

## Why Standard Monte Carlo Wastes Geometric Work

In neutral-particle transport, each flight step requires two distances from the particle's current position $\mathbf{r}_0 \in V$ and unit direction $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$):

1. **The physical collision distance** $d_{\text{coll}} = -\dfrac{\ln \xi}{\Sigma_t(E, T)}$, where $\xi \sim \mathcal{U}(0, 1)$ and $\Sigma_t$ is the macroscopic total cross section.
2. **The distance to the cell boundary** $d_{\text{geom}}$ along $\mathbf{u}$.

If $d_{\text{coll}} < d_{\text{geom}}$, the neutron collides inside its current volume after traveling $d_{\text{coll}}$, and the exact boundary distance $d_{\text{geom}}$, surface ID, and triangle ID are **never used**. In optically thick regions—such as water moderators, steel shields, breeding blankets, and PWR fuel pins—**40% to 85% of all steps** terminate in collisions before reaching any surface, yet conventional CAD tracers still traverse their full triangle tree with $t_{\max} = \infty$.

AetherMC reverses this order inside OpenMC (`Particle::event_advance`): it evaluates $d_{\text{coll}}$ and any time-cutoff limit $d_{\text{cut}}$ **first**, then supplies a tight search ceiling $t_{\max}$ to the geometry query:

$$
d_{\text{limit}} = \min(d_{\text{coll}},\, d_{\text{cut}}), \qquad
t_{\max} = d_{\text{limit}}(1 + 10^{-12}) + \varepsilon_{\text{coinc}}.
$$

Whenever $t_{\max} < \infty$, two exact optimizations become possible: **complete short-circuiting** (Tier 1) and **early BVH distance pruning** whenever a ray actually nears a wall.

![Conservative Short-Circuit Theorem and Convex Polytope Exit Solver](../assets/theory/csdf_short_circuit.svg)

---

## Tier 1 · The Zero-`sqrt` Safe-Ball Theorem

### Geometric Intuition
Suppose we already know a point $\mathbf{c}$ inside volume $V$ and a guaranteed lower bound $D_{\text{safe}}$ on the straight-line distance from $\mathbf{c}$ to the nearest boundary wall $\partial V$. That defines an empty safety sphere of radius $D_{\text{safe}}$ centered at $\mathbf{c}$ containing no boundary surfaces anywhere inside it.

Now place the particle at $\mathbf{r}_0$ inside that sphere. Because $\mathbf{r}_0$ is already at distance $\|\mathbf{r}_0 - \mathbf{c}\|_2$ from $\mathbf{c}$, its worst-case clearance to the edge of the safety sphere is $D_{\text{safe}} - \|\mathbf{r}_0 - \mathbf{c}\|_2$. If the particle's maximum travel distance $t_{\max}$ is strictly smaller than that remaining clearance, **no direction $\mathbf{u}$ can reach the boundary**:

$$
\|\mathbf{r}_0 - \mathbf{c}\|_2 + t_{\max} < D_{\text{safe}}
\quad \Longleftrightarrow \quad
\text{no hit on } \partial V \text{ in } [0, t_{\max}].
$$

For example, in a water moderator ($\lambda = 2.5\text{ cm}$) sitting $12\text{ cm}$ away from any wall ($D_{\text{safe}} = 12\text{ cm}$, $\|\mathbf{r}_0 - \mathbf{c}\|_2 = 1\text{ cm}$), any collision step $t_{\max} < 11\text{ cm}$ skips triangle ray tracing altogether.

### Formal Statement & Proof

!!! abstract "Theorem (Zero-`sqrt` Conservative Short-Circuit)"
    Let $\mathbf{c} \in \mathbb{R}^3$ have certified minimum distance $0 < D_{\text{safe}} \le \min_{\mathbf{x} \in \partial V} \|\mathbf{c} - \mathbf{x}\|_2$ to the volume boundary $\partial V$. If $t_{\max} < D_{\text{safe}}$ and

    $$
    \|\mathbf{r}_0 - \mathbf{c}\|_2^2 < (D_{\text{safe}} - t_{\max})^2,
    $$

    then the flight segment $\{\mathbf{r}_0 + t\mathbf{u} : 0 \le t \le t_{\max}\}$ is strictly disjoint from $\partial V$ for every unit direction $\mathbf{u}$.

**Proof.** Because $D_{\text{safe}} - t_{\max} > 0$, taking the positive square root gives $\|\mathbf{r}_0 - \mathbf{c}\|_2 + t_{\max} < D_{\text{safe}}$. For any point $\mathbf{p}(t) = \mathbf{r}_0 + t\mathbf{u}$ with $0 \le t \le t_{\max}$ and any boundary point $\mathbf{x} \in \partial V$, applying the reverse triangle inequality around $\mathbf{c}$ yields:

$$
\|\mathbf{p}(t) - \mathbf{x}\|_2
\ge \|\mathbf{c} - \mathbf{x}\|_2 - \|\mathbf{p}(t) - \mathbf{c}\|_2
\ge D_{\text{safe}} - \big(\|\mathbf{r}_0 - \mathbf{c}\|_2 + t\big)
\ge D_{\text{safe}} - \big(\|\mathbf{r}_0 - \mathbf{c}\|_2 + t_{\max}\big) > 0.
$$

Thus no point along $[0, t_{\max}]$ can lie on $\partial V$. Returning `short_circuited = true` is mathematically exact. $\blacksquare$

### Bit-Exact Floating-Point Safety
AetherMC takes two safeguards so floating-point roundoff can never turn a near-wall step into a false short-circuit:

1. **Zero `sqrt()` on the hot path:** Comparing squared distances ($\Delta x^2 + \Delta y^2 + \Delta z^2 < (D_{\text{safe}} - t_{\max})^2$) costs a few fused multiply-adds (**~3 ns**) with zero transcendental instructions.
2. **Downward rounding during quantization:** When storing an FP64 closest-point distance $d$ minus safety margin $\varepsilon$ into a 32-bit `float` voxel, AetherMC rounds strictly toward zero via `std::nextafter(static_cast<float>(d), 0.0f)`, guaranteeing $D_{\text{safe}}^{\text{f32}} \le D_{\text{safe}}^{\text{f64}}$ everywhere.

---

## Two-Level Safe-Distance Hierarchy

AetherMC evaluates two complementary conservative bounds in order inside `Engine::can_short_circuit`:

| Level | Coverage | Memory Cost | Exact Test |
| :--- | :--- | :---: | :--- |
| **1a · Inscribed Safe Sphere** | Volume centroid $\mathbf{c}_V$ when $R_{\text{in}} > 0.05\,L_{\text{diag}}$ | Zero extra (`VolumeData`) | $\|\mathbf{r}_0 - \mathbf{c}_V\|_2^2 < (R_{\text{in}} - t_{\max})^2$ |
| **1b · Inscribed Safe Z-Cylinder** | Elongated vertical pins, rods, and channels ($R_{\text{cyl}} > 0.02\,\min(\Delta x, \Delta y)$) | Zero extra (`VolumeData`) | $r_z - z_{\min} > t_{\max}$, $z_{\max} - r_z > t_{\max}$, $(r_x - c_x)^2 + (r_y - c_y)^2 < (R_{\text{cyl}} - t_{\max})^2$ |
| **1c · Anisotropic $64^3$ CSDF Grid** | Arbitrary non-convex volumes (blankets, coolants, stellarators) | $8\text{ B} \times n_x n_y n_z$ ($\approx 2\text{ MB}$ at $64^3$) | Direct $O(1)$ voxel index from $\mathbf{r}_0$; checks voxel center $\mathbf{c}_{ijk}$ and stored `safe_dist` |

### Why Per-Volume CSDF Gating Matters
In thin structures—such as millimeter-thick fuel cladding or a first-wall armor layer—the safe radius $D_{\text{safe}}$ is much smaller than a neutron mean free path, so $t_{\max} < D_{\text{safe}}$ rarely triggers.

At build time (`Engine::build_csdf_grid`), AetherMC counts how many grid voxels lie strictly inside each volume (`safe_dist > half_voxel_diag`) and enables CSDF lookup (`VolumeData::use_csdf`) **only when at least 64 interior voxels exist** and the volume is not already a simple single-primitive analytic shape (sphere or closed cylinder). Thin shells skip the grid check cleanly rather than wasting L1 cache bandwidth.

---

## Tier 2 · Convex Polytope Solver (`PlanePack8`)

Before turning to a triangle BVH, AetherMC checks whether a non-analytic, non-graveyard volume with at most 48 unique faces (`Config::max_convex_planes`) is a **strictly convex polytope**—common for boxes, hexagonal reactor cans, detector blocks, and shield slabs.

### Automatic Convexity Certification (`Engine::try_build_convex`)
A volume is promoted to `VolumeAccelType::CONVEX_PLANES` only if all four checks pass:

1. **Plane extraction & merging:** Outward face normals $\mathbf{n}_i$ and plane offsets $d_i = \mathbf{n}_i \cdot \mathbf{v}$ are deduplicated whenever $\mathbf{n}_i \cdot \mathbf{n}_j > 1 - 10^{-10}$, $|d_i - d_j| \le 10^{-10} L_{\text{diag}}$, and both facets belong to the same topological surface and adjacent volume.
2. **Minimum polyhedron & positive volume:** At least 4 unique planes exist and the signed mesh volume is strictly positive.
3. **Global vertex half-space check:** Every vertex $\mathbf{v}_k$ of the volume lies on the interior side of every unique plane $i$: $\mathbf{n}_i \cdot \mathbf{v}_k - d_i \le 10^{-9} L_{\text{diag}}$.

### Division-Free AVX-512 Exit Formula
A convex polytope is simply the intersection of $M$ closed half-spaces:

$$
V = \bigcap_{i=1}^{M} \big\{\mathbf{x} \in \mathbb{R}^3 : \mathbf{n}_i \cdot \mathbf{x} \le d_i\big\}.
$$

For an interior particle starting at $\mathbf{r}_0$ and moving along $\mathbf{u}$:

- Any plane with $\mathbf{n}_i \cdot \mathbf{u} \le 0$ points **away from or parallel to** the ray, so it can be ignored immediately.
- Across all forward-facing planes ($\mathbf{n}_i \cdot \mathbf{u} > 0$), the boundary exit is the **minimum positive plane intersection distance**:

$$
t_{\text{exit}} = \min_{\substack{1 \le i \le M \\ \mathbf{n}_i \cdot \mathbf{u} > 0}} \frac{d_i - \mathbf{n}_i \cdot \mathbf{r}_0}{\mathbf{n}_i \cdot \mathbf{u}}.
$$

No triangle barycentric coordinates, edge tests, or tree traversals are needed (right panel of the figure above). Packing 8 planes per cache-aligned `PlanePack8` struct lets AVX-512 test 8 faces simultaneously (`numer_i < t_best * denom_i` screens out non-winning planes before dividing), achieving **~12 ns** latency.

!!! info "Boundary Roundoff Fallback"
    If a grazing particle starts slightly outside a plane numerically ($\mathbf{n}_i \cdot \mathbf{r}_0 - d_i > 10^{-10} L_{\text{diag}}$), `ray_fire_convex` triggers `needs_fallback` and seamlessly delegates that single query to the watertight `QuadPack8 + NC-BVH8` triangle path, preserving exact edge/surface tracking.
