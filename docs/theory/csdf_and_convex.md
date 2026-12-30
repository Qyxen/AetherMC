# Collision-First Short-Circuiting (CSDF) & Convex Polytopes

## 1. Physics–Geometry Co-Design

In standard Monte Carlo transport loops, the solver computes the full distance to the nearest geometric boundary $d_{\text{geom}}$ **first** (tracing an unbounded ray with $t_{\max} = \infty$) and only **afterward** samples the distance to the next nuclear collision:

$$
d_{\text{coll}} = -\frac{\ln \xi}{\Sigma_t(E, T)}, \qquad \xi \sim \mathcal{U}(0, 1).
$$

Whenever $d_{\text{coll}} < d_{\text{geom}}$, the particle collides strictly inside its current volume and the exact value of $d_{\text{geom}}$ — along with the hit surface and triangle ID — is **discarded**. In optically thick media (fusion breeding blankets, steel shields, PWR fuel pins, water moderators), this accounts for **40%–85%** of all particle steps.

AetherMC reverses the order in OpenMC's transport loop (`Particle::event_advance`):

1. Sample $d_{\text{coll}}$ and evaluate any time-cutoff distance $d_{\text{cut}}$ **first**.
2. Pass a tight upper bound to the geometry engine:

$$
t_{\max} = d_{\text{limit}}(1 + 10^{-12}) + \varepsilon_{\text{coinc}}, \qquad d_{\text{limit}} = \min(d_{\text{coll}},\, d_{\text{cut}}).
$$

This unlocks two exact optimizations simultaneously: **~3 ns conservative short-circuiting** (bypassing ray tracing completely) and **early BVH distance pruning** whenever ray tracing is still required.

![Exact CSDF Collision Short-Circuit Theorem and Convex Polytope Fast Path](../assets/theory/csdf_short_circuit.svg)

---

## 2. Exact Conservative Short-Circuit Theorem

Consider a particle at position $\mathbf{r} \in V$ traveling in any unit direction $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$) with bounded step length $t_{\max} > 0$. Suppose we know a reference point $\mathbf{c} \in V$ and a certified conservative lower bound $D_{\text{safe}}$ on the Euclidean distance from $\mathbf{c}$ to the boundary $\partial V$:

$$
0 < D_{\text{safe}} \le \min_{\mathbf{x} \in \partial V} \|\mathbf{c} - \mathbf{x}\|_2.
$$

!!! abstract "Theorem (Zero-`sqrt` Conservative Short-Circuit)"
    If $t_{\max} < D_{\text{safe}}$ and

    $$
    \|\mathbf{r} - \mathbf{c}\|_2^2 < (D_{\text{safe}} - t_{\max})^2,
    $$

    then the open ray segment $\{\mathbf{r} + t\mathbf{u} : 0 \le t \le t_{\max}\}$ lies strictly inside $V$ and **cannot intersect $\partial V$ in any direction $\mathbf{u}$**.

**Proof.** Taking the positive square root of both sides (valid since $D_{\text{safe}} - t_{\max} > 0$) gives $\|\mathbf{r} - \mathbf{c}\|_2 + t_{\max} < D_{\text{safe}}$. For any point $\mathbf{p}(t) = \mathbf{r} + t\mathbf{u}$ along the flight segment ($0 \le t \le t_{\max}$) and any boundary point $\mathbf{x} \in \partial V$, the reverse triangle inequality yields:

$$
\|\mathbf{p}(t) - \mathbf{x}\|_2 \ge \|\mathbf{c} - \mathbf{x}\|_2 - \|\mathbf{p}(t) - \mathbf{c}\|_2 \ge D_{\text{safe}} - \big(\|\mathbf{r} - \mathbf{c}\|_2 + t\big) \ge D_{\text{safe}} - \big(\|\mathbf{r} - \mathbf{c}\|_2 + t_{\max}\big) > 0.
$$

Hence $\mathbf{p}(t) \notin \partial V$ for all $t \in [0, t_{\max}]$, so the particle is mathematically guaranteed to collide inside $V$ without touching any surface. $\blacksquare$

### Floating-Point Safety & Zero False Positives

- When $D_{\text{safe}}$ is quantized from FP64 to FP32 for compact storage in `CSDFVoxel`, AetherMC rounds strictly **downward toward zero** (`std::nextafter(static_cast<float>(d), 0.0f)`), preserving the inequality $D_{\text{safe}}^{\text{f32}} \le D_{\text{safe}}^{\text{f64}}$ bit-for-bit.
- Because the test compares squared distances, it executes in **~3 ns** with **zero `sqrt()` calls** and **zero BVH touches**.
- Across 600,000 verification rays on fusion and fission benchmarks, CSDF short-circuiting produces **0 / 600,000 false positives** (100% exact surface tracking).

---

## 3. Two-Level Safe-Distance Representation

AetherMC combines two complementary geometric lower bounds checked in order:

### 3.1 Per-Volume Exact Inscribed Primitives
During engine construction, each non-empty volume automatically tests for two zero-memory analytic safe interiors:

1. **Inscribed Safe Sphere** $(\mathbf{c}_V, R_{\text{in}})$: Centered at the volume's centroid/interior point with $R_{\text{in}} = \min_{\mathbf{x} \in \partial V} \|\mathbf{c}_V - \mathbf{x}\|_2$. Checked via $\|\mathbf{r} - \mathbf{c}_V\|_2^2 < (R_{\text{in}} - t_{\max})^2$.
2. **Inscribed Safe Z-Cylinder** $(c_x, c_y, R_{\text{cyl}}, z_{\min}, z_{\max})$: Ideal for cylindrical fuel pins, clad annuli, and vertical ducts. Short-circuits whenever $r_z - z_{\min} > t_{\max}$, $z_{\max} - r_z > t_{\max}$, and $(r_x - c_x)^2 + (r_y - c_y)^2 < (R_{\text{cyl}} - t_{\max})^2$.

### 3.2 Anisotropic $64^3$ CSDF Grid & Per-Volume Gating
For arbitrary non-convex volumes (such as fusion breeding blankets, pebble-bed coolant channels, and twisted stellarators), AetherMC builds a global **anisotropic** Conservative Signed-Distance Field grid whose voxel counts $(n_x, n_y, n_z)$ scale proportionally to the model's bounding-box aspect ratio (with $n_x n_y n_z \le R_{\text{target}}^3$, default $R_{\text{target}} = 64$).

Each 8-byte `CSDFVoxel` stores:

- `float safe_dist`: conservative downward-rounded distance from the voxel center $\mathbf{c}_{ijk}$ to the nearest global boundary triangle (computed via exact closest-point queries on the Global BVH8),
- `int32_t vol_idx`: encoded interior volume ID (flagging whether the entire voxel is strictly inside `vol_idx`, enabling $O(1)$ `find_volume` lookups as well!).

**Per-volume gating (`VolumeData::use_csdf`):** Thin shells (such as millimeter-scale fuel cladding or first-wall armor) rarely satisfy $t_{\max} < D_{\text{safe}}$. During build, AetherMC checks each volume's voxel occupancy fraction and disables CSDF lookup on thin volumes where it would not pay off, eliminating wasted cache lookups.

---

## 4. Automatic Convex-Polytope Fast Path (`PlanePack8`)

Many nuclear CAD components — fuel boxes, hexagonal assemblies, detector blocks, shielding slabs, and graveyard enclosures — are **strictly convex polytopes**.

### 4.1 Automatic Detection & Plane Deduplication
At build time (`Engine::try_build_convex`), AetherMC tests each volume with $\le 48$ unique supporting planes (`Config::max_convex_planes`):

1. Collect all outward-oriented triangle planes $(\mathbf{n}_i, d_i)$ satisfying $\mathbf{n}_i \cdot \mathbf{x} = d_i$ with $\|\mathbf{n}_i\|_2 = 1$.
2. Deduplicate coplanar facets (same topological surface, $\mathbf{n}_i \cdot \mathbf{n}_j > 1 - 10^{-10}$, $|d_i - d_j| < 10^{-8} L_{\text{char}}$).
3. Verify strict convexity: every vertex $\mathbf{v}_k$ of the volume must satisfy $\mathbf{n}_i \cdot \mathbf{v}_k \le d_i + \varepsilon_{\text{cvx}}$ for all unique planes $i$.

### 4.2 AVX-512 FP64 Half-Space Exit Solver
Because any convex polytope is the intersection of half-spaces $V = \bigcap_{i=1}^M \{\mathbf{x} : \mathbf{n}_i \cdot \mathbf{x} \le d_i\}$, a ray starting inside $V$ exits at the **first** forward-facing plane it strikes:

$$
t_{\text{exit}} = \min_{\substack{1 \le i \le M \\ \mathbf{n}_i \cdot \mathbf{u} > 0}} \frac{d_i - \mathbf{n}_i \cdot \mathbf{r}_0}{\mathbf{n}_i \cdot \mathbf{u}}.
$$

Notice that **no triangle barycentric test and no BVH traversal are needed at all**. AetherMC packs 8 planes per 64-byte-aligned `PlanePack8` in Structure-of-Arrays (SoA) layout and evaluates 8 planes simultaneously per AVX-512 FP64 iteration, resolving convex volumes in **~12 ns** — matching or exceeding native OpenMC CSG plane cells.
