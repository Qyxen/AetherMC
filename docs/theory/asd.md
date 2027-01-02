# 2 · Analytic Surface Distillation (`Aether-ASD`)

## The Polygonalization Problem in CAD Neutronics

Engineering CAD models are defined with smooth cylinders, spheres, cones, and tori—but conventional CAD Monte Carlo engines only trace **flat triangles**. Tesselating smooth curves into faceted `.h5m` or `.stl` polygons introduces three compounding errors:

1. **Chord-sagitta volume loss:** Inscribed chords cut *inside* a convex curve, shrinking cross-sectional area and volume by $O(h^2 / R^2)$. On moderately faceted fuel pins or critical spheres, losing 1%–3% of fissile volume shifts $k_{\text{eff}}$ by hundreds of pcm.
2. **Discontinuous surface normals:** Flat facets turn smooth normal vectors into piecewise-constant steps ($\approx 1^\circ\text{--}5^\circ$ jumps across shared edges), distorting specular reflection directions on reflective boundaries and grazing crossings.
3. **Mesh inflation:** Subdividing surfaces $10\times$ to suppress chord sagitta blows up triangle counts and spills BVH trees out of L1/L2 cache.

**Aether-ASD** (*Analytic Surface Distillation*) recovers exact quadratic equations directly from tessellated surfaces at load time—without modifying input `.h5m` or `.stl` files—while strictly guarding against falsely distilling true polygonal CAD structures.

![Chord-Sagitta Error, Clearance Guard, and 1.5% Parity Gate](../assets/theory/asd_chord_sagitta.svg)

---

## Opt-In Activation & Strict Design Philosophy

!!! warning "Disabled by Default for Faceted Fidelity"
    `Aether-ASD` is **opt-in by default** (`Config::enable_analytic_surfaces = false`) because flat-walled polyhedral assemblies—such as VVER hexagonal ducts, octagonal shields, or 16-segment faceted fusion blankets—look circular to coarse circle tests and must **not** be silently inflated into round cylinders.

Enable `Aether-ASD` explicitly via `Config(enable_analytic_surfaces=True)` or `AETHERMC_ANALYTIC=1` when distilling smooth cylindrical, spherical, annular, or axisymmetric components. Even when enabled, **every face must clear strict geometric, parity, overlap, and seam-closure gates** before leaving the triangle BVH.

---

## Supported Analytic Families (`ASDBVH8`)

Aether-ASD compiles certified faces into 64-byte-aligned 8-wide FP64 SIMD packets stored inside a tiny L1/L2-resident `ASDBVH8Node` hierarchy:

| Family (`AnalyticKind`) | Exact Surface & Bounds | Typical CAD Features |
| :--- | :--- | :--- |
| **Closed Sphere** (`SPHERE` / `SpherePack8`) | $\|\mathbf{x} - \mathbf{c}\|_2^2 = R^2$ | HTGR fuel pebbles, spherical critical shells |
| **General Cylinder** (`GCYL` / `CylPack8`) | Arbitrary origin $\mathbf{p}_0$ & unit axis $\hat{\mathbf{a}}$, length $L$, radius $R$; closed caps, open $360^\circ$ barrel, or convex axial sector ($\Delta\phi \le \pi$) bounded by sector planes $(\hat{\mathbf{s}}_0, \hat{\mathbf{s}}_1)$ | Tilted tubes, off-axis coolant pipes, multi-face CAD rods, $180^\circ$ split half-cylinders, coaxial annular sleeves |
| **Planar Circular / Annular Cap** (`DISK` / `DiskPack8`) | Plane $(\mathbf{p}_0, \hat{\mathbf{a}})$ with $R_{\text{in}}^2 \le \|\mathbf{x}_{\perp}\|_2^2 \le R_{\text{out}}^2$ | 1-loop circular rod caps, 2-loop concentric annular tube end-faces |
| **Axisymmetric Revolution** (`FRUSTUM` / `FrustumPack8`) | Z-axis conic frustum $R(z) = r_0 + s(z - z_0)$ over $z \in [z_{\min}, z_{\max}]$ | Tokamak first walls, toroidal blankets, vacuum vessels, spherical shells |

---

## Numerical Fitting: Eliminating Off-Axis Cancellation

A naive algebraic circle or sphere fit ($\sum x_i^2, \sum y_i^2$) suffers catastrophic floating-point cancellation when a fuel rod or coolant tube sits meters away from the CAD global origin (e.g., $\mathbf{p}_0 = (1200, -850, 400)\text{ cm}$ with $R = 2.5\text{ cm}$).

For arbitrary-axis and far-off-axis geometries, Aether-ASD achieves machine precision in three stages:

1. **Axis Recovery (`sym_eigen_3x3`):** Area-weighted surface normal clusters and the global normal covariance matrix $\mathbf{C} = \sum w_j \mathbf{n}_j \mathbf{n}_j^T$ are diagonalized with a $3\times 3$ symmetric Jacobi eigensolver. Checking both dominant normal clusters and global min/max eigenvectors reliably recovers any cylinder axis $\hat{\mathbf{a}}$—even on ultra-slender fuel pins ($H/R \ge 400$) where side-wall area dwarfs cap area.
2. **Centered Kasa Initializer:** Vertices are translated to the coordinate centroid $\bar{\mathbf{p}}$ before solving linear least squares (`fit_circle_2d_centered`, `fit_sphere_centered`), removing large constant offsets from normal-equation conditioning.
3. **Gauss-Newton Euclidean Polish:** Starting from the centered algebraic estimate, Gauss-Newton iterations directly minimize true geometric radial residuals $\sum (\|\mathbf{p}_i - \mathbf{c}\|_2 - R)^2$, converging to exact Euclidean radius and center in 3–5 steps.

For ray intersection against an arbitrary-axis cylinder, rays are shifted into shifted-closest-approach form $\mathbf{d} = (\mathbf{r}_0 - \mathbf{p}_0) - [(\mathbf{r}_0 - \mathbf{p}_0)\cdot\hat{\mathbf{a}}]\hat{\mathbf{a}}$ to prevent precision loss far along the axis.

---

## Five-Stage Safety Certification Pipeline

Every topological surface $S_k$ must pass **all** applicable gates before distillation is committed:

1. **Tight Vertex Residual & Normal Consistency:**
   - Every vertex $\mathbf{v}_i \in S_k$ must lie on the candidate surface within $\varepsilon_{\text{tol}} R$ (default $\varepsilon_{\text{tol}} = 10^{-4}$).
   - Every facet normal $\mathbf{n}(T_j)$ must align with the exact analytic gradient within $\mathbf{n} \cdot \nabla f / \|\nabla f\| \ge 0.99$ ($\approx 8.1^\circ$ max chord angle).
2. **1.5% Area & Volume Parity Gates (`kMaxAreaRelErr = 0.015`, `kMaxVolRelErr = 0.015`):**
   - For an $N$-sided regular polygon, chord sagitta shrinks cross-sectional area by $1 - \frac{N}{2\pi}\sin\frac{2\pi}{N}$ (plot B above).
   - Hexagonal assemblies ($N = 6$: **17.3%** deficit), octagons ($N = 8$: **10.0%**), and 16-segment CAD approximations (**2.55%**) fail the **1.5%** parity gate and remain cleanly faceted in `NC-BVH8`, while smooth engineering meshes ($N \ge 24$: $< 1.2\%$) pass cleanly.
3. **Exact Split-Sector & Annular Topology Analysis (`analyze_surface_topology`):**
   - Half-edge boundary loops distinguish closed cylinders, open $360^\circ$ barrels, convex axial sectors ($\Delta\phi \le \pi$, guarded by `sec_n0`, `sec_n1`), 1-loop circular disks, and 2-loop concentric annular caps—computing Divergence Theorem signed volumes without artificial gaps at axial seams.
4. **Sagitta-Clearance Overlap Guard (PR #11):**
   - Before replacing polygonal chords with an outward-bulging analytic curve (maximum outward expansion $\delta = R(1 - \cos(\pi/N))$), Aether-ASD measures the clearance to neighboring non-mate surfaces. If expansion could bridge a sub-millimeter gap and cause a geometry overlap with an adjacent faceted sleeve or wall, distillation is rejected for that surface.
5. **Iterative Cross-Surface Seam-Closure Co-Certification:**
   - Multi-face assemblies must close cleanly along shared rims: a `DISK` cap requires a coaxial `GCYL` mate; split-sector seams require a coaxial `GCYL` mate; and open barrels reject any inward `FREEFORM` cap triangle along their rim. An iterative fixed-point pass rolls back any inconsistent partner to `FREEFORM` so distilled and unfitted faces never leave a sagitta step crack along a shared rim.

---

## Watertight Shared-Equation Tracking & Accuracy

Because distillation keys on **topological surface ID $S_k$** (never per-volume independently), both adjacent volumes $(V_{\text{fwd}}, V_{\text{bwd}})$ evaluate the **exact same** `AnalyticSurf` equation with opposite sign `±sign_fwd`. Rays cross analytic interfaces with zero geometric overlap and zero gaps.

On a water-reflected HEU critical sphere benchmark compared against analytic OpenMC CSG ($k_{\text{eff}} = 1.42808 \pm 0.00108$):

| Mesh Resolution | Faceted Volume Error | Faceted Normal Error | Faceted $k_{\text{eff}}$ Bias | **`Aether-ASD` Volume Error** | **`Aether-ASD` $k_{\text{eff}}$ Bias** |
| --- | ---: | ---: | ---: | ---: | ---: |
| 640 tris (`subdiv=2`) | `3.384%` | `4.67°` | `−1,085 pcm` | **`~1e-6%`** *(STL float32 limit)* | **`+0.0 pcm`** |
| 2,560 tris (`subdiv=3`) | `0.858%` | `2.36°` | `−394 pcm` | **`~1e-6%`** | **`+0.0 pcm`** |
| 10,240 tris (`subdiv=4`) | `0.215%` | `1.18°` | `−103 pcm` | **`~1e-6%`** | **`+0.0 pcm`** |
| 40,960 tris (`subdiv=5`) | `0.054%` | `0.59°` | `+63 pcm` | **`~1e-6%`** | **`+0.0 pcm`** |
