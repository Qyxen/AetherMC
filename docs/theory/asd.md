# Analytic Surface Distillation (`Aether-ASD`)

## 1. The Polygonalization Dilemma in CAD Neutronics

When CAD B-rep models (STEP/IGES) are tessellated into triangulated `.h5m` or `.stl` meshes for Monte Carlo transport, every curved engineering surface — fuel rods, TRISO/HTGR pebbles, spherical detectors, and toroidal fusion vacuum vessels — is replaced by flat chords. This introduces three compounding penalties:

1. **Chord-sagitta volume loss ($O(h^2)$):** An inscribed polygon of edge length $h$ on a surface of radius $R$ systematically underestimates enclosed volume by $\Delta V / V \propto (h/R)^2$. On coarse-to-moderate meshes, this shifts fissile mass and reactivity $k_{\text{eff}}$ by **hundreds to thousands of pcm**.
2. **Piecewise-constant normal error ($O(h)$):** Facet normals jump discontinuously across triangle edges ($\sim 1^\circ\text{--}5^\circ$ on typical CAD meshes), distorting specular reflection directions on reflective boundaries and grazing-angle crossings.
3. **Triangle explosion & memory bandwidth:** Refining curved surfaces to push chord-sagitta error below 10 pcm multiplies triangle counts by $10\times\text{--}100\times$, spilling BVH trees out of L1/L2 CPU cache and throttling ray-tracing throughput.

**Aether-ASD** (*Per-Surface Watertight Analytic Surface Distillation*) solves all three simultaneously by automatically recovering exact analytic equations from faceted CAD surfaces at load time — **with zero user input and zero changes to the input `.h5m` or `.stl` files**.

![Polygonal Chord-Sagitta Error vs. Aether-ASD and 4-Condition Certification Gate](../assets/theory/asd_chord_sagitta.svg)

---

## 2. Four-Condition Strict Certification Gate

Aether-ASD operates independently on each topological surface $S_k$ with vertices $\{\mathbf{v}_i\}$ and triangles $\{T_j\}$. Before any candidate analytic equation $f(\mathbf{x}) = 0$ is accepted, $S_k$ must pass **all four** mathematical certification gates (default relative tolerance $\varepsilon_{\text{tol}} = 10^{-4}$):

1. **Closed Manifold Topology:** Every undirected mesh edge on $S_k$ must have exact degree 2 (zero open boundary edges). Open patches or trimmed partial faces are rejected and remain faceted.
2. **Tight Vertex Residual:** Every vertex $\mathbf{v}_i \in S_k$ must lie on the candidate analytic surface within the relative geometric tolerance:
   $$
   \max_{\mathbf{v}_i \in S_k} \big|f(\mathbf{v}_i)\big| \le \varepsilon_{\text{tol}} \, L_{\text{char}}.
   $$
3. **Surface Area Parity:** The total triangulated mesh area $A_{\text{mesh}} = \sum_{T_j \in S_k} A(T_j)$ must agree with the exact analytic surface area $A_{\text{ASD}}$ within the chord-sagitta envelope $\tau_A$ (rejecting folded, missing-cap, or accidentally colinear meshes).
4. **Consistent Outward Normal Sign:** Every triangle normal $\mathbf{n}(T_j)$ must agree in sign with the analytic surface gradient $\nabla f$ evaluated at the triangle centroid, certifying unambiguous outward orientation `sign_fwd` $\in \{+1, -1\}$.

If **any** condition fails — for instance on a 3D non-axisymmetric twisted stellarator or freeform spline — `S_k` cleanly stays in the watertight `QuadPack8 + NC-BVH8` triangle engine.

---

## 3. Supported Analytic Families & L1-Resident `ASDBVH8`

Aether-ASD recognizes three ubiquitous nuclear-engineering surface families and compiles them into 64-byte-aligned 8-wide FP64 SIMD packets wrapped inside a compact L1/L2-resident 8-wide bounding-volume hierarchy (`ASDBVH8Node`):

### 3.1 Closed Spheres (`SpherePack8`)
Exact quadratic surface $\|\mathbf{x} - \mathbf{c}\|_2^2 = R^2$ (HTGR fuel pebbles, spherical shells, critical benchmarks). Along ray $\mathbf{r}(t) = \mathbf{r}_0 + t\mathbf{u}$ with $\mathbf{m} = \mathbf{r}_0 - \mathbf{c}$:

$$
t^2 + 2(\mathbf{m}\cdot\mathbf{u})\,t + (\|\mathbf{m}\|_2^2 - R^2) = 0, \qquad \mathbf{n}(\mathbf{x}) = \text{sign}_{\text{fwd}}\,\frac{\mathbf{x} - \mathbf{c}}{R}.
$$

8 spheres are tested in parallel per SIMD packet (`SpherePack8`), compressing a 216-pebble HTGR core from **177k triangles (47.3 MB)** down to **216 analytic spheres (7.5 MB total, 6.3× smaller)**.

### 3.2 Capped Z-Cylinders (`ZCylPack8`)
Exact circular cylinder $(x - c_x)^2 + (y - c_y)^2 = R^2$ bounded by planar end-caps $z \in [z_{\min}, z_{\max}]$ (PWR/BWR/VVER fuel pins, cladding tubes, control rods, cylindrical vessels). Each intersection checks the quadratic radial wall plus the two axial cap planes, yielding exact smooth radial normals and exact axial normals.

### 3.3 Axisymmetric Surfaces of Revolution (`FrustumPack8`)
For toroidal fusion blankets, D-shaped tokamak first walls, divertor shells, and vacuum vessels rotated around the $Z$-axis, Aether-ASD extracts the closed 2D poloidal profile $\{(R_m, Z_m)\}$ and represents each revolved band as an exact **conic frustum** (or planar annulus disk):

$$
R(z) = r_0 + s\,(z - z_0), \qquad z \in [z_{\min}, z_{\max}],
$$

whose ray intersection reduces to a single quadratic equation in $t$:

$$
\big(u_x^2 + u_y^2 - s^2 u_z^2\big)\,t^2 + 2\big(r_x u_x + r_y u_y - s\,(r_0 + s(r_z - z_0))\,u_z\big)\,t + \big(r_x^2 + r_y^2 - (r_0 + s(r_z - z_0))^2\big) = 0.
$$

On a 102,400-triangle ITER D-torus tokamak, all toroidal shells distill to 320 exact conic frusta packed into `FrustumPack8` leaves — shrinking engine memory from **28.1 MB to 5.24 MB (5.4×)** while eliminating azimuthal faceting error completely.

---

## 4. Zero-Crack Shared-Equation Guarantee

A critical design choice of Aether-ASD is that distillation happens **per topological surface $S_k$**, never independently per volume:

- Both adjacent volumes $(V_{\text{fwd}}, V_{\text{bwd}})$ sharing surface $S_k$ reference the **exact same** `AnalyticSurf` record with opposite outward sign (`+sign_fwd` vs. `-sign_fwd`).
- Consequently, there is **zero geometric gap and zero overlap** across interfaces between distilled volumes — particles cross from $V_{\text{fwd}}$ to $V_{\text{bwd}}$ cleanly with zero lost particles.
- Hybrid volumes bounded by *both* distilled analytic surfaces (e.g., cylindrical fuel pins) and planar/freeform surfaces (e.g., a surrounding moderator box or freeform baffle) evaluate both tiers and select the exact minimum positive distance $t_{\text{hit}} = \min(t_{\text{ASD}}, t_{\text{BVH8}})$.

---

## 5. Verification & Strict Faceted Parity Mode

On a water-reflected HEU critical sphere benchmark compared against analytic OpenMC CSG ($k_{\text{eff}} = 1.42808 \pm 0.00108$):

| Mesh Resolution | Faceted Volume Error | Faceted Normal Error | Faceted $k_{\text{eff}}$ Bias | **`Aether-ASD` Volume Error** | **`Aether-ASD` $k_{\text{eff}}$ Bias** |
| --- | ---: | ---: | ---: | ---: | ---: |
| 640 tris (`subdiv=2`) | `3.384%` | `4.67°` | `−1,085 pcm` | **`~1e-6%`** *(STL float32 limit)* | **`+0.0 pcm`** |
| 2,560 tris (`subdiv=3`) | `0.858%` | `2.36°` | `−394 pcm` | **`~1e-6%`** | **`+0.0 pcm`** |
| 10,240 tris (`subdiv=4`) | `0.215%` | `1.18°` | `−103 pcm` | **`~1e-6%`** | **`+0.0 pcm`** |
| 40,960 tris (`subdiv=5`) | `0.054%` | `0.59°` | `+63 pcm` | **`~1e-6%`** | **`+0.0 pcm`** |

!!! note "Strict Faceted Parity Mode (`AETHERMC_ANALYTIC=0`)"
    When bit-exact comparison against faceted-only ray tracers (MOAB DAGMC, Double-Down, XDG) is required — for example in V&V regression suites — disable Aether-ASD via `Config(enable_analytic_surfaces=False)` or `AETHERMC_ANALYTIC=0`. Every surface then falls back to watertight `QuadPack8 + NC-BVH8` triangle ray tracing.
