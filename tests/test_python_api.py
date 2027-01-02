"""Comprehensive standalone test suite for AetherMC (works with unittest or pytest, zero MOAB/DAGMC)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import aethermc


def _make_box(x0, x1, y0, y1, z0, z1, invert=False):
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    t = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    if invert:
        t = t[:, [0, 2, 1]]
    return v, t


def _make_uv_sphere(cx, cy, cz, r, n_lat=16, n_lon=24):
    verts = [[cx, cy, cz + r]]
    for il in range(1, n_lat):
        phi = np.pi * il / n_lat
        sp, cp = np.sin(phi), np.cos(phi)
        for io in range(n_lon):
            th = 2.0 * np.pi * io / n_lon
            verts.append([cx + r * sp * np.cos(th), cy + r * sp * np.sin(th), cz + r * cp])
    south = len(verts)
    verts.append([cx, cy, cz - r])

    tris = []
    for io in range(n_lon):
        j = (io + 1) % n_lon
        tris.append([0, 1 + io, 1 + j])
    for il in range(1, n_lat - 1):
        r0 = 1 + (il - 1) * n_lon
        r1 = 1 + il * n_lon
        for io in range(n_lon):
            j = (io + 1) % n_lon
            tris.append([r0 + io, r1 + io, r1 + j])
            tris.append([r0 + io, r1 + j, r0 + j])
    last_ring = 1 + (n_lat - 2) * n_lon
    for io in range(n_lon):
        j = (io + 1) % n_lon
        tris.append([south, last_ring + j, last_ring + io])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _write_ascii_stl(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    lines = ["solid aethermc_part"]
    for i0, i1, i2 in tris:
        lines.append("  facet normal 0 0 0")
        lines.append("    outer loop")
        for idx in (i0, i1, i2):
            x, y, z = verts[idx]
            lines.append(f"      vertex {x:.8f} {y:.8f} {z:.8f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid aethermc_part")
    path.write_text("\n".join(lines))


class TestAetherMCCore(unittest.TestCase):
    def test_convex_and_csdf_short_circuit(self):
        v, t = _make_box(-2, 2, -2, 2, -2, 2)
        vols = [
            aethermc.VolumeInfo(0, 1, "fuel"),
            aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
        ]
        surfs = [aethermc.SurfaceInfo(0, 1, 0, 1, aethermc.BoundaryCondition.VACUUM)]
        with aethermc.Engine.from_arrays(v, t, np.zeros(len(t), dtype=np.int32), vols, surfs) as eng:
            st = eng.stats()
            self.assertEqual(st.num_convex_volumes, 1)
            self.assertAlmostEqual(eng.measure_volume(0), 64.0, places=10)
            self.assertAlmostEqual(eng.measure_area(0), 96.0, places=10)
            self.assertEqual(eng.find_volume([0.5, -0.5, 0.2]), 0)
            self.assertEqual(eng.find_volume([5.0, 0.0, 0.0]), 1)

            h = eng.ray_fire(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
            self.assertAlmostEqual(h.dist, 2.0, places=12)
            self.assertEqual(h.surf_idx, 0)
            self.assertEqual(h.next_vol_idx, 1)

            # Safe-sphere short-circuit
            h_sc = eng.ray_fire(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], max_dist=1.0)
            self.assertTrue(h_sc.short_circuited)
            self.assertEqual(h_sc.surf_idx, -1)

    def test_watertight_sphere_edge_and_vertex_torture(self):
        v, t = _make_uv_sphere(0.0, 0.0, 0.0, 5.0, n_lat=20, n_lon=32)
        vols = [
            aethermc.VolumeInfo(0, 1, "pebble"),
            aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
        ]
        surfs = [aethermc.SurfaceInfo(0, 1, 0, 1)]
        with aethermc.Engine.from_arrays(v, t, np.zeros(len(t), dtype=np.int32), vols, surfs) as eng:
            # Aim directly at every vertex and every edge midpoint from origin!
            dirs_v = v / np.linalg.norm(v, axis=1, keepdims=True)
            mids = 0.5 * (v[t[:, 0]] + v[t[:, 1]])
            dirs_e = mids / np.linalg.norm(mids, axis=1, keepdims=True)
            all_dirs = np.vstack([dirs_v, dirs_e])
            orgs = np.zeros_like(all_dirs)
            vol_ids = np.zeros(len(all_dirs), dtype=np.int32)
            dists, surfs_hit, nexts, _ = eng.ray_fire_batch(vol_ids, orgs, all_dirs)
            self.assertEqual(int(np.sum(surfs_hit < 0)), 0)
            self.assertTrue(np.all(nexts == 1))
            self.assertTrue(np.all((dists > 4.8) & (dists <= 5.0001)))

    def test_watertight_check_and_non_watertight_guards(self):
        """Load-time half-edge check detects gaps/flipped winding and disables shortcuts per volume."""
        # 1) Multi-surface closed cube (6 separate faces sharing edges across surfaces) is watertight
        v, t = _make_box(-2, 2, -2, 2, -2, 2)
        s_6faces = np.repeat(np.arange(6, dtype=np.int32), 2)
        vols = [
            aethermc.VolumeInfo(0, 1, "fuel"),
            aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
        ]
        surfs6 = [aethermc.SurfaceInfo(i, i + 1, 0, 1) for i in range(6)]
        with aethermc.Engine.from_arrays(v, t, s_6faces, vols, surfs6) as eng:
            self.assertTrue(eng.is_watertight)
            self.assertTrue(eng.volume_is_watertight(0))
            self.assertTrue(eng.volume_is_watertight(1))
            self.assertEqual(eng.stats().num_non_watertight_volumes, 0)

        # 2) Open box (missing top +z face, 10 tris) is NOT watertight and disables convex/CSDF shortcuts
        t_open = t[:-2]  # drop top +z face (last surface, tris 10 and 11)
        surfs5 = [aethermc.SurfaceInfo(i, i + 1, 0, 1) for i in range(5)]
        with aethermc.Engine.from_arrays(v, t_open, s_6faces[:-2], vols, surfs5) as eng:
            self.assertFalse(eng.is_watertight)
            self.assertFalse(eng.volume_is_watertight(0))
            self.assertFalse(eng.volume_is_watertight(1))
            self.assertEqual(eng.stats().num_non_watertight_volumes, 2)
            self.assertEqual(eng.stats().num_convex_volumes, 0)
            self.assertEqual(eng.stats().num_inscribed_volumes, 0)
            # Even with finite max_dist, CSDF must NOT short-circuit inside a non-watertight cell
            h_gap = eng.ray_fire(0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], max_dist=1.0)
            self.assertFalse(h_gap.short_circuited)
            self.assertEqual(h_gap.surf_idx, -1)

        # 3) Flipped triangle winding in a closed shell fails half-edge orientation check
        t_flip = t.copy()
        t_flip[0] = t_flip[0][[0, 2, 1]]
        with aethermc.Engine.from_arrays(v, t_flip, s_6faces, vols, surfs6) as eng:
            self.assertFalse(eng.is_watertight)
            self.assertFalse(eng.volume_is_watertight(0))

        # 4) Mixed assembly: closed volume stays watertight while broken volume disables shortcuts
        v2, t2 = _make_box(5, 8, -1, 1, -1, 1)
        v_mix = np.vstack([v, v2])
        t_mix = np.vstack([t, t2[:-2] + len(v)])  # box 0 is closed, box 1 misses top face
        s_mix = np.concatenate([np.zeros(len(t), dtype=np.int32), np.ones(len(t2) - 2, dtype=np.int32)])
        vols_m = [
            aethermc.VolumeInfo(0, 1, "fuel"),
            aethermc.VolumeInfo(1, 2, "fuel"),
            aethermc.VolumeInfo(2, 3, "void", is_implicit_complement=True),
        ]
        surfs_m = [aethermc.SurfaceInfo(0, 1, 0, 2), aethermc.SurfaceInfo(1, 2, 1, 2)]
        with aethermc.Engine.from_arrays(v_mix, t_mix, s_mix, vols_m, surfs_m) as eng:
            self.assertFalse(eng.is_watertight)
            self.assertTrue(eng.volume_is_watertight(0))
            self.assertFalse(eng.volume_is_watertight(1))
            self.assertFalse(eng.volume_is_watertight(2))

        # 5) Coincident unmerged seam vertices (roundoff ~1e-13 cm) pass, real 0.01 cm crack fails
        v_dup = v[t.reshape(-1)].copy()
        t_dup = np.arange(len(v_dup), dtype=np.int32).reshape(-1, 3)
        rng_wt = np.random.default_rng(11)
        v_dup += rng_wt.uniform(-1e-13, 1e-13, size=v_dup.shape)
        with aethermc.Engine.from_arrays(v_dup, t_dup, s_6faces, vols, surfs6) as eng:
            self.assertTrue(eng.is_watertight)
            self.assertEqual(eng.stats().num_non_watertight_volumes, 0)
        v_dup[0, 2] += 0.01  # real 0.01 cm corner crack
        with aethermc.Engine.from_arrays(v_dup, t_dup, s_6faces, vols, surfs6) as eng:
            self.assertFalse(eng.is_watertight)
            self.assertEqual(eng.stats().num_non_watertight_volumes, 2)

    def test_asd_analytic_quality_improvement(self):
        """Opt-in Aether-ASD eliminates chord-sagitta volume/area error & restores exact smooth normals."""
        R = 5.0
        v, t = _make_uv_sphere(0.0, 0.0, 0.0, R, n_lat=20, n_lon=32)
        vols = [
            aethermc.VolumeInfo(0, 1, "fuel"),
            aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
        ]
        surfs = [aethermc.SurfaceInfo(0, 1, 0, 1)]
        sids = np.zeros(len(t), dtype=np.int32)

        exact_vol = (4.0 / 3.0) * np.pi * (R ** 3)
        exact_area = 4.0 * np.pi * (R ** 2)

        with (
            aethermc.Engine.from_arrays(v, t, sids, vols, surfs, config=aethermc.Config(enable_analytic_surfaces=True)) as eng_asd,
            aethermc.Engine.from_arrays(v, t, sids, vols, surfs, config=aethermc.Config(enable_analytic_surfaces=False)) as eng_fac,
        ):
            # Exact analytic volume & surface area vs polygonal chord deficit
            self.assertAlmostEqual(eng_asd.measure_volume(0), exact_vol, places=9)
            self.assertAlmostEqual(eng_asd.measure_area(0), exact_area, places=9)
            self.assertLess(eng_fac.measure_volume(0), exact_vol * 0.995)
            self.assertLess(eng_fac.measure_area(0), exact_area * 0.997)

            # Exact ray distance = R and exact smooth outward normal = d in all directions
            rng = np.random.default_rng(7)
            dirs = rng.normal(size=(200, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            for d in dirs:
                h = eng_asd.ray_fire(0, [0.0, 0.0, 0.0], d)
                self.assertAlmostEqual(h.dist, R, places=11)
                nrm = eng_asd.get_normal(0, d * R, h.tri_id)
                self.assertAlmostEqual(float(np.linalg.norm(nrm - d)), 0.0, places=11)

    def test_asd_default_off_and_rejects_faceted_polygons(self):
        """ASD is off by default, and tightened gates reject hex/oct prisms and 16-seg tori even when enabled."""
        self.assertFalse(aethermc.Config().enable_analytic_surfaces)

        def make_prism(n_sides: int, r: float, h: float):
            tris = []
            ring = [(r * np.cos(2 * np.pi * k / n_sides), r * np.sin(2 * np.pi * k / n_sides)) for k in range(n_sides)]
            for k in range(n_sides):
                (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % n_sides]
                a, b, c, d = (x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, h), (x0, y0, h)
                tris += [(a, b, c), (a, c, d), ((0.0, 0.0, 0.0), b, a), ((0.0, 0.0, h), d, c)]
            exact_v = 0.5 * n_sides * r * r * np.sin(2 * np.pi / n_sides) * h
            return np.array(tris, dtype=np.float64), float(exact_v)

        def make_torus(n_tor: int, n_pol: int, R0: float = 620.0, a: float = 200.0):
            tris = []
            def pt(i, j):
                phi = 2 * np.pi * (i % n_tor) / n_tor
                th = 2 * np.pi * (j % n_pol) / n_pol
                R = R0 + a * np.cos(th)
                return (R * np.cos(phi), R * np.sin(phi), a * np.sin(th))
            for i in range(n_tor):
                for j in range(n_pol):
                    v00, v10, v11, v01 = pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)
                    tris += [(v00, v10, v11), (v00, v11, v01)]
            arr = np.array(tris, dtype=np.float64)
            v0, v1, v2 = arr[:, 0], arr[:, 1], arr[:, 2]
            exact_v = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0))
            return arr, exact_v

        cases = [
            ("hex_prism", *make_prism(6, 10.0, 400.0)),
            ("oct_prism", *make_prism(8, 10.0, 60.0)),
            ("torus_16seg", *make_torus(16, 32)),
        ]
        with tempfile.TemporaryDirectory() as td:
            for name, tris, exact_v in cases:
                p = Path(td) / f"{name}.stl"
                n = len(tris)
                aethermc.write_stl_binary(p, tris.reshape(-1, 3), np.arange(3 * n, dtype=np.int32).reshape(n, 3))
                for cfg in (aethermc.Config(), aethermc.Config(enable_analytic_surfaces=True)):
                    with aethermc.from_stl(p, config=cfg) as eng:
                        rel_err = abs(eng.measure_volume(0) - exact_v) / exact_v
                        self.assertLess(
                            rel_err,
                            1e-5,
                            f"{name} volume altered with enable_analytic_surfaces={cfg.enable_analytic_surfaces}: "
                            f"got {eng.measure_volume(0)}, expected {exact_v}",
                        )

    def test_asd_clearance_prevents_rod_tube_overlap(self):
        """ASD must reject distillation when chord expansion would bulge into a close faceted neighbour."""
        def make_cyl_surf(n_sides: int, r: float, h: float):
            verts = []
            for z in (0.0, h):
                for k in range(n_sides):
                    ang = 2.0 * np.pi * k / n_sides
                    verts.append([r * np.cos(ang), r * np.sin(ang), z])
            b_ctr = len(verts)
            verts.append([0.0, 0.0, 0.0])
            t_ctr = len(verts)
            verts.append([0.0, 0.0, h])
            tris = []
            for k in range(n_sides):
                kn = (k + 1) % n_sides
                b0, b1 = k, kn
                t0, t1 = n_sides + k, n_sides + kn
                tris.extend([[b0, b1, t1], [b0, t1, t0], [b_ctr, b1, b0], [t_ctr, t0, t1]])
            return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)

        n = 48
        vr, tr = make_cyl_surf(n, 1.0, 10.0)
        vt, tt = make_cyl_surf(n, 1.002, 10.0)
        vt[0, 0] += 0.05  # keep outer tube faceted while inner rod tries to distill

        verts = np.vstack([vr, vt])
        tris = np.vstack([tr, tt + len(vr)])
        sids = np.concatenate([np.zeros(len(tr), dtype=np.int32), np.ones(len(tt), dtype=np.int32)])
        vols = [
            aethermc.VolumeInfo(0, 1, "rod"),
            aethermc.VolumeInfo(1, 2, "gap"),
            aethermc.VolumeInfo(2, 3, "void", is_implicit_complement=True),
        ]
        surfs = [aethermc.SurfaceInfo(0, 1, 0, 1), aethermc.SurfaceInfo(1, 2, 1, 2)]

        ang = np.linspace(0.0, 2.0 * np.pi, 10000, endpoint=False)
        orgs = np.column_stack([np.zeros_like(ang), np.zeros_like(ang), np.full_like(ang, 5.0)])
        dirs = np.column_stack([np.cos(ang), np.sin(ang), np.zeros_like(ang)])
        v0 = np.zeros(len(ang), dtype=np.int32)

        cfg = aethermc.Config(enable_analytic_surfaces=True, enable_csdf=False)
        with aethermc.Engine.from_arrays(verts, tris, sids, vols, surfs, config=cfg) as eng:
            d_rod, _, next_v, _ = eng.ray_fire_batch(v0, orgs, dirs)
            hit_pts = orgs + d_rod[:, None] * dirs
            _, s_gap, _, _ = eng.ray_fire_batch(next_v, hit_pts, dirs)
            self.assertEqual(int(np.sum(s_gap < 0)), 0)
            # Inner rod must have fallen back to exact faceted volume (not pi*1^2*10)
            faceted_v = 0.5 * n * (1.0 ** 2) * np.sin(2.0 * np.pi / n) * 10.0
            self.assertAlmostEqual(eng.measure_volume(0), faceted_v, places=8)

    def test_asd_general_tilted_multiface_split_and_annular_tubes(self):
        """ASD distills arbitrary-axis, off-axis, separate-face, split-seam, and hollow annular tubes."""
        def basis_from_axis(u):
            u = np.asarray(u, dtype=np.float64)
            u /= np.linalg.norm(u)
            ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(u, ref)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)
            return u, e1, e2

        def build_cyl_parts(p0, u, r, h, n_seg=48, split_halves=False):
            u, e1, e2 = basis_from_axis(u)
            p0 = np.asarray(p0, dtype=np.float64)
            verts = [p0.copy(), p0 + h * u]
            bot, top = [], []
            for k in range(n_seg):
                a = 2.0 * np.pi * k / n_seg
                off = r * (np.cos(a) * e1 + np.sin(a) * e2)
                bot.append(len(verts)); verts.append(p0 + off)
                top.append(len(verts)); verts.append(p0 + h * u + off)
            tris, sids = [], []
            half = n_seg // 2
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                wall_sid = 0 if (not split_halves or k < half) else 1
                cap_b_sid = 1 if not split_halves else 2
                cap_t_sid = 2 if not split_halves else 3
                tris.append([bot[k], bot[kn], top[kn]]); sids.append(wall_sid)
                tris.append([bot[k], top[kn], top[k]]); sids.append(wall_sid)
                tris.append([0, bot[kn], bot[k]]); sids.append(cap_b_sid)
                tris.append([1, top[k], top[kn]]); sids.append(cap_t_sid)
            return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32), np.asarray(sids, dtype=np.int32)

        def build_annular_tube(p0, u, r_in, r_out, h, n_seg=48):
            u, e1, e2 = basis_from_axis(u)
            p0 = np.asarray(p0, dtype=np.float64)
            verts = []
            ri_b, ri_t, ro_b, ro_t = [], [], [], []
            for k in range(n_seg):
                a = 2.0 * np.pi * k / n_seg
                radial = np.cos(a) * e1 + np.sin(a) * e2
                ri_b.append(len(verts)); verts.append(p0 + r_in * radial)
                ri_t.append(len(verts)); verts.append(p0 + h * u + r_in * radial)
                ro_b.append(len(verts)); verts.append(p0 + r_out * radial)
                ro_t.append(len(verts)); verts.append(p0 + h * u + r_out * radial)
            tris, sids = [], []
            # surf 0: outer barrel (fwd=tube(1), bwd=outer(2))
            # surf 1: inner barrel (fwd=tube(1), bwd=bore(0))
            # surf 2: bottom annular cap (fwd=tube(1), bwd=outer(2))
            # surf 3: top annular cap (fwd=tube(1), bwd=outer(2))
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                tris.extend([[ro_b[k], ro_b[kn], ro_t[kn]], [ro_b[k], ro_t[kn], ro_t[k]]]); sids.extend([0, 0])
                tris.extend([[ri_b[k], ri_t[kn], ri_b[kn]], [ri_b[k], ri_t[k], ri_t[kn]]]); sids.extend([1, 1])
                tris.extend([[ri_b[k], ro_b[kn], ro_b[k]], [ri_b[k], ri_b[kn], ro_b[kn]]]); sids.extend([2, 2])
                tris.extend([[ri_t[k], ro_t[k], ro_t[kn]], [ri_t[k], ro_t[kn], ri_t[kn]]]); sids.extend([3, 3])
            return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32), np.asarray(sids, dtype=np.int32)

        cfg = aethermc.Config(enable_analytic_surfaces=True, enable_csdf=True)
        rng = np.random.default_rng(777)

        # 1) Far off-axis tilted closed cylinder (single surface)
        p0_1 = np.array([1200.0, -850.0, 400.0])
        u_1 = np.array([1.0, 2.0, -2.0]) / 3.0
        r_1, h_1 = 2.5, 30.0
        v1, t1, _ = build_cyl_parts(p0_1, u_1, r_1, h_1, n_seg=48)
        s1 = np.zeros(len(t1), dtype=np.int32)
        vols1 = [aethermc.VolumeInfo(0, 1, "fuel"), aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True)]
        surfs1 = [aethermc.SurfaceInfo(0, 1, 0, 1)]
        with aethermc.Engine.from_arrays(v1, t1, s1, vols1, surfs1, config=cfg) as eng:
            st = eng.stats()
            self.assertEqual(st.num_bvh_volumes, 0)
            self.assertAlmostEqual(eng.measure_volume(0) / (np.pi * r_1**2 * h_1), 1.0, places=9)
            self.assertAlmostEqual(eng.measure_area(0) / (2.0 * np.pi * r_1 * (r_1 + h_1)), 1.0, places=9)
            u_n, e1_n, e2_n = basis_from_axis(u_1)
            pts = p0_1 + rng.uniform(0.05, h_1 - 0.05, (2000, 1)) * u_n
            rad = rng.normal(size=(2000, 2))
            rad /= np.linalg.norm(rad, axis=1, keepdims=True)
            rad *= rng.uniform(0.0, r_1 * 0.99, (2000, 1))
            pts = pts + rad[:, :1] * e1_n + rad[:, 1:] * e2_n
            dirs = rng.normal(size=(2000, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            d, hs, _, _ = eng.ray_fire_batch(np.zeros(2000, dtype=np.int32), pts, dirs)
            self.assertEqual(int(np.sum(hs < 0)), 0)
            self.assertTrue(np.all(np.isfinite(d)))

        # 1b) Slender high-aspect-ratio (H/R = 400) tilted closed fuel-pin cylinder
        r_pin, h_pin = 0.5, 200.0
        v_pin, t_pin, _ = build_cyl_parts([40.0, -30.0, 10.0], [1.0, -1.0, 2.0], r_pin, h_pin, n_seg=48)
        s_pin = np.zeros(len(t_pin), dtype=np.int32)
        with aethermc.Engine.from_arrays(v_pin, t_pin, s_pin, vols1, surfs1, config=cfg) as eng:
            self.assertEqual(eng.stats().num_bvh_volumes, 0)
            self.assertAlmostEqual(eng.measure_volume(0) / (np.pi * r_pin**2 * h_pin), 1.0, places=9)

        # 2) Separate 3-face tilted cylinder (wall + 2 disks) & 4-face split half-cylinder
        for split in (False, True):
            p0_2 = np.array([15.0, -22.0, 9.0])
            u_2 = np.array([-2.0, 1.0, 3.0]) / np.sqrt(14.0)
            r_2, h_2 = 2.0, 18.0
            v2, t2, s2 = build_cyl_parts(p0_2, u_2, r_2, h_2, n_seg=48, split_halves=split)
            n_surf = 4 if split else 3
            vols2 = [aethermc.VolumeInfo(0, 1, "fuel"), aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True)]
            surfs2 = [aethermc.SurfaceInfo(i, i + 1, 0, 1) for i in range(n_surf)]
            with aethermc.Engine.from_arrays(v2, t2, s2, vols2, surfs2, config=cfg) as eng:
                self.assertEqual(eng.stats().num_bvh_volumes, 0, f"Expected full distillation (split={split})")
                self.assertAlmostEqual(eng.measure_volume(0) / (np.pi * r_2**2 * h_2), 1.0, places=9)
                area_sum = sum(eng.measure_area(i) for i in range(n_surf))
                self.assertAlmostEqual(area_sum / (2.0 * np.pi * r_2 * (r_2 + h_2)), 1.0, places=9)

                u_n, e1_n, e2_n = basis_from_axis(u_2)
                # Stress seam corners (z=0/h, split axial seams phi=0/pi, and interior random rays)
                pts = p0_2 + rng.uniform(0.01, h_2 - 0.01, (3000, 1)) * u_n
                rad = rng.normal(size=(3000, 2))
                rad /= np.linalg.norm(rad, axis=1, keepdims=True)
                rad *= rng.uniform(0.0, r_2 * 0.999, (3000, 1))
                pts = pts + rad[:, :1] * e1_n + rad[:, 1:] * e2_n
                dirs = rng.normal(size=(3000, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                d, hs, _, _ = eng.ray_fire_batch(np.zeros(3000, dtype=np.int32), pts, dirs)
                self.assertEqual(int(np.sum(hs < 0)), 0)
                self.assertTrue(np.all(np.isfinite(d)))
                # Explicitly shoot rays straight through split seams phi=0 and phi=pi at multiple z
                for zt in (0.5, 9.0, 17.5):
                    for ph in (0.0, np.pi):
                        dir_s = np.cos(ph) * e1_n + np.sin(ph) * e2_n
                        hit = eng.ray_fire(0, p0_2 + zt * u_n, dir_s)
                        self.assertAlmostEqual(hit.dist, r_2, places=9)
                        nrm = eng.get_normal(hit.surf_idx, p0_2 + zt * u_n + hit.dist * dir_s)
                        self.assertAlmostEqual(float(np.dot(nrm, dir_s)), 1.0, places=9)

        # 3) Off-axis tilted hollow annular tube (separate outer wall + inner wall + 2 annular caps)
        p0_3 = np.array([35.0, -40.0, 12.0])
        u_3 = np.array([2.0, -1.0, 2.0]) / 3.0
        rin_3, rout_3, h_3 = 1.5, 3.0, 25.0
        va, ta, sa = build_annular_tube(p0_3, u_3, rin_3, rout_3, h_3, n_seg=48)
        vols3 = [
            aethermc.VolumeInfo(0, 1, "void"),
            aethermc.VolumeInfo(1, 2, "steel"),
            aethermc.VolumeInfo(2, 3, "void", is_implicit_complement=True),
        ]
        # Make an explicit closed inner bore cylinder caps for bore volume? Notice ri_b/ri_t need inner bore end caps
        # so bore(0) is closed! Add bore bottom/top cap disks as surf 4, 5 between bore(0) and outer(2):
        u_n, e1_n, e2_n = basis_from_axis(u_3)
        n_v_base = len(va)
        c_verts = [p0_3.copy(), p0_3 + h_3 * u_n]
        c_tris, c_sids = [], []
        for k in range(48):
            kn = (k + 1) % 48
            c_tris.append([n_v_base, 4 * kn, 4 * k]); c_sids.append(4)
            c_tris.append([n_v_base + 1, 4 * k + 1, 4 * kn + 1]); c_sids.append(5)
        va_all = np.vstack([va, np.asarray(c_verts, dtype=np.float64)])
        ta_all = np.vstack([ta, np.asarray(c_tris, dtype=np.int32)])
        sa_all = np.concatenate([sa, np.asarray(c_sids, dtype=np.int32)])
        surfs3 = [
            aethermc.SurfaceInfo(0, 1, 1, 2),  # outer barrel: tube <-> outer
            aethermc.SurfaceInfo(1, 2, 1, 0),  # inner barrel: tube <-> bore
            aethermc.SurfaceInfo(2, 3, 1, 2),  # bottom annulus: tube <-> outer
            aethermc.SurfaceInfo(3, 4, 1, 2),  # top annulus: tube <-> outer
            aethermc.SurfaceInfo(4, 5, 0, 2),  # bottom bore cap: bore <-> outer
            aethermc.SurfaceInfo(5, 6, 0, 2),  # top bore cap: bore <-> outer
        ]
        with aethermc.Engine.from_arrays(va_all, ta_all, sa_all, vols3, surfs3, config=cfg) as eng:
            self.assertEqual(eng.stats().num_bvh_volumes, 0)
            vol_ann_exact = np.pi * (rout_3**2 - rin_3**2) * h_3
            self.assertAlmostEqual(eng.measure_volume(1) / vol_ann_exact, 1.0, places=9)
            self.assertAlmostEqual(eng.measure_volume(0) / (np.pi * rin_3**2 * h_3), 1.0, places=9)
            # Fire rays through annular tube from inside annulus & from bore across wall
            r_mid = 0.5 * (rin_3 + rout_3)
            angs = rng.uniform(0.0, 2.0 * np.pi, 2000)
            zt = rng.uniform(0.05, h_3 - 0.05, 2000)
            pts_ann = p0_3 + zt[:, None] * u_n + r_mid * (np.cos(angs)[:, None] * e1_n + np.sin(angs)[:, None] * e2_n)
            dirs_ann = rng.normal(size=(2000, 3)); dirs_ann /= np.linalg.norm(dirs_ann, axis=1, keepdims=True)
            d, hs, _, _ = eng.ray_fire_batch(np.ones(2000, dtype=np.int32), pts_ann, dirs_ann)
            self.assertEqual(int(np.sum(hs < 0)), 0)
            self.assertTrue(np.all(np.isfinite(d)))
            # Traverse bore -> inner barrel -> tube wall -> outer barrel
            rad_dir = e1_n
            pt_bore = p0_3 + 0.5 * h_3 * u_n
            h1 = eng.ray_fire(0, pt_bore, rad_dir)
            self.assertAlmostEqual(h1.dist, rin_3, places=9)
            self.assertEqual(h1.next_vol_idx, 1)
            h2 = eng.ray_fire(1, pt_bore + h1.dist * rad_dir, rad_dir)
            self.assertAlmostEqual(h2.dist, rout_3 - rin_3, places=9)
            self.assertEqual(h2.next_vol_idx, 2)

        # 4) Negative safety: multi-face hex pipe & broken cap-mated barrel must stay faceted
        v_hex, t_hex, s_hex = build_cyl_parts([5.0, 6.0, 7.0], [1.0, 1.0, 1.0], 2.0, 20.0, n_seg=6)
        vols_h = [aethermc.VolumeInfo(0, 1, "fuel"), aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True)]
        surfs_h = [aethermc.SurfaceInfo(i, i + 1, 0, 1) for i in range(3)]
        with aethermc.Engine.from_arrays(v_hex, t_hex, s_hex, vols_h, surfs_h, config=cfg) as eng:
            self.assertGreater(eng.stats().num_bvh_volumes + eng.stats().num_convex_volumes, 0)
            hex_v = 0.5 * 6 * (2.0**2) * np.sin(2.0 * np.pi / 6) * 20.0
            self.assertAlmostEqual(eng.measure_volume(0) / hex_v, 1.0, places=9)

        # Skewed cap forces cap to stay FREEFORM -> seam closure must reject the barrel too!
        v_bad, t_bad, s_bad = build_cyl_parts([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, 10.0, n_seg=48)
        v_bad[0, 2] -= 1.0  # cone-shaped cap (non-planar -> fails DISK -> barrel must fall back!)
        with aethermc.Engine.from_arrays(v_bad, t_bad, s_bad, vols_h, surfs_h, config=cfg) as eng:
            self.assertEqual(eng.stats().num_bvh_volumes, 2)
            poly_a = 0.5 * 48 * (2.0**2) * np.sin(2.0 * np.pi / 48)
            self.assertAlmostEqual(eng.measure_volume(0) / (poly_a * (10.0 + 1.0 / 3.0)), 1.0, places=9)

    def test_quadpack8_ncbvh8_bitexact_faceted_parity(self):
        """QuadPack8 + NC-BVH8 matches brute-force faceted traversal to 0 mismatches."""
        v, t = _make_uv_sphere(0.0, 0.0, 0.0, 5.0, n_lat=18, n_lon=28)
        vols = [
            aethermc.VolumeInfo(0, 1, "pebble"),
            aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
        ]
        surfs = [aethermc.SurfaceInfo(0, 1, 0, 1)]
        sids = np.zeros(len(t), dtype=np.int32)

        cfg_bvh = aethermc.Config(enable_analytic_surfaces=False, enable_csdf=False, enable_bvh8=True)
        cfg_ref = aethermc.Config(enable_analytic_surfaces=False, enable_csdf=False, enable_bvh8=False)

        with (
            aethermc.Engine.from_arrays(v, t, sids, vols, surfs, config=cfg_bvh) as eng_bvh,
            aethermc.Engine.from_arrays(v, t, sids, vols, surfs, config=cfg_ref) as eng_ref,
        ):
            rng = np.random.default_rng(42)
            # Random interior points inside R=4.2
            pts = rng.normal(size=(2000, 3))
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            pts *= rng.uniform(0.0, 4.2, size=(2000, 1))
            dirs = rng.normal(size=(2000, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            vids = np.zeros(2000, dtype=np.int32)

            d1, s1, n1, t1 = eng_bvh.ray_fire_batch(vids, pts, dirs)
            d2, s2, n2, t2 = eng_ref.ray_fire_batch(vids, pts, dirs)
            self.assertTrue(np.array_equal(s1, s2))
            self.assertTrue(np.array_equal(n1, n2))
            self.assertTrue(np.array_equal(t1, t2))
            self.assertLess(float(np.max(np.abs(d1 - d2))), 1e-13)

    def test_normal_cone_grazing_rays_no_misses(self):
        """Near-tangent exiting rays on curved paired quads must never be culled by NC-BVH8."""
        def make_icosphere(sub: int, r: float):
            p = (1.0 + np.sqrt(5.0)) / 2.0
            v = [
                np.array(x, dtype=np.float64)
                for x in [
                    (-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0),
                    (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p),
                    (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1),
                ]
            ]
            v = [x / np.linalg.norm(x) for x in v]
            f = [
                (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
                (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
                (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
                (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
            ]
            for _ in range(sub):
                cache, nf = {}, []
                def mid(a: int, b: int) -> int:
                    k = (min(a, b), max(a, b))
                    if k not in cache:
                        m = v[a] + v[b]
                        v.append(m / np.linalg.norm(m))
                        cache[k] = len(v) - 1
                    return cache[k]
                for a, b, c in f:
                    ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                    nf.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
                f = nf
            return np.asarray(v, dtype=np.float64) * r, np.asarray(f, dtype=np.int32)

        cfg_bvh = aethermc.Config(enable_analytic_surfaces=False, enable_csdf=False, enable_bvh8=True)
        cfg_ref = aethermc.Config(enable_analytic_surfaces=False, enable_csdf=False, enable_bvh8=False)
        vols = [
            aethermc.VolumeInfo(0, 1, "fuel"),
            aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
        ]
        surfs = [aethermc.SurfaceInfo(0, 1, 0, 1)]

        for sub in (3, 4):
            verts, tris = make_icosphere(sub=sub, r=100.0)
            sids = np.zeros(len(tris), dtype=np.int32)
            p0, p1, p2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
            cens = (p0 + p1 + p2) / 3.0
            nrms = np.cross(p1 - p0, p2 - p0)
            nrms /= np.linalg.norm(nrms, axis=1, keepdims=True)
            t1 = p1 - p0
            t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
            t2 = np.cross(nrms, t1)

            orgs_l, dirs_l = [], []
            for eps_deg in (0.02, 0.08, 0.2, 0.5):
                se, ce = np.sin(np.deg2rad(eps_deg)), np.cos(np.deg2rad(eps_deg))
                for az in np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False):
                    dirs_l.append(ce * (np.cos(az) * t1 + np.sin(az) * t2) + se * nrms)
                    orgs_l.append(cens - 0.002 * nrms)
            orgs = np.vstack(orgs_l)
            dirs = np.vstack(dirs_l)
            vids = np.zeros(len(orgs), dtype=np.int32)

            with (
                aethermc.Engine.from_arrays(verts, tris, sids, vols, surfs, config=cfg_bvh) as eng_bvh,
                aethermc.Engine.from_arrays(verts, tris, sids, vols, surfs, config=cfg_ref) as eng_ref,
            ):
                d_bvh, s_bvh, _, _ = eng_bvh.ray_fire_batch(vids, orgs, dirs)
                d_ref, s_ref, _, _ = eng_ref.ray_fire_batch(vids, orgs, dirs)
                self.assertTrue(np.array_equal(s_bvh, s_ref), f"Surface mismatch on sub={sub}")
                self.assertLess(float(np.max(np.abs(d_bvh - d_ref))), 1e-10, f"Distance mismatch on sub={sub}")


class TestAetherMCSTL(unittest.TestCase):
    def test_binary_ascii_stitching_and_graveyard(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Inverted binary STL + touching ASCII STL
            v1, t1 = _make_box(-1, 1, -1, 1, -1, 1, invert=True)
            v2, t2 = _make_box(1, 3, -1, 1, -1, 1, invert=False)
            p1, p2 = td / "fuel.stl", td / "refl.stl"
            aethermc.write_stl_binary(p1, v1, t1)
            _write_ascii_stl(p2, v2, t2)

            with aethermc.from_stl({"uo2": p1, "graphite": p2}, auto_graveyard=True) as eng:
                self.assertEqual(eng.num_volumes, 4)
                self.assertAlmostEqual(eng.measure_volume(0), 8.0, places=5)
                self.assertAlmostEqual(eng.measure_volume(1), 8.0, places=5)
                # Shared interface at x = 1 must stitch directly into vol 1!
                h = eng.ray_fire(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
                self.assertAlmostEqual(h.dist, 1.0, places=5)
                self.assertEqual(h.next_vol_idx, 1)

    def test_length_multiplier_and_load_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cube_mm.stl"
            v, t = _make_box(-10, 10, -10, 10, -10, 10)
            aethermc.write_stl_binary(p, v, t)
            # Convert mm -> cm via length_multiplier=0.1
            with aethermc.load(p, material="steel", length_multiplier=0.1) as eng:
                self.assertAlmostEqual(eng.measure_volume(0), 8.0, places=5)
                h = eng.ray_fire(0, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
                self.assertAlmostEqual(h.dist, 1.0, places=5)


class TestAetherMCH5M(unittest.TestCase):
    def test_optional_bench_h5m_models(self):
        models_dir = Path(os.environ.get("AETHERMC_MODELS_DIR", Path(__file__).resolve().parent.parent / "bench_models"))
        h5m_files = sorted(models_dir.glob("*.h5m")) if models_dir.is_dir() else []
        if not h5m_files:
            self.skipTest("No generated .h5m benchmark models found in bench_models/")

        rng = np.random.default_rng(123)
        for fp in h5m_files:
            with aethermc.from_h5m(fp) as eng:
                st = eng.stats()
                self.assertGreater(st.num_volumes, 0)
                self.assertGreater(st.num_unique_tris, 0)
                # Verify 5,000 random interior rays have zero misses
                bmins, bmaxs = [], []
                for v in eng.volumes:
                    if not v.is_implicit_complement and not v.is_graveyard:
                        mn, mx = eng.volume_bbox(v.vol_idx)
                        if np.all(np.isfinite(mn)):
                            bmins.append(mn); bmaxs.append(mx)
                gmin, gmax = np.min(bmins, axis=0), np.max(bmaxs, axis=0)
                pts = rng.uniform(gmin, gmax, size=(5000, 3))
                mu = rng.uniform(-1.0, 1.0, size=5000)
                phi = rng.uniform(0.0, 2.0 * np.pi, size=5000)
                s = np.sqrt(np.maximum(0.0, 1.0 - mu * mu))
                dirs = np.column_stack([s * np.cos(phi), s * np.sin(phi), mu])
                vols = eng.find_volume_batch(pts, dirs)
                valid = (vols >= 0) & np.array([
                    not eng.volumes[v].is_implicit_complement and not eng.volumes[v].is_graveyard
                    for v in vols
                ])
                dists, surfs, _, _ = eng.ray_fire_batch(vols[valid], pts[valid], dirs[valid])
                self.assertEqual(int(np.sum(surfs < 0)), 0, f"Missed ray in {fp.name}")
                self.assertTrue(np.all(np.isfinite(dists)))

    def test_h5m_implicit_complement_comp_material(self):
        import h5py

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ic_comp.h5m"
            v, t = _make_box(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            # Handles: nodes 1..8, tris 9..20, sets 21..25 (vol, gy, surf, grp_gy, grp_comp)
            with h5py.File(p, "w") as f:
                tstt = f.create_group("tstt")
                nodes = tstt.create_group("nodes")
                coords = nodes.create_dataset("coordinates", data=v)
                coords.attrs["start_id"] = np.uint64(1)

                elems = tstt.create_group("elements")
                tri3 = elems.create_group("Tri3")
                conn = tri3.create_dataset("connectivity", data=(t.astype(np.uint64) + 1))
                conn.attrs["start_id"] = np.uint64(9)

                sets = tstt.create_group("sets")
                # sets: 21=vol1, 22=gy, 23=surf1 (missing bwd -> triggers implicit complement), 24=mat:Graveyard, 25=mat:water_comp
                contents = np.concatenate([np.arange(9, 21, dtype=np.uint64), np.array([22, 22], dtype=np.uint64)])
                s_list = np.array([
                    [-1, -1, -1, 0],
                    [-1, -1, -1, 0],
                    [11, -1, -1, 0],
                    [12, -1, -1, 0],
                    [13, -1, -1, 0],
                ], dtype=np.int64)
                ds_list = sets.create_dataset("list", data=s_list)
                ds_list.attrs["start_id"] = np.uint64(21)
                sets.create_dataset("contents", data=contents)

                tags = tstt.create_group("tags")
                gd = tags.create_group("GEOM_DIMENSION")
                gd.create_dataset("id_list", data=np.array([21, 22, 23], dtype=np.uint64))
                gd.create_dataset("values", data=np.array([3, 3, 2], dtype=np.int32))

                gid = tags.create_group("GLOBAL_ID")
                gid.create_dataset("id_list", data=np.array([21, 22, 23], dtype=np.uint64))
                gid.create_dataset("values", data=np.array([1, 2, 1], dtype=np.int32))

                cat = tags.create_group("CATEGORY")
                cat.create_dataset("id_list", data=np.array([21, 22, 23, 24, 25], dtype=np.uint64))
                cat.create_dataset("values", data=np.array([b"Volume", b"Volume", b"Surface", b"Group", b"Group"], dtype="S32"))

                nm = tags.create_group("NAME")
                nm.create_dataset("id_list", data=np.array([24, 25], dtype=np.uint64))
                nm.create_dataset("values", data=np.array([b"mat:Graveyard", b"mat:water_comp"], dtype="S32"))

                s2 = tags.create_group("GEOM_SENSE_2")
                s2.create_dataset("id_list", data=np.array([23], dtype=np.uint64))
                s2.create_dataset("values", data=np.array([[21, 0]], dtype=np.uint64))

            _, _, _, volumes, _ = aethermc.load_h5m_arrays(p)
            ic_vols = [vol for vol in volumes if vol.is_implicit_complement]
            self.assertEqual(len(ic_vols), 1)
            self.assertEqual(ic_vols[0].material, "water")
            gy_vols = [vol for vol in volumes if vol.is_graveyard]
            self.assertEqual(len(gy_vols), 1)
            self.assertEqual(gy_vols[0].material, "graveyard")

    def test_h5m_dense_geom_sense_2_cpp_and_python(self):
        import ctypes
        import h5py

        lib_path = Path(__file__).resolve().parent.parent / "build" / "libaethermc.so"

        def write_dense_sense2(path: Path, as_array_type: bool) -> None:
            v, t = _make_box(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            with h5py.File(path, "w") as f:
                tstt = f.create_group("tstt")
                ds_c = tstt.create_dataset("nodes/coordinates", data=v)
                ds_c.attrs["start_id"] = np.uint64(1)
                ds_t = tstt.create_dataset("elements/Tri3/connectivity", data=(t.astype(np.uint64) + 1))
                ds_t.attrs["start_id"] = np.uint64(9)
                # sets: 21=vol1, 22=vol2, 23=surf1 (between 21 and 22)
                s_list = np.array([[-1, -1, -1, 0], [-1, -1, -1, 0], [11, -1, -1, 0]], dtype=np.int64)
                ds_l = tstt.create_dataset("sets/list", data=s_list)
                ds_l.attrs["start_id"] = np.uint64(21)
                tstt.create_dataset("sets/contents", data=np.arange(9, 21, dtype=np.uint64))

                sense_data = np.array([[0, 0], [0, 0], [21, 22]], dtype=np.uint64)
                if as_array_type:
                    dt = h5py.h5t.array_create(h5py.h5t.STD_U64LE, (2,))
                    sp = h5py.h5s.create_simple((3,))
                    gid = h5py.h5g.create(f.id, b"tstt/sets/tags")
                    ds = h5py.h5d.create(gid, b"GEOM_SENSE_2", dt, sp)
                    ds.write(h5py.h5s.ALL, h5py.h5s.ALL, sense_data, mtype=dt)
                    ds.close()
                    gid.close()
                else:
                    tstt.create_dataset("sets/tags/GEOM_SENSE_2", data=sense_data)

                tstt.create_dataset("tags/GEOM_DIMENSION/id_list", data=np.array([21, 22, 23], dtype=np.uint64))
                tstt.create_dataset("tags/GEOM_DIMENSION/values", data=np.array([3, 3, 2], dtype=np.int32))
                tstt.create_dataset("tags/GLOBAL_ID/id_list", data=np.array([21, 22, 23], dtype=np.uint64))
                tstt.create_dataset("tags/GLOBAL_ID/values", data=np.array([1, 2, 1], dtype=np.int32))
                tstt.create_dataset("tags/CATEGORY/id_list", data=np.array([21, 22, 23], dtype=np.uint64))
                tstt.create_dataset("tags/CATEGORY/values", data=np.array([b"Volume", b"Volume", b"Surface"], dtype="S32"))

        with tempfile.TemporaryDirectory() as td:
            for as_array in (False, True):
                p = Path(td) / f"dense_{int(as_array)}.h5m"
                write_dense_sense2(p, as_array)

                # Python reader
                _, _, _, _, surfs = aethermc.load_h5m_arrays(p)
                self.assertEqual(surfs[0].fwd_vol_idx, 0)
                self.assertEqual(surfs[0].bwd_vol_idx, 1)

                # C++ reader (if built with libaethermc.so)
                if lib_path.exists():
                    lib = ctypes.CDLL(str(lib_path))
                    lib.aethermc_create.argtypes = [ctypes.c_void_p]
                    lib.aethermc_create.restype = ctypes.c_void_p
                    lib.aethermc_destroy.argtypes = [ctypes.c_void_p]
                    lib.aethermc_load_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
                    lib.aethermc_load_file.restype = ctypes.c_int32
                    lib.aethermc_next_volume.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
                    lib.aethermc_next_volume.restype = ctypes.c_int32

                    eng = lib.aethermc_create(None)
                    try:
                        if lib.aethermc_load_file(eng, str(p).encode(), 1.0) == 1:
                            self.assertEqual(lib.aethermc_next_volume(eng, 0, 0), 1)
                            self.assertEqual(lib.aethermc_next_volume(eng, 0, 1), 0)
                    finally:
                        lib.aethermc_destroy(eng)

    def test_h5m_graveyard_exact_match(self):
        import ctypes
        import h5py

        lib_path = Path(__file__).resolve().parent.parent / "build" / "libaethermc.so"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gy_match.h5m"
            v, t = _make_box(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            # sets: 21=vol1 (mat:not_graveyard), 22=vol2 (mat:Graveyard), 23=surf1 (between 21 and 22),
            #       24=surf2 (on 21 only, no graveyard), 25=group(mat:not_graveyard)->[21], 26=group(mat:Graveyard)->[22]
            with h5py.File(p, "w") as f:
                tstt = f.create_group("tstt")
                ds_c = tstt.create_dataset("nodes/coordinates", data=v)
                ds_c.attrs["start_id"] = np.uint64(1)
                ds_t = tstt.create_dataset("elements/Tri3/connectivity", data=(t.astype(np.uint64) + 1))
                ds_t.attrs["start_id"] = np.uint64(9)

                contents = np.concatenate([
                    np.arange(9, 21, dtype=np.uint64),
                    np.arange(9, 21, dtype=np.uint64),
                    np.array([21, 22], dtype=np.uint64),
                ])
                s_list = np.array([
                    [-1, -1, -1, 0],  # 21 vol1
                    [-1, -1, -1, 0],  # 22 vol2
                    [11, -1, -1, 0],  # 23 surf1
                    [23, -1, -1, 0],  # 24 surf2
                    [24, -1, -1, 0],  # 25 grp not_graveyard
                    [25, -1, -1, 0],  # 26 grp Graveyard
                ], dtype=np.int64)
                ds_l = tstt.create_dataset("sets/list", data=s_list)
                ds_l.attrs["start_id"] = np.uint64(21)
                tstt.create_dataset("sets/contents", data=contents)

                tstt.create_dataset("tags/GEOM_DIMENSION/id_list", data=np.array([21, 22, 23, 24], dtype=np.uint64))
                tstt.create_dataset("tags/GEOM_DIMENSION/values", data=np.array([3, 3, 2, 2], dtype=np.int32))
                tstt.create_dataset("tags/GLOBAL_ID/id_list", data=np.array([21, 22, 23, 24], dtype=np.uint64))
                tstt.create_dataset("tags/GLOBAL_ID/values", data=np.array([1, 2, 1, 2], dtype=np.int32))
                tstt.create_dataset("tags/CATEGORY/id_list", data=np.array([21, 22, 23, 24, 25, 26], dtype=np.uint64))
                tstt.create_dataset("tags/CATEGORY/values", data=np.array(
                    [b"Volume", b"Volume", b"Surface", b"Surface", b"Group", b"Group"], dtype="S32"
                ))
                tstt.create_dataset("tags/NAME/id_list", data=np.array([25, 26], dtype=np.uint64))
                tstt.create_dataset("tags/NAME/values", data=np.array([b"mat:not_graveyard", b"mat:Graveyard"], dtype="S32"))
                tstt.create_dataset("tags/GEOM_SENSE_2/id_list", data=np.array([23, 24], dtype=np.uint64))
                dt_s2 = h5py.h5t.array_create(h5py.h5t.STD_U64LE, (2,))
                sp_s2 = h5py.h5s.create_simple((2,))
                gid_s2 = h5py.h5g.open(f.id, b"tstt/tags/GEOM_SENSE_2")
                ds_s2 = h5py.h5d.create(gid_s2, b"values", dt_s2, sp_s2)
                ds_s2.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([[21, 22], [21, 0]], dtype=np.uint64), mtype=dt_s2)
                ds_s2.close()
                gid_s2.close()

            _, _, _, vols, surfs = aethermc.load_h5m_arrays(p)
            self.assertEqual(vols[0].material, "not_graveyard")
            self.assertFalse(vols[0].is_graveyard)
            self.assertEqual(vols[1].material, "graveyard")
            self.assertTrue(vols[1].is_graveyard)
            self.assertEqual(surfs[0].boundary_condition, aethermc.BoundaryCondition.VACUUM)
            self.assertEqual(surfs[1].boundary_condition, aethermc.BoundaryCondition.TRANSMISSION)

            if lib_path.exists():
                lib = ctypes.CDLL(str(lib_path))
                lib.aethermc_create.argtypes = [ctypes.c_void_p]
                lib.aethermc_create.restype = ctypes.c_void_p
                lib.aethermc_destroy.argtypes = [ctypes.c_void_p]
                lib.aethermc_load_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
                lib.aethermc_load_file.restype = ctypes.c_int32
                lib.aethermc_volume_material.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                lib.aethermc_volume_material.restype = ctypes.c_char_p
                lib.aethermc_volume_is_graveyard.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                lib.aethermc_volume_is_graveyard.restype = ctypes.c_int32
                lib.aethermc_surface_bc.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                lib.aethermc_surface_bc.restype = ctypes.c_uint8

                eng = lib.aethermc_create(None)
                try:
                    if lib.aethermc_load_file(eng, str(p).encode(), 1.0) == 1:
                        self.assertEqual(lib.aethermc_volume_material(eng, 0).decode(), "not_graveyard")
                        self.assertEqual(lib.aethermc_volume_is_graveyard(eng, 0), 0)
                        self.assertEqual(lib.aethermc_volume_material(eng, 1).decode(), "graveyard")
                        self.assertEqual(lib.aethermc_volume_is_graveyard(eng, 1), 1)
                        self.assertEqual(lib.aethermc_surface_bc(eng, 0), int(aethermc.BoundaryCondition.VACUUM))
                        self.assertEqual(lib.aethermc_surface_bc(eng, 1), int(aethermc.BoundaryCondition.TRANSMISSION))
                finally:
                    lib.aethermc_destroy(eng)

    def test_h5m_rejects_unknown_boundary_and_preserves_missing_material(self):
        import ctypes
        import h5py

        lib_path = Path(__file__).resolve().parent.parent / "build" / "libaethermc.so"

        def write_h5m(path: Path, bc_name: bytes, vol1_mat: bytes | None) -> None:
            v, t = _make_box(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            with h5py.File(path, "w") as f:
                tstt = f.create_group("tstt")
                ds_c = tstt.create_dataset("nodes/coordinates", data=v)
                ds_c.attrs["start_id"] = np.uint64(1)
                ds_t = tstt.create_dataset("elements/Tri3/connectivity", data=(t.astype(np.uint64) + 1))
                ds_t.attrs["start_id"] = np.uint64(9)

                # sets: 21=vol1, 22=surf1 (bwd=0 -> implicit complement), 23=bc group, optional 24=mat group
                contents = list(range(9, 21)) + [22]
                s_rows = [[-1, -1, -1, 0], [11, -1, -1, 0], [12, -1, -1, 0]]
                cat_ids = [21, 22, 23]
                cat_vals = [b"Volume", b"Surface", b"Group"]
                name_ids = [23]
                name_vals = [bc_name]
                if vol1_mat is not None:
                    contents.append(21)
                    s_rows.append([13, -1, -1, 0])
                    cat_ids.append(24)
                    cat_vals.append(b"Group")
                    name_ids.append(24)
                    name_vals.append(vol1_mat)

                ds_l = tstt.create_dataset("sets/list", data=np.array(s_rows, dtype=np.int64))
                ds_l.attrs["start_id"] = np.uint64(21)
                tstt.create_dataset("sets/contents", data=np.array(contents, dtype=np.uint64))

                tstt.create_dataset("tags/GEOM_DIMENSION/id_list", data=np.array([21, 22], dtype=np.uint64))
                tstt.create_dataset("tags/GEOM_DIMENSION/values", data=np.array([3, 2], dtype=np.int32))
                tstt.create_dataset("tags/GLOBAL_ID/id_list", data=np.array([21, 22], dtype=np.uint64))
                tstt.create_dataset("tags/GLOBAL_ID/values", data=np.array([1, 1], dtype=np.int32))
                tstt.create_dataset("tags/CATEGORY/id_list", data=np.array(cat_ids, dtype=np.uint64))
                tstt.create_dataset("tags/CATEGORY/values", data=np.array(cat_vals, dtype="S32"))
                tstt.create_dataset("tags/NAME/id_list", data=np.array(name_ids, dtype=np.uint64))
                tstt.create_dataset("tags/NAME/values", data=np.array(name_vals, dtype="S32"))
                tstt.create_dataset("tags/GEOM_SENSE_2/id_list", data=np.array([22], dtype=np.uint64))
                dt_s2 = h5py.h5t.array_create(h5py.h5t.STD_U64LE, (2,))
                sp_s2 = h5py.h5s.create_simple((1,))
                gid_s2 = h5py.h5g.open(f.id, b"tstt/tags/GEOM_SENSE_2")
                ds_s2 = h5py.h5d.create(gid_s2, b"values", dt_s2, sp_s2)
                ds_s2.write(h5py.h5s.ALL, h5py.h5s.ALL, np.array([[21, 0]], dtype=np.uint64), mtype=dt_s2)
                ds_s2.close()
                gid_s2.close()

        with tempfile.TemporaryDirectory() as td:
            p_bad = Path(td) / "bad_bc.h5m"
            p_nomat = Path(td) / "no_mat.h5m"
            p_void = Path(td) / "explicit_void.h5m"
            write_h5m(p_bad, b"boundary:periodic", b"mat:fuel")
            write_h5m(p_nomat, b"boundary:reflective", None)
            write_h5m(p_void, b"boundary:transmission", b"mat:void")

            with self.assertRaises(ValueError):
                aethermc.load_h5m_arrays(p_bad)

            _, _, _, vols_nomat, surfs_nomat = aethermc.load_h5m_arrays(p_nomat)
            self.assertEqual(vols_nomat[0].material, "")
            self.assertEqual(vols_nomat[1].material, "void")
            self.assertTrue(vols_nomat[1].is_implicit_complement)
            self.assertEqual(surfs_nomat[0].boundary_condition, aethermc.BoundaryCondition.REFLECTIVE)

            _, _, _, vols_void, surfs_void = aethermc.load_h5m_arrays(p_void)
            self.assertEqual(vols_void[0].material, "void")
            self.assertEqual(surfs_void[0].boundary_condition, aethermc.BoundaryCondition.TRANSMISSION)

            if lib_path.exists():
                lib = ctypes.CDLL(str(lib_path))
                lib.aethermc_create.argtypes = [ctypes.c_void_p]
                lib.aethermc_create.restype = ctypes.c_void_p
                lib.aethermc_destroy.argtypes = [ctypes.c_void_p]
                lib.aethermc_load_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
                lib.aethermc_load_file.restype = ctypes.c_int32
                lib.aethermc_volume_material.argtypes = [ctypes.c_void_p, ctypes.c_int32]
                lib.aethermc_volume_material.restype = ctypes.c_char_p

                eng = lib.aethermc_create(None)
                try:
                    self.assertEqual(lib.aethermc_load_file(eng, str(p_bad).encode(), 1.0), 0)
                    self.assertEqual(lib.aethermc_load_file(eng, str(p_nomat).encode(), 1.0), 1)
                    self.assertEqual(lib.aethermc_volume_material(eng, 0).decode(), "")
                    self.assertEqual(lib.aethermc_volume_material(eng, 1).decode(), "void")
                    self.assertEqual(lib.aethermc_load_file(eng, str(p_void).encode(), 1.0), 1)
                    self.assertEqual(lib.aethermc_volume_material(eng, 0).decode(), "void")
                finally:
                    lib.aethermc_destroy(eng)


class TestAetherMCTetMesh(unittest.TestCase):
    def test_box_tetmesh_and_exact_track_conservation(self):
        with aethermc.TetMesh.from_box((-5.0, -5.0, -5.0), (5.0, 5.0, 5.0), shape=(6, 6, 6)) as mesh:
            st = mesh.stats()
            self.assertEqual(st.num_tets, 6 * 6 * 6 * 6)
            self.assertAlmostEqual(st.total_volume, 1000.0, places=9)
            self.assertAlmostEqual(float(np.sum(mesh.volumes())), 1000.0, places=9)

            # Interior & exterior point location
            self.assertGreaterEqual(mesh.find_element([0.1, -0.2, 0.3]), 0)
            self.assertEqual(mesh.find_element([9.0, 0.0, 0.0]), -1)

            pts = np.array([[0.0, 0.0, 0.0], [4.5, -4.5, 4.5], [10.0, 0.0, 0.0]])
            tids = mesh.find_element_batch(pts)
            self.assertGreaterEqual(tids[0], 0)
            self.assertGreaterEqual(tids[1], 0)
            self.assertEqual(tids[2], -1)

            # Track crossing straight through the box
            c_tids, c_lens = mesh.track_segments([-8.0, 1.23, -2.45], [8.0, 1.23, -2.45])
            self.assertGreater(len(c_tids), 0)
            self.assertAlmostEqual(float(np.sum(c_lens)), 10.0, places=10)

    def test_amsh_vtk_and_h5m_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            with aethermc.TetMesh.from_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), shape=(3, 3, 3)) as mesh:
                p_amsh = td / "box.amsh"
                p_vtk = td / "box.vtk"
                p_h5m = td / "box.h5m"
                mesh.save_amsh(p_amsh)
                mesh.write_vtk(p_vtk, {"flux": np.linspace(1.0, 2.0, mesh.num_tets)})
                mesh.save_h5m(p_h5m)

                for path in (p_amsh, p_vtk, p_h5m):
                    with aethermc.TetMesh.from_file(path) as m2:
                        self.assertEqual(m2.num_tets, mesh.num_tets)
                        self.assertAlmostEqual(m2.stats().total_volume, 8.0, places=9)

    def test_validation_and_corrupt_binary_headers(self):
        """Reject malformed array shapes/indices and truncated or inflated .amc/.amsh files."""
        import struct

        v, t = _make_box(-1, 1, -1, 1, -1, 1)
        vols = [
            aethermc.VolumeInfo(0, 1, "fuel"),
            aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
        ]
        surfs = [aethermc.SurfaceInfo(0, 1, 0, 1, aethermc.BoundaryCondition.VACUUM)]
        tsurf = np.zeros(len(t), dtype=np.int32)

        with self.assertRaises(ValueError):
            aethermc.Engine.from_arrays(v, np.array([[0, 1, 999]], dtype=np.int32), np.array([0], dtype=np.int32), vols, surfs)
        with self.assertRaises(ValueError):
            aethermc.Engine.from_arrays(v, t, np.full(len(t), 99, dtype=np.int32), vols, surfs)
        with self.assertRaises(ValueError):
            aethermc.TetMesh.from_arrays(v[:4], np.array([[0, 1, 2, 99]], dtype=np.int32))

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p_amc = td / "valid.amc"
            aethermc.save_amc(p_amc, v, t, tsurf, vols, surfs)

            # Truncated .amc
            p_trunc = td / "trunc.amc"
            p_trunc.write_bytes(p_amc.read_bytes()[:40])
            with self.assertRaises(ValueError):
                aethermc.load_amc_arrays(p_trunc)

            # Corrupt material string length larger than remaining file
            raw = bytearray(p_amc.read_bytes())
            mat_hdr_pos = 28 + len(v) * 24 + len(t) * 16
            struct.pack_into("<I", raw, mat_hdr_pos + 6, 0x7FFFFFFF)
            p_bad_mlen = td / "bad_mlen.amc"
            p_bad_mlen.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                aethermc.load_amc_arrays(p_bad_mlen)
            with self.assertRaises(ValueError):
                aethermc.from_amc(p_bad_mlen)

            # Corrupt inflated .amsh
            p_bad_amsh = td / "bad.amsh"
            p_bad_amsh.write_bytes(b"AETHMSH1" + struct.pack("<II", 50000000, 1000))
            with self.assertRaises(RuntimeError):
                aethermc.TetMesh.from_file(p_bad_amsh)

            # Pure zero-triangle analytic .amc v2 roundtrip
            p_v2 = td / "pure_analytic.amc"
            v_empty = np.zeros((0, 3), dtype=np.float64)
            t_empty = np.zeros((0, 3), dtype=np.int32)
            ts_empty = np.zeros((0,), dtype=np.int32)
            vols_v2 = [
                aethermc.VolumeInfo(0, 1, "fuel"),
                aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
            ]
            surfs_v2 = [aethermc.SurfaceInfo(0, 1, 0, 1, aethermc.BoundaryCondition.VACUUM)]
            patches_v2 = [aethermc.AnalyticPatch(surf_idx=0, kind=aethermc.AnalyticKind.SPHERE, p0=(0.0, 0.0, 0.0), r=4.0)]
            aethermc.save_amc(p_v2, v_empty, t_empty, ts_empty, vols_v2, surfs_v2, analytic_patches=patches_v2)
            with aethermc.from_amc(p_v2, length_multiplier=0.5) as eng_v2:
                self.assertTrue(eng_v2.is_watertight)
                self.assertAlmostEqual(eng_v2.measure_volume(0), (4.0 / 3.0) * np.pi * 8.0, places=9)
                h2 = eng_v2.ray_fire(0, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
                self.assertAlmostEqual(h2.dist, 2.0, places=12)


if __name__ == "__main__":
    unittest.main()
