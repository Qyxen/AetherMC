#!/usr/bin/env python3
"""End-to-end integration tests for OpenMC built with native AetherMC support.

Zero MOAB, zero DAGMC, zero hardcoded system paths.
Configure via CLI flags or environment variables:
  - AETHERMC_OPENMC_BIN   (default: <repo>/build/openmc/bin/openmc)
  - AETHERMC_MODELS_DIR   (default: <repo>/bench_models)
  - OPENMC_CROSS_SECTIONS (required for continuous-energy transport tests)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OPENMC_BIN = REPO_ROOT / "build" / "openmc" / "bin" / "openmc"
DEFAULT_OPENMC_PY = REPO_ROOT / "build" / "openmc_src"
DEFAULT_MODELS_DIR = REPO_ROOT / "bench_models"
REFL_H5M = REPO_ROOT / "contrib" / "openmc" / "tests" / "regression_tests" / "dagmc" / "refl" / "dagmc.h5m"


def _write_binary_stl(path: Path, tris: np.ndarray) -> None:
    """Write an (N, 3, 3) triangle array to a binary STL file."""
    n = tris.shape[0]
    with open(path, "wb") as f:
        f.write(b"AetherMC test STL".ljust(80, b"\x00"))
        f.write(struct.pack("<I", n))
        for t in tris:
            e1 = t[1] - t[0]
            e2 = t[2] - t[0]
            nrm = np.cross(e1, e2)
            ln = np.linalg.norm(nrm)
            if ln > 0.0:
                nrm = nrm / ln
            f.write(struct.pack("<3f", *nrm.astype(np.float32)))
            for v in t:
                f.write(struct.pack("<3f", *v.astype(np.float32)))
            f.write(struct.pack("<H", 0))


def _icosphere_tris(radius: float, subdivisions: int = 3) -> np.ndarray:
    """Generate a watertight outward-oriented triangulated sphere of radius R."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    vlist = verts.tolist()
    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in mid_cache:
                p = 0.5 * (np.array(vlist[a]) + np.array(vlist[b]))
                p /= np.linalg.norm(p)
                mid_cache[key] = len(vlist)
                vlist.append(p.tolist())
            return mid_cache[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    v_arr = np.asarray(vlist, dtype=np.float64) * radius
    tris = np.empty((len(faces), 3, 3), dtype=np.float64)
    for i, (a, b, c) in enumerate(faces):
        t = v_arr[[a, b, c]]
        # Ensure outward orientation
        if np.dot(np.cross(t[1] - t[0], t[2] - t[0]), t.mean(axis=0)) < 0.0:
            t = t[[0, 2, 1]]
        tris[i] = t
    return tris


def _run_openmc(openmc_bin: Path, run_dir: Path, threads: int = 8) -> tuple[str, float | None, float | None, float | None]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    res = subprocess.run(
        [str(openmc_bin), "-s", str(threads)],
        cwd=run_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    out = res.stdout + "\n" + res.stderr
    if res.returncode != 0:
        raise AssertionError(f"OpenMC failed (rc={res.returncode}):\n{out}")

    keff, keff_err, rate = None, None, None
    m_k = re.search(r"Combined k-effective\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
    if m_k:
        keff, keff_err = float(m_k.group(1)), float(m_k.group(2))
    m_r = re.search(r"Calculation Rate \(active\)\s*=\s*([0-9.eE+-]+)\s*particles/second", out)
    if m_r:
        rate = float(m_r.group(1))
    return out, keff, keff_err, rate


class TestOpenMCIntegration(unittest.TestCase):
    openmc_bin: Path = DEFAULT_OPENMC_BIN
    models_dir: Path = DEFAULT_MODELS_DIR
    threads: int = min(16, os.cpu_count() or 4)

    @classmethod
    def setUpClass(cls):
        env_bin = os.environ.get("AETHERMC_OPENMC_BIN")
        if env_bin:
            cls.openmc_bin = Path(env_bin)
        env_models = os.environ.get("AETHERMC_MODELS_DIR")
        if env_models:
            cls.models_dir = Path(env_models)
        if not cls.openmc_bin.exists():
            raise unittest.SkipTest(
                f"OpenMC binary not found at {cls.openmc_bin}; run ./scripts/build_openmc.sh first."
            )

    def test_01_version_and_zero_moab_linkage(self):
        ver = subprocess.run(
            [str(self.openmc_bin), "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertIn("AetherMC support:      yes", ver)
        self.assertIn("DAGMC support:         no", ver)

        ldd_out = subprocess.run(
            ["ldd", str(self.openmc_bin)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.lower()
        self.assertIn("libaethermc", ldd_out)
        for forbidden in ("libmoab", "libdagmc", "libembree", "libdd"):
            self.assertNotIn(forbidden, ldd_out, f"Unexpected dependency {forbidden} linked!")

    def test_02_python_aether_universe_xml(self):
        if not (DEFAULT_OPENMC_PY / "openmc" / "aether.py").exists():
            self.skipTest("Staged OpenMC Python source not present")
        code = f"""
import sys
sys.path.insert(0, {str(DEFAULT_OPENMC_PY)!r})
import openmc
u = openmc.AetherMCUniverse({str(REFL_H5M)!r}, universe_id=7, auto_geom_ids=True)
g = openmc.Geometry(u)
elem = g.to_xml_element()
au = elem.find('aether_universe')
assert au is not None and au.get('id') == '7' and au.get('auto_geom_ids') == 'true'
assert 'fuel' in u.material_names
print('PY_OK', u.material_names, u.bounding_box)
"""
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("PY_OK", res.stdout)

    def test_02b_multigroup_transport_stl_refl_and_hybrid(self):
        """Zero-data multi-group OpenMC transport for STL->.amc, .h5m reflective BCs, and hybrid CSG+CAD (runs in CI!)."""
        try:
            import openmc
            import openmc.mgxs
            import aethermc
        except ImportError as exc:
            self.skipTest(f"openmc/aethermc Python packages not installed: {exc}")

        if not hasattr(openmc, "AetherMCUniverse"):
            self.skipTest("Patched openmc.AetherMCUniverse not installed in active Python")

        stl_refl_dir = REPO_ROOT / "examples" / "data" / "reflected_sphere"
        stl_hybrid = REPO_ROOT / "examples" / "data" / "hybrid_sphere" / "fuel_sphere.stl"
        if not (stl_refl_dir.exists() and stl_hybrid.exists()):
            self.skipTest("Example STL assets not present")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Build tiny 1-group MGXS HDF5 library (needs no external ENDF data)
            groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
            xs_list = []
            for name in ("fuel",):
                xs = openmc.XSdata(name, groups)
                xs.order = 0
                xs.set_total([0.35])
                xs.set_absorption([0.15])
                xs.set_fission([0.10])
                xs.set_nu_fission([0.25])
                xs.set_chi([1.0])
                xs.set_scatter_matrix([[[0.20]]])
                xs_list.append(xs)
            for name in ("water", "moderator"):
                xs = openmc.XSdata(name, groups)
                xs.order = 0
                xs.set_total([0.40])
                xs.set_absorption([0.02])
                xs.set_scatter_matrix([[[0.38]]])
                xs_list.append(xs)

            mg_lib = openmc.MGXSLibrary(groups)
            mg_lib.add_xsdatas(xs_list)
            mg_path = d / "mgxs.h5"
            mg_lib.export_to_hdf5(mg_path)

            fuel = openmc.Material(name="fuel")
            fuel.add_macroscopic("fuel")
            water = openmc.Material(name="water")
            water.add_macroscopic("water")
            mod = openmc.Material(name="moderator")
            mod.add_macroscopic("moderator")

            mats_fw = openmc.Materials([fuel, water])
            mats_fw.cross_sections = str(mg_path)
            mats_fm = openmc.Materials([fuel, mod])
            mats_fm.cross_sections = str(mg_path)

            settings = openmc.Settings()
            settings.energy_mode = "multi-group"
            settings.particles = 3000
            settings.batches = 25
            settings.inactive = 5
            settings.seed = 42
            settings.source = openmc.IndependentSource(space=openmc.stats.Point((0.0, 0.0, 0.0)))

            # 1) Pure STL -> .amc vs analytic CSG sphere
            eng = aethermc.from_stl(
                {"fuel": stl_refl_dir / "fuel.stl", "water": stl_refl_dir / "water.stl"},
                auto_orient=True,
                auto_graveyard=True,
            )
            amc_path = d / "reflected_sphere.amc"
            eng.export_amc(amc_path)

            ae_dir = d / "mg_stl"
            ae_dir.mkdir()
            openmc.Model(openmc.Geometry(openmc.AetherMCUniverse(amc_path)), mats_fw, settings).export_to_xml(ae_dir)
            out_ae, k_ae, err_ae, _ = _run_openmc(self.openmc_bin, ae_dir, self.threads)
            self.assertNotIn("lost", out_ae.lower())
            self.assertIsNotNone(k_ae)

            csg_dir = d / "mg_csg"
            csg_dir.mkdir()
            s1 = openmc.Sphere(r=12.0)
            s2 = openmc.Sphere(r=20.0, boundary_type="vacuum")
            openmc.Model(
                openmc.Geometry([openmc.Cell(fill=fuel, region=-s1), openmc.Cell(fill=water, region=+s1 & -s2)]),
                mats_fw,
                settings,
            ).export_to_xml(csg_dir)
            out_csg, k_csg, _, _ = _run_openmc(self.openmc_bin, csg_dir, self.threads)
            self.assertNotIn("lost", out_csg.lower())
            self.assertLess(abs(k_ae - k_csg), 0.02)

            # 2) Hybrid CSG + CAD (no CAD graveyard)
            eng_hyb = aethermc.from_stl({"fuel": stl_hybrid}, auto_orient=True, auto_graveyard=False)
            hyb_amc = d / "fuel_sphere.amc"
            eng_hyb.export_amc(hyb_amc)
            inner = -openmc.model.RectangularPrism(24.0, 24.0) & +openmc.ZPlane(-12.0) & -openmc.ZPlane(12.0)
            outer = (
                -openmc.model.RectangularPrism(36.0, 36.0, boundary_type="vacuum")
                & +openmc.ZPlane(-18.0, boundary_type="vacuum")
                & -openmc.ZPlane(18.0, boundary_type="vacuum")
            )
            hyb_dir = d / "mg_hybrid"
            hyb_dir.mkdir()
            openmc.Model(
                openmc.Geometry([
                    openmc.Cell(fill=openmc.AetherMCUniverse(hyb_amc, auto_geom_ids=True), region=inner),
                    openmc.Cell(fill=water, region=outer & ~inner),
                ]),
                mats_fw,
                settings,
            ).export_to_xml(hyb_dir)
            out_hyb, k_hyb, _, _ = _run_openmc(self.openmc_bin, hyb_dir, self.threads)
            self.assertNotIn("lost", out_hyb.lower())
            self.assertGreater(k_hyb, 0.8)

            # 3) Official OpenMC .h5m reflective CAD test
            if REFL_H5M.exists():
                refl_dir = d / "mg_refl"
                refl_dir.mkdir()
                s_refl = openmc.Settings()
                s_refl.energy_mode = "multi-group"
                s_refl.particles = 2000
                s_refl.batches = 20
                s_refl.inactive = 5
                s_refl.seed = 1
                s_refl.source = openmc.IndependentSource(space=openmc.stats.Box([-4, -4, -4], [4, 4, 4]))
                openmc.Model(
                    openmc.Geometry(openmc.AetherMCUniverse(REFL_H5M, auto_geom_ids=True)),
                    mats_fm,
                    s_refl,
                ).export_to_xml(refl_dir)
                out_refl, k_refl, _, _ = _run_openmc(self.openmc_bin, refl_dir, self.threads)
                self.assertNotIn("lost", out_refl.lower())
                self.assertGreater(k_refl, 1.0)
                print(
                    f"\n  [MGXS CI] STL->AMC k={k_ae:.4f} (CSG {k_csg:.4f}) | "
                    f"Hybrid k={k_hyb:.4f} | Refl .h5m k={k_refl:.4f} | 0 lost"
                )

    def test_02c_multigroup_aethermesh_unstructured_tally(self):
        """Zero-data multi-group OpenMC unstructured tet mesh tally (tracklength + collision, .amsh + .h5m + .vtk)."""
        try:
            import openmc
            import openmc.mgxs
            import aethermc
        except ImportError as exc:
            self.skipTest(f"openmc/aethermc Python packages not installed: {exc}")

        if not hasattr(openmc, "AetherMCUniverse"):
            self.skipTest("Patched openmc package not installed in active Python")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
            xs_fuel = openmc.XSdata("fuel", groups)
            xs_fuel.order = 0
            xs_fuel.set_total([0.35])
            xs_fuel.set_absorption([0.15])
            xs_fuel.set_fission([0.10])
            xs_fuel.set_nu_fission([0.25])
            xs_fuel.set_chi([1.0])
            xs_fuel.set_scatter_matrix([[[0.20]]])
            mg_lib = openmc.MGXSLibrary(groups)
            mg_lib.add_xsdatas([xs_fuel])
            mg_path = d / "mgxs.h5"
            mg_lib.export_to_hdf5(mg_path)

            fuel = openmc.Material(name="fuel")
            fuel.add_macroscopic("fuel")
            mats = openmc.Materials([fuel])
            mats.cross_sections = str(mg_path)

            s_outer = openmc.Sphere(r=12.0, boundary_type="vacuum")
            c_fuel = openmc.Cell(name="fuel", fill=fuel, region=-s_outer)
            geom = openmc.Geometry([c_fuel])

            settings = openmc.Settings()
            settings.energy_mode = "multi-group"
            settings.particles = 2000
            settings.batches = 10
            settings.inactive = 2
            settings.seed = 7
            settings.source = openmc.IndependentSource(space=openmc.stats.Point((0.0, 0.0, 0.0)))

            # Build tetrahedral mesh covering [-12, 12]^3 in .amsh, .vtk, and .h5m
            with aethermc.TetMesh.from_box((-12.0, -12.0, -12.0), (12.0, 12.0, 12.0), shape=(6, 6, 6)) as tm:
                p_amsh = d / "box.amsh"
                p_vtk = d / "box.vtk"
                p_h5m = d / "box.h5m"
                tm.save_amsh(p_amsh)
                tm.write_vtk(p_vtk)
                tm.save_h5m(p_h5m)
                n_tets = tm.num_tets

            # Test .amsh (auto-inferred library='aethermc'), .vtk, and .h5m with both tracklength & collision
            um_amsh = openmc.UnstructuredMesh(str(p_amsh))  # auto-inferred!
            self.assertEqual(um_amsh.library, "aethermc")
            um_amsh.output = True
            um_vtk = openmc.UnstructuredMesh(str(p_vtk), library="aethermc")
            um_h5m = openmc.UnstructuredMesh(str(p_h5m), library="aethermc")

            t_tl = openmc.Tally(name="mesh_tl")
            t_tl.filters = [openmc.MeshFilter(um_amsh)]
            t_tl.scores = ["flux", "fission"]
            t_tl.estimator = "tracklength"

            t_col = openmc.Tally(name="mesh_col")
            t_col.filters = [openmc.MeshFilter(um_vtk)]
            t_col.scores = ["flux"]
            t_col.estimator = "collision"

            t_h5m = openmc.Tally(name="mesh_h5m")
            t_h5m.filters = [openmc.MeshFilter(um_h5m)]
            t_h5m.scores = ["flux"]
            t_h5m.estimator = "tracklength"

            t_cell_tl = openmc.Tally(name="cell_tl")
            t_cell_tl.filters = [openmc.CellFilter([c_fuel])]
            t_cell_tl.scores = ["flux", "fission"]
            t_cell_tl.estimator = "tracklength"

            t_cell_col = openmc.Tally(name="cell_col")
            t_cell_col.filters = [openmc.CellFilter([c_fuel])]
            t_cell_col.scores = ["flux"]
            t_cell_col.estimator = "collision"

            run_dir = d / "run_umesh"
            run_dir.mkdir()
            openmc.Model(
                geom, mats, settings, openmc.Tallies([t_tl, t_col, t_h5m, t_cell_tl, t_cell_col])
            ).export_to_xml(run_dir)

            out, keff, _, _ = _run_openmc(self.openmc_bin, run_dir, self.threads)
            self.assertNotIn("lost", out.lower())
            self.assertIsNotNone(keff)

            # Auto-exported C++ VTK file must exist
            vtk_outs = list(run_dir.glob("tally_*.vtk"))
            self.assertTrue(len(vtk_outs) >= 1, "Expected native AetherMesh VTK tally output")

            with openmc.StatePoint(run_dir / "statepoint.10.h5") as sp:
                f_tl = sp.get_tally(name="mesh_tl").get_values(scores=["flux"]).ravel()
                f_h5m = sp.get_tally(name="mesh_h5m").get_values(scores=["flux"]).ravel()
                f_col = sp.get_tally(name="mesh_col").get_values(scores=["flux"]).ravel()
                c_tl = sp.get_tally(name="cell_tl").get_values(scores=["flux"]).sum()
                c_col = sp.get_tally(name="cell_col").get_values(scores=["flux"]).sum()

                self.assertEqual(f_tl.size, n_tets)
                self.assertAlmostEqual(float(f_tl.sum()), float(c_tl), delta=1e-10 * float(c_tl))
                self.assertAlmostEqual(float(f_h5m.sum()), float(c_tl), delta=1e-10 * float(c_tl))
                self.assertAlmostEqual(float(f_col.sum()), float(c_col), delta=1e-10 * float(c_col))
                self.assertLess(float(np.max(np.abs(f_tl - f_h5m))), 1e-12)

                # Verify StatePoint UnstructuredMesh metadata (vertices, connectivity, volumes)
                sp_mesh = sp.meshes[um_amsh.id]
                self.assertEqual(sp_mesh.n_elements, n_tets)
                self.assertAlmostEqual(float(sp_mesh.total_volume), 24.0 ** 3, places=6)
                print(
                    f"\n  [AetherMesh CI] {n_tets} tets | TL err={abs(f_tl.sum()-c_tl)/c_tl:.2e} | "
                    f"COL err={abs(f_col.sum()-c_col)/c_col:.2e} | VTK={vtk_outs[0].name}"
                )

    def test_02d_non_watertight_mesh_lost_particles(self):
        """Non-watertight cells must disable max_dist cutoff so escaped rays trigger lost-particle errors."""
        try:
            import openmc
            import openmc.mgxs
            import aethermc
        except ImportError as exc:
            self.skipTest(f"openmc/aethermc Python packages not installed: {exc}")

        if not hasattr(openmc, "AetherMCUniverse"):
            self.skipTest("Patched openmc.AetherMCUniverse not installed in active Python")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
            xs = openmc.XSdata("fuel", groups)
            xs.order = 0
            xs.set_total([0.05])       # mfp = 20 cm -> finite max_dist on every transport step
            xs.set_absorption([0.05])
            xs.set_scatter_matrix([[[0.0]]])

            mg_lib = openmc.MGXSLibrary(groups)
            mg_lib.add_xsdata(xs)
            mg_path = d / "mgxs.h5"
            mg_lib.export_to_hdf5(mg_path)

            fuel = openmc.Material(name="fuel")
            fuel.add_macroscopic("fuel")
            mats = openmc.Materials([fuel])
            mats.cross_sections = str(mg_path)

            # Open box [-5, 5]^3 missing the top (+z) face -> rays fired toward +z escape through the gap
            a = 5.0
            verts = np.array([
                [-a, -a, -a], [a, -a, -a], [a, a, -a], [-a, a, -a],
                [-a, -a,  a], [a, -a,  a], [a, a,  a], [-a, a,  a],
            ], dtype=np.float64)
            # Omit top +z triangles [4, 5, 6] and [4, 6, 7]
            tris = np.array([
                [0, 2, 1], [0, 3, 2],
                [0, 1, 5], [0, 5, 4],
                [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3],
                [1, 2, 6], [1, 6, 5],
            ], dtype=np.int32)
            sids = np.zeros(len(tris), dtype=np.int32)
            vols = [
                aethermc.VolumeInfo(0, 1, "fuel"),
                aethermc.VolumeInfo(1, 2, "void", is_implicit_complement=True),
            ]
            surfs = [aethermc.SurfaceInfo(0, 1, 0, 1, aethermc.BoundaryCondition.VACUUM)]
            amc_path = d / "broken_box.amc"
            aethermc.save_amc(amc_path, verts, tris, sids, vols, surfs)

            settings = openmc.Settings()
            settings.run_mode = "fixed source"
            settings.energy_mode = "multi-group"
            settings.particles = 100
            settings.batches = 1
            settings.max_lost_particles = 200
            settings.source = openmc.IndependentSource(
                space=openmc.stats.Point((0.0, 0.0, 0.0)),
                angle=openmc.stats.Monodirectional((0.0, 0.0, 1.0)),
            )

            model_dir = d / "run_broken"
            model_dir.mkdir()
            openmc.Model(openmc.Geometry(openmc.AetherMCUniverse(amc_path)), mats, settings).export_to_xml(model_dir)

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            res = subprocess.run(
                [str(self.openmc_bin), "-s", "1"],
                cwd=model_dir,
                env=env,
                capture_output=True,
                text=True,
            )
            out = res.stdout + "\n" + res.stderr
            self.assertEqual(res.returncode, 0, f"Unexpected OpenMC failure:\n{out}")
            self.assertIn("non-watertight volume(s)", out)
            self.assertIn("No intersection found with AetherMC cell", out)
            m_lost = re.search(r"([0-9]+)\s+particles had lost geometry", out)
            if m_lost:
                self.assertGreaterEqual(int(m_lost.group(1)), 50)

    def test_02e_random_ray_cad_and_aethermesh(self):
        """Zero-data multi-group OpenMC Random Ray (TRRM) on AetherMCUniverse + AetherMesh (CSG parity & reflective BCs)."""
        try:
            import openmc
            import openmc.mgxs
            import aethermc
        except ImportError as exc:
            self.skipTest(f"openmc/aethermc Python packages not installed: {exc}")

        if not hasattr(openmc, "AetherMCUniverse"):
            self.skipTest("Patched openmc.AetherMCUniverse not installed in active Python")

        stl_refl_dir = REPO_ROOT / "examples" / "data" / "reflected_sphere"
        if not stl_refl_dir.exists():
            self.skipTest("Example STL assets not present")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
            xs_f = openmc.XSdata("fuel", groups)
            xs_f.order = 0
            xs_f.set_total([0.35])
            xs_f.set_absorption([0.15])
            xs_f.set_fission([0.10])
            xs_f.set_nu_fission([0.25])
            xs_f.set_chi([1.0])
            xs_f.set_scatter_matrix([[[0.20]]])

            xs_w = openmc.XSdata("water", groups)
            xs_w.order = 0
            xs_w.set_total([0.40])
            xs_w.set_absorption([0.02])
            xs_w.set_scatter_matrix([[[0.38]]])

            mg_lib = openmc.MGXSLibrary(groups)
            mg_lib.add_xsdatas([xs_f, xs_w])
            mg_path = d / "mgxs.h5"
            mg_lib.export_to_hdf5(mg_path)

            fuel = openmc.Material(name="fuel")
            fuel.add_macroscopic("fuel")
            water = openmc.Material(name="water")
            water.add_macroscopic("water")
            mats = openmc.Materials([fuel, water])
            mats.cross_sections = str(mg_path)

            eng = aethermc.from_stl(
                {"fuel": stl_refl_dir / "fuel.stl", "water": stl_refl_dir / "water.stl"},
                auto_orient=True,
                auto_graveyard=True,
                graveyard_padding=0.5,
            )
            amc_path = d / "reflected_sphere.amc"
            eng.export_amc(amc_path)

            tet = aethermc.TetMesh.from_box([-20.5, -20.5, -20.5], [20.5, 20.5, 20.5], shape=(4, 4, 4))
            amsh_path = d / "sr.amsh"
            tet.save_amsh(amsh_path)
            um_cad = openmc.UnstructuredMesh(str(amsh_path), library="aethermc")
            um_csg = openmc.UnstructuredMesh(str(amsh_path), library="aethermc")

            def run_rr(run_dir: Path, root_univ, mesh_obj, aether_asd: bool = False) -> tuple[float, str]:
                run_dir.mkdir(exist_ok=True)
                settings = openmc.Settings()
                settings.energy_mode = "multi-group"
                settings.batches = 25
                settings.inactive = 8
                settings.particles = 1500
                settings.seed = 42
                settings.random_ray = {
                    "source_shape": "linear",
                    "source_region_meshes": [(mesh_obj, [fuel, water])],
                    "ray_source": openmc.IndependentSource(
                        space=openmc.stats.Box([-20.0, -20.0, -20.0], [20.0, 20.0, 20.0]),
                        angle=openmc.stats.Isotropic(),
                    ),
                    "distance_inactive": 15.0,
                    "distance_active": 70.0,
                }
                openmc.Model(openmc.Geometry(root_univ), mats, settings).export_to_xml(run_dir)
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = str(self.threads)
                env["AETHERMC_ANALYTIC"] = "1" if aether_asd else "0"
                res = subprocess.run(
                    [str(self.openmc_bin), "-s", str(self.threads)],
                    cwd=run_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                out = res.stdout + "\n" + res.stderr
                self.assertEqual(res.returncode, 0, f"Random Ray failed:\n{out}")
                self.assertNotIn("lost", out.lower())
                m_k = re.search(r"k-effective\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", out)
                self.assertIsNotNone(m_k, f"Missing Random Ray k-effective in output:\n{out}")
                return float(m_k.group(1)), out

            s1 = openmc.Sphere(r=12.0)
            s2 = openmc.Sphere(r=20.0, boundary_type="vacuum")
            csg_univ = openmc.Universe(cells=[
                openmc.Cell(fill=fuel, region=-s1),
                openmc.Cell(fill=water, region=+s1 & -s2),
            ])
            cad_univ = openmc.AetherMCUniverse(amc_path)

            k_csg, _ = run_rr(d / "rr_csg", csg_univ, um_csg)
            k_cad, _ = run_rr(d / "rr_cad_asd", cad_univ, um_cad, aether_asd=True)
            self.assertLess(abs(k_cad - k_csg), 0.025)

            # Reflective boundary .h5m under Random Ray
            if REFL_H5M.exists():
                mod = openmc.Material(name="moderator")
                mod.add_macroscopic("moderator")
                xs_m = openmc.XSdata("moderator", groups)
                xs_m.order = 0
                xs_m.set_total([0.40])
                xs_m.set_absorption([0.02])
                xs_m.set_scatter_matrix([[[0.38]]])
                lib_r = openmc.MGXSLibrary(groups)
                lib_r.add_xsdatas([xs_f, xs_m])
                mg_r = d / "mg_r.h5"
                lib_r.export_to_hdf5(mg_r)
                mod_r = openmc.Material(name="moderator")
                mod_r.add_macroscopic("moderator")
                mats_r = openmc.Materials([fuel, mod_r])
                mats_r.cross_sections = str(mg_r)

                refl_dir = d / "rr_refl"
                refl_dir.mkdir()
                refl_univ = openmc.AetherMCUniverse(REFL_H5M)
                lo, hi = refl_univ.bounding_box
                tet_r = aethermc.TetMesh.from_box(lo, hi, shape=(2, 2, 2))
                amsh_r = d / "sr_refl.amsh"
                tet_r.save_amsh(amsh_r)
                um_r = openmc.UnstructuredMesh(str(amsh_r), library="aethermc")
                settings_r = openmc.Settings()
                settings_r.energy_mode = "multi-group"
                settings_r.batches = 20
                settings_r.inactive = 5
                settings_r.particles = 500
                settings_r.seed = 7
                settings_r.random_ray = {
                    "source_shape": "flat",
                    "source_region_meshes": [(um_r, [refl_univ])],
                    "ray_source": openmc.IndependentSource(
                        space=openmc.stats.Box(lo + 0.5, hi - 0.5),
                        angle=openmc.stats.Isotropic(),
                    ),
                    "distance_inactive": 10.0,
                    "distance_active": 50.0,
                }
                openmc.Model(openmc.Geometry(refl_univ), mats_r, settings_r).export_to_xml(refl_dir)
                out_r, _, _, _ = _run_openmc(self.openmc_bin, refl_dir, self.threads)
                self.assertIn("k-effective", out_r.lower())
                self.assertNotIn("lost", out_r.lower())
                print(f"\n  [RandomRay CI] CSG k={k_csg:.4f} | Aether ASD+Tet k={k_cad:.4f} | 0 lost")

    def test_02f_csg_to_aethermc_and_hybrid(self):
        """Zero-data multi-group OpenMC verification of from_csg (spheres, PWR RectLattice, HexLattice, ZCone) & hybrid Torus+AetherMC."""
        try:
            import openmc
            import openmc.mgxs
            import aethermc
        except ImportError as exc:
            self.skipTest(f"openmc/aethermc Python packages not installed: {exc}")

        if not hasattr(openmc.AetherMCUniverse, "from_csg"):
            self.skipTest("Patched openmc.AetherMCUniverse.from_csg not installed in active Python")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            groups = openmc.mgxs.EnergyGroups([0.0, 20.0e6])
            xs_f = openmc.XSdata("fuel", groups)
            xs_f.order = 0
            xs_f.set_total([0.38])
            xs_f.set_absorption([0.16])
            xs_f.set_fission([0.12])
            xs_f.set_nu_fission([0.30])
            xs_f.set_chi([1.0])
            xs_f.set_scatter_matrix([[[0.22]]])

            xs_c = openmc.XSdata("clad", groups)
            xs_c.order = 0
            xs_c.set_total([0.25])
            xs_c.set_absorption([0.01])
            xs_c.set_scatter_matrix([[[0.24]]])

            xs_w = openmc.XSdata("water", groups)
            xs_w.order = 0
            xs_w.set_total([0.42])
            xs_w.set_absorption([0.02])
            xs_w.set_scatter_matrix([[[0.40]]])

            mg_lib = openmc.MGXSLibrary(groups)
            mg_lib.add_xsdatas([xs_f, xs_c, xs_w])
            mg_path = d / "mgxs.h5"
            mg_lib.export_to_hdf5(mg_path)

            fuel = openmc.Material(name="fuel")
            fuel.add_macroscopic("fuel")
            clad = openmc.Material(name="clad")
            clad.add_macroscopic("clad")
            water = openmc.Material(name="water")
            water.add_macroscopic("water")
            mats = openmc.Materials([fuel, clad, water])
            mats.cross_sections = str(mg_path)

            def run_mg(run_dir: Path, geom: openmc.Geometry, box_lo, box_hi) -> float:
                run_dir.mkdir(exist_ok=True)
                settings = openmc.Settings()
                settings.energy_mode = "multi-group"
                settings.batches = 65
                settings.inactive = 15
                settings.particles = 6000
                settings.seed = 99
                settings.source = openmc.IndependentSource(
                    space=openmc.stats.Box(box_lo, box_hi)
                )
                openmc.Model(geom, mats, settings).export_to_xml(run_dir)
                out, k_val, k_std, _ = _run_openmc(self.openmc_bin, run_dir, self.threads)
                self.assertNotIn("lost", out.lower())
                self.assertIsNotNone(k_val)
                return float(k_val), float(k_std)

            # 1) Pure zero-triangle concentric CSG spheres -> AetherMCUniverse.from_csg
            s1 = openmc.Sphere(r=10.0)
            s2 = openmc.Sphere(r=16.0, boundary_type="vacuum")
            sph_csg = openmc.Universe(cells=[
                openmc.Cell(fill=fuel, region=-s1),
                openmc.Cell(fill=water, region=+s1 & -s2),
            ])
            sph_amc = d / "sph.amc"
            sph_aeth = openmc.AetherMCUniverse.from_csg(sph_csg, filename=sph_amc)
            self.assertEqual(set(sph_aeth.material_names), {"fuel", "water"})
            k_sph_csg, _ = run_mg(d / "sph_csg", openmc.Geometry(sph_csg), [-9, -9, -9], [9, 9, 9])
            k_sph_aeth, _ = run_mg(d / "sph_aeth", openmc.Geometry(sph_aeth), [-9, -9, -9], [9, 9, 9])
            self.assertLess(abs(k_sph_aeth - k_sph_csg), 0.004)

            # 2) 3x3 PWR RectLattice with central water guide tube + reflective XY + vacuum Z
            c_fuel = openmc.ZCylinder(r=0.41)
            c_clad = openmc.ZCylinder(r=0.475)
            pin_u = openmc.Universe(cells=[
                openmc.Cell(fill=fuel, region=-c_fuel),
                openmc.Cell(fill=clad, region=+c_fuel & -c_clad),
                openmc.Cell(fill=water, region=+c_clad),
            ])
            gt_u = openmc.Universe(cells=[
                openmc.Cell(fill=water, region=-c_fuel),
                openmc.Cell(fill=clad, region=+c_fuel & -c_clad),
                openmc.Cell(fill=water, region=+c_clad),
            ])
            lat = openmc.RectLattice()
            lat.lower_left = (-1.89, -1.89)
            lat.pitch = (1.26, 1.26)
            lat.universes = [
                [pin_u, pin_u, pin_u],
                [pin_u, gt_u,  pin_u],
                [pin_u, pin_u, pin_u],
            ]
            box_xy = openmc.model.RectangularParallelepiped(
                -1.89, 1.89, -1.89, 1.89, -10.0, 10.0, boundary_type="reflective"
            )
            # Make Z faces vacuum so neutrons can leak axially
            box_xy.zmin.boundary_type = "vacuum"
            box_xy.zmax.boundary_type = "vacuum"
            assy_csg = openmc.Universe(cells=[openmc.Cell(fill=lat, region=-box_xy)])

            with aethermc.from_csg(assy_csg, output=d / "assy.amc") as eng_assy:
                # 8 fuel + 9 clad + 1 merged water + 1 water guide-tube interior + 1 IC = 20 vols (not 28+)!
                self.assertEqual(eng_assy.num_volumes, 20)
                self.assertTrue(eng_assy.is_watertight)

            assy_aeth = openmc.AetherMCUniverse.from_csg(assy_csg, filename=d / "assy_omc.amc")
            k_lat_csg, _ = run_mg(d / "lat_csg", openmc.Geometry(assy_csg), [-1.8, -1.8, -9], [1.8, 1.8, 9])
            k_lat_aeth, _ = run_mg(d / "lat_aeth", openmc.Geometry(assy_aeth), [-1.8, -1.8, -9], [1.8, 1.8, 9])
            self.assertLess(abs(k_lat_aeth - k_lat_csg), 0.004)

            # 3) Hybrid CSG + AetherMC: keep exotic ZTorus in OpenMC CSG around AetherMCUniverse.from_csg core!
            inner_box = openmc.model.RectangularParallelepiped(-1.89, 1.89, -1.89, 1.89, -10.0, 10.0)
            core_csg = openmc.Universe(cells=[openmc.Cell(fill=lat, region=-inner_box)])
            core_aeth = openmc.AetherMCUniverse.from_csg(core_csg, filename=d / "core_sub.amc")
            tor = openmc.ZTorus(x0=0.0, y0=0.0, z0=0.0, a=7.5, b=1.5, c=1.5)
            outer_sph = openmc.Sphere(r=14.0, boundary_type="vacuum")
            hybrid_csg = openmc.Universe(cells=[
                openmc.Cell(fill=core_csg, region=-inner_box),
                openmc.Cell(fill=clad, region=-tor & +inner_box),
                openmc.Cell(fill=water, region=+inner_box & +tor & -outer_sph),
            ])
            hybrid_univ = openmc.Universe(cells=[
                openmc.Cell(fill=core_aeth, region=-inner_box),
                openmc.Cell(fill=clad, region=-tor & +inner_box),
                openmc.Cell(fill=water, region=+inner_box & +tor & -outer_sph),
            ])
            k_hyb_csg, _ = run_mg(d / "hybrid_torus_csg", openmc.Geometry(hybrid_csg), [-1.8, -1.8, -9], [1.8, 1.8, 9])
            k_hyb, _ = run_mg(d / "hybrid_torus", openmc.Geometry(hybrid_univ), [-1.8, -1.8, -9], [1.8, 1.8, 9])
            self.assertLess(abs(k_hyb - k_hyb_csg), 0.004)

            # 4) Direct ZTorus passed to from_csg must cleanly raise ValueError
            tor_only = openmc.Universe(cells=[openmc.Cell(fill=clad, region=-tor)])
            with self.assertRaises(ValueError):
                aethermc.from_csg(tor_only)

            # 5) ZCone frustum & HexLattice smoke verification
            cone = openmc.ZCone(z0=-2.0, r2=0.25)
            pz0 = openmc.ZPlane(z0=0.0, boundary_type="vacuum")
            pz1 = openmc.ZPlane(z0=4.0, boundary_type="vacuum")
            cone_univ = openmc.Universe(cells=[openmc.Cell(fill=fuel, region=-cone & +pz0 & -pz1)])
            with aethermc.from_csg(cone_univ) as c_eng:
                self.assertTrue(c_eng.is_watertight)
                # Frustum radius goes from 1.0 at z=0 to 3.0 at z=4 -> V = pi * 4 / 3 * (1 + 3 + 9) = 52*pi/3
                self.assertAlmostEqual(c_eng.measure_volume(0), (52.0 * np.pi / 3.0), places=7)

            water_u = openmc.Universe(cells=[openmc.Cell(fill=water)])
            hex_lat = openmc.HexLattice()
            hex_lat.center = (0.0, 0.0)
            hex_lat.pitch = (1.3,)
            hex_lat.outer = water_u
            hex_lat.universes = [[pin_u] * 6, [gt_u]]
            hex_prism = openmc.model.HexagonalPrism(edge_length=2.2, orientation="y", boundary_type="reflective")
            hex_univ = openmc.Universe(cells=[openmc.Cell(fill=hex_lat, region=-hex_prism & +pz0 & -pz1)])
            with aethermc.from_csg(hex_univ) as h_eng:
                self.assertTrue(h_eng.is_watertight)
                self.assertGreater(h_eng.num_volumes, 5)
            hex_aeth = openmc.AetherMCUniverse.from_csg(hex_univ, filename=d / "hex_omc.amc")
            k_hex_csg, _ = run_mg(d / "hex_csg", openmc.Geometry(hex_univ), [-1.2, -1.2, 0.5], [1.2, 1.2, 3.5])
            k_hex_aeth, _ = run_mg(d / "hex_aeth", openmc.Geometry(hex_aeth), [-1.2, -1.2, 0.5], [1.2, 1.2, 3.5])
            self.assertLess(abs(k_hex_aeth - k_hex_csg), 0.004)

            print(
                f"\n  [CSG->AetherMC CI] Sph k={k_sph_aeth:.4f} (CSG {k_sph_csg:.4f}) | "
                f"3x3 Lat k={k_lat_aeth:.4f} (CSG {k_lat_csg:.4f}) | "
                f"Hex k={k_hex_aeth:.4f} (CSG {k_hex_csg:.4f}) | Hybrid+Torus k={k_hyb:.4f} | 0 lost"
            )

    def test_03_stl_to_amc_vs_analytic_csg(self):
        """Pure STL -> .amc -> zero-MOAB OpenMC verified against analytic CSG!"""
        if not os.environ.get("OPENMC_CROSS_SECTIONS"):
            self.skipTest("OPENMC_CROSS_SECTIONS not set")

        import aethermc

        r_fuel = 12.0
        r_refl = 20.0
        mats_xml = """<?xml version='1.0' encoding='utf-8'?>
<materials>
  <material id="1" name="fuel">
    <density units="g/cm3" value="18.74"/>
    <nuclide ao="0.935" name="U235"/>
    <nuclide ao="0.065" name="U238"/>
  </material>
  <material id="2" name="water">
    <density units="g/cm3" value="1.0"/>
    <nuclide ao="2.0" name="H1"/>
    <nuclide ao="1.0" name="O16"/>
  </material>
</materials>
"""
        settings_xml = """<?xml version='1.0' encoding='utf-8'?>
<settings>
  <run_mode>eigenvalue</run_mode>
  <particles>4000</particles>
  <batches>25</batches>
  <inactive>5</inactive>
  <seed>42</seed>
  <source strength="1.0">
    <space type="point"><parameters>0 0 0</parameters></space>
  </source>
</settings>
"""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Build STL assembly (inner fuel sphere + outer water reflector box)
            fuel_stl = td_path / "fuel.stl"
            refl_stl = td_path / "water.stl"
            _write_binary_stl(fuel_stl, _icosphere_tris(r_fuel, subdivisions=3))
            # Outer water shell = outer sphere + inverted inner cavity so both parts are watertight
            outer_tris = _icosphere_tris(r_refl, subdivisions=3)
            inner_cavity = _icosphere_tris(r_fuel, subdivisions=3)[:, [0, 2, 1], :]
            _write_binary_stl(refl_stl, np.concatenate([outer_tris, inner_cavity], axis=0))

            eng = aethermc.from_stl(
                [("fuel", str(fuel_stl)), ("water", str(refl_stl))],
                auto_graveyard=True,
                graveyard_padding=5.0,
            )
            amc_path = td_path / "godiva_refl.amc"
            eng.export_amc(str(amc_path))

            # 1) Run zero-MOAB OpenMC with <aether_universe filename="godiva_refl.amc"/>
            amc_dir = td_path / "run_amc"
            amc_dir.mkdir()
            (amc_dir / "materials.xml").write_text(mats_xml)
            (amc_dir / "settings.xml").write_text(settings_xml)
            (amc_dir / "geometry.xml").write_text(
                f"<?xml version='1.0' encoding='utf-8'?>\n"
                f"<geometry>\n"
                f"  <aether_universe id='1' filename='{amc_path}'/>\n"
                f"</geometry>\n"
            )
            out_amc, k_amc, err_amc, rate_amc = _run_openmc(self.openmc_bin, amc_dir, self.threads)
            self.assertNotIn("lost", out_amc.lower())
            self.assertIsNotNone(k_amc)

            # 2) Run analytic CSG reference of exact same spheres
            csg_dir = td_path / "run_csg"
            csg_dir.mkdir()
            (csg_dir / "materials.xml").write_text(mats_xml)
            (csg_dir / "settings.xml").write_text(settings_xml)
            (csg_dir / "geometry.xml").write_text(
                f"<?xml version='1.0' encoding='utf-8'?>\n"
                f"<geometry>\n"
                f"  <surface id='1' type='sphere' coeffs='0 0 0 {r_fuel}'/>\n"
                f"  <surface id='2' type='sphere' coeffs='0 0 0 {r_refl}' boundary='vacuum'/>\n"
                f"  <cell id='1' material='1' region='-1'/>\n"
                f"  <cell id='2' material='2' region='1 -2'/>\n"
                f"</geometry>\n"
            )
            _, k_csg, err_csg, rate_csg = _run_openmc(self.openmc_bin, csg_dir, self.threads)
            self.assertIsNotNone(k_csg)
            # Icosphere volume is ~0.6% smaller than analytic sphere at subdiv=3 -> keff within ~1%
            diff = abs(k_amc - k_csg)
            print(f"\n  [STL->AMC vs CSG] k_amc={k_amc:.5f}+/-{err_amc:.5f} ({rate_amc:.0f} p/s) | "
                  f"k_csg={k_csg:.5f}+/-{err_csg:.5f} ({rate_csg:.0f} p/s) | diff={diff:.5f}")
            self.assertLess(diff, 0.015)

    def test_04_official_refl_h5m_reflective_bcs(self):
        """Official OpenMC refl/dagmc.h5m loaded directly by pure-HDF5 AetherMC."""
        if not os.environ.get("OPENMC_CROSS_SECTIONS") or not REFL_H5M.exists():
            self.skipTest("OPENMC_CROSS_SECTIONS or refl/dagmc.h5m not available")

        mats_xml = """<?xml version='1.0' encoding='utf-8'?>
<materials>
  <material id="40" name="fuel">
    <density units="g/cm3" value="10.0"/>
    <nuclide ao="0.05" name="U235"/>
    <nuclide ao="0.95" name="U238"/>
    <nuclide ao="2.0" name="O16"/>
  </material>
  <material id="41" name="moderator">
    <density units="g/cm3" value="1.0"/>
    <nuclide ao="2.0" name="H1"/>
    <nuclide ao="1.0" name="O16"/>
  </material>
</materials>
"""
        settings_xml = """<?xml version='1.0' encoding='utf-8'?>
<settings>
  <run_mode>eigenvalue</run_mode>
  <particles>10000</particles>
  <batches>30</batches>
  <inactive>5</inactive>
  <seed>1</seed>
  <source strength="1.0">
    <space type="box"><parameters>-4 -4 -4 4 4 4</parameters></space>
  </source>
</settings>
"""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "materials.xml").write_text(mats_xml)
            (d / "settings.xml").write_text(settings_xml)
            (d / "geometry.xml").write_text(
                f"<?xml version='1.0' encoding='utf-8'?>\n"
                f"<geometry>\n"
                f"  <aether_universe id='1' filename='{REFL_H5M}' auto_geom_ids='true'/>\n"
                f"</geometry>\n"
            )
            out, keff, err, rate = _run_openmc(self.openmc_bin, d, self.threads)
            self.assertNotIn("lost", out.lower())
            self.assertIsNotNone(keff)
            print(f"\n  [refl/dagmc.h5m] k_eff={keff:.5f}+/-{err:.5f} | {rate:.0f} p/s")
            self.assertAlmostEqual(keff, 1.38984, delta=0.01)

    def test_05_tokamak_and_pwr_benchmarks_if_present(self):
        """Verify Tokamak TBR and PWR k_eff on generated benchmark .h5m models."""
        if not os.environ.get("OPENMC_CROSS_SECTIONS"):
            self.skipTest("OPENMC_CROSS_SECTIONS not set")
        tok_h5m = self.models_dir / "tokamak_blanket.h5m"
        pwr_h5m = self.models_dir / "pwr_assembly.h5m"
        if not (tok_h5m.exists() and pwr_h5m.exists()):
            self.skipTest(f"Benchmark models not found in {self.models_dir}")

        # 1) PWR 7x7 eigenvalue (exact match to benchmark materials)
        pwr_mats = """<?xml version='1.0' encoding='utf-8'?>
<materials>
  <material id="1" name="uo2">
    <density units="g/cm3" value="10.3"/>
    <nuclide ao="0.045" name="U235"/>
    <nuclide ao="0.955" name="U238"/>
    <nuclide ao="2.0" name="O16"/>
  </material>
  <material id="2" name="zircaloy">
    <density units="g/cm3" value="6.55"/>
    <nuclide ao="1.0" name="Zr90"/>
  </material>
  <material id="3" name="water">
    <density units="g/cm3" value="0.75"/>
    <nuclide ao="2.0" name="H1"/>
    <nuclide ao="1.0" name="O16"/>
  </material>
  <material id="4" name="steel">
    <density units="g/cm3" value="7.9"/>
    <nuclide ao="0.70" name="Fe56"/>
    <nuclide ao="0.19" name="Cr52"/>
    <nuclide ao="0.11" name="Ni58"/>
  </material>
</materials>
"""
        pwr_settings = """<?xml version='1.0' encoding='utf-8'?>
<settings>
  <run_mode>eigenvalue</run_mode>
  <particles>10000</particles>
  <batches>25</batches>
  <inactive>5</inactive>
  <seed>12345</seed>
  <source strength="1.0">
    <space type="box"><parameters>-4.5 -4.5 -18.0 4.5 4.5 18.0</parameters></space>
  </source>
</settings>
"""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "materials.xml").write_text(pwr_mats)
            (d / "settings.xml").write_text(pwr_settings)
            (d / "geometry.xml").write_text(
                f"<?xml version='1.0' encoding='utf-8'?>\n"
                f"<geometry>\n"
                f"  <aether_universe id='1' filename='{pwr_h5m}'/>\n"
                f"</geometry>\n"
            )
            out, keff, err, rate = _run_openmc(self.openmc_bin, d, self.threads)
            self.assertNotIn("lost", out.lower())
            self.assertIsNotNone(keff)
            print(f"\n  [PWR 7x7 .h5m] k_eff={keff:.5f}+/-{err:.5f} | {rate:.0f} p/s")
            self.assertAlmostEqual(keff, 0.15426, delta=0.01)

        # 2) Tokamak 14.1 MeV D-T fixed-source TBR (R=620 cm plasma ring)
        tok_mats = """<?xml version='1.0' encoding='utf-8'?>
<materials>
  <material id="1" name="tungsten">
    <density units="g/cm3" value="19.25"/>
    <nuclide ao="1.0" name="W184"/>
  </material>
  <material id="2" name="lipb">
    <density units="g/cm3" value="9.4"/>
    <nuclide ao="0.15" name="Li6"/>
    <nuclide ao="0.02" name="Li7"/>
    <nuclide ao="0.83" name="Pb208"/>
  </material>
  <material id="3" name="steel">
    <density units="g/cm3" value="7.9"/>
    <nuclide ao="0.70" name="Fe56"/>
    <nuclide ao="0.19" name="Cr52"/>
    <nuclide ao="0.11" name="Ni58"/>
  </material>
</materials>
"""
        tok_settings = """<?xml version='1.0' encoding='utf-8'?>
<settings>
  <run_mode>fixed source</run_mode>
  <particles>20000</particles>
  <batches>10</batches>
  <seed>12345</seed>
  <source strength="1.0">
    <space type="cylindrical">
      <r type="discrete" parameters="620.0 1.0"/>
      <phi type="uniform" parameters="0.0 6.283185307179586"/>
      <z type="discrete" parameters="0.0 1.0"/>
    </space>
    <energy type="discrete"><parameters>14.1e6 1.0</parameters></energy>
  </source>
</settings>
"""
        tok_tallies = """<?xml version='1.0' encoding='utf-8'?>
<tallies>
  <filter id="1" type="material">
    <bins>2</bins>
  </filter>
  <tally id="1" name="TBR">
    <filters>1</filters>
    <scores>(n,Xt)</scores>
  </tally>
</tallies>
"""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "materials.xml").write_text(tok_mats)
            (d / "settings.xml").write_text(tok_settings)
            (d / "tallies.xml").write_text(tok_tallies)
            (d / "geometry.xml").write_text(
                f"<?xml version='1.0' encoding='utf-8'?>\n"
                f"<geometry>\n"
                f"  <aether_universe id='1' filename='{tok_h5m}'/>\n"
                f"</geometry>\n"
            )
            out, _, _, rate = _run_openmc(self.openmc_bin, d, self.threads)
            self.assertNotIn("lost", out.lower())
            tout = (d / "tallies.out").read_text()
            m_tbr = re.search(r"\(n,Xt\)\s+([0-9.eE+-]+)\s*\+/-\s*([0-9.eE+-]+)", tout)
            self.assertIsNotNone(m_tbr, f"TBR not found in tallies.out:\n{tout}")
            tbr, tbr_err = float(m_tbr.group(1)), float(m_tbr.group(2))
            print(f"  [Tokamak .h5m] TBR={tbr:.5f}+/-{tbr_err:.5f} | {rate:.0f} p/s")
            self.assertAlmostEqual(tbr, 0.82247, delta=0.015)

    def test_amc_metadata_multi_volume(self):
        import importlib.util
        import aethermc

        aether_py = REPO_ROOT / "integrations" / "openmc" / "python" / "openmc" / "aether.py"
        spec = importlib.util.spec_from_file_location("openmc._aether_test", aether_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "multi.amc"
            verts = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]], dtype=np.float64)
            tris = np.array([[0, 1, 2]], dtype=np.int32)
            tsurf = np.array([0], dtype=np.int32)
            vols = [
                aethermc.VolumeInfo(0, 1, "fuel"),
                aethermc.VolumeInfo(1, 2, "clad"),
                aethermc.VolumeInfo(2, 3, "water"),
                aethermc.VolumeInfo(3, 4, "graveyard", is_graveyard=True),
                aethermc.VolumeInfo(4, 5, "void", is_implicit_complement=True),
            ]
            surfs = [aethermc.SurfaceInfo(0, 1, 0, 1)]
            aethermc.save_amc(p, verts, tris, tsurf, vols, surfs)

            bbox, mats, n_vols, n_surfs = mod._read_amc_metadata(p, length_multiplier=2.0)
            np.testing.assert_allclose(bbox.lower_left, [0.0, 0.0, 0.0])
            np.testing.assert_allclose(bbox.upper_right, [4.0, 6.0, 8.0])
            self.assertEqual(n_vols, 5)
            self.assertEqual(n_surfs, 1)
            self.assertEqual(mats, ["clad", "fuel", "water"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--openmc-bin", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=None)
    args, remaining = parser.parse_known_args()
    if args.openmc_bin:
        TestOpenMCIntegration.openmc_bin = args.openmc_bin
    if args.models_dir:
        TestOpenMCIntegration.models_dir = args.models_dir
    if args.threads:
        TestOpenMCIntegration.threads = args.threads
    unittest.main(argv=[sys.argv[0]] + remaining, verbosity=2)
