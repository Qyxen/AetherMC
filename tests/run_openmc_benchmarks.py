#!/usr/bin/env python3
"""
End-to-End Continuous-Energy ENDF/B-VIII.0 OpenMC Benchmark & Physics Verification Suite:
Compares:
  1. OpenMC + DAGMC (MOAB OBBTree)
  2. OpenMC + DAGMC + Double-Down (Intel Embree 4.4)
  3. OpenMC + AetherMC (Our new method!)
Across:
  - ITER-Style D-Torus Fusion Tokamak (14.1 MeV D-T source, TBR tally, 102k tris, 100% NON-CONVEX)
  - Pebble-Bed HTGR Core (Eigenvalue k_eff, 216 fuel spheres, 177k tris)
  - PWR 7x7 Fuel Assembly (Eigenvalue k_eff, 49 fuel pins + hollow clad, 35k tris)
"""

import os
import re
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import openmc

XS_XML = "/home/hridoy/openmc_data/endfb-viii.0-hdf5/cross_sections.xml"
OPENMC_MOAB = "/home/hridoy/miniconda3/envs/openmc-dev/bin/openmc"
OPENMC_DD_AETHER = "/home/hridoy/Public/openmc/build_dd/bin/openmc"
MODELS_DIR = Path("/home/hridoy/Public/AetherMC/bench_models")
WORK_DIR = Path("/home/hridoy/Public/AetherMC/openmc_bench_runs")


def parse_openmc_output(text: str):
    """Extract initialization time, transport rate (particles/sec), k_eff, and lost particles."""
    res = {
        "init_s": None,
        "transport_s": None,
        "rate_inactive": None,
        "rate_active": None,
        "keff": None,
        "keff_std": None,
        "lost": 0,
        "aether_msg": None,
    }
    for line in text.splitlines():
        if "AetherMC initialized" in line:
            res["aether_msg"] = line.strip()
        m = re.search(r"Total time for initialization\s*=\s*([0-9.eE+-]+)\s*seconds", line)
        if m:
            res["init_s"] = float(m.group(1))
        m = re.search(r"Time in transport only\s*=\s*([0-9.eE+-]+)\s*seconds", line)
        if m:
            res["transport_s"] = float(m.group(1))
        m = re.search(r"Calculation Rate \(inactive\)\s*=\s*([0-9.eE+-]+)\s*particles/second", line)
        if m:
            res["rate_inactive"] = float(m.group(1))
        m = re.search(r"Calculation Rate \(active\)\s*=\s*([0-9.eE+-]+)\s*particles/second", line)
        if m:
            res["rate_active"] = float(m.group(1))
        m = re.search(r"Calculation Rate\s*=\s*([0-9.eE+-]+)\s*particles/second", line)
        if m and res["rate_active"] is None:
            res["rate_active"] = float(m.group(1))
        m = re.search(r"Combined k-effective\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", line)
        if m:
            res["keff"] = float(m.group(1))
            res["keff_std"] = float(m.group(2))
        if "lost particle" in line.lower() or "marked as lost" in line.lower():
            res["lost"] += 1
    return res


def run_engine(case_dir: Path, label: str, binary: str, extra_env: dict, threads: int = 16):
    run_dir = case_dir / label
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    for xml in case_dir.glob("*.xml"):
        shutil.copy(xml, run_dir / xml.name)

    env = os.environ.copy()
    env["OPENMC_CROSS_SECTIONS"] = XS_XML
    env["OMP_NUM_THREADS"] = str(threads)
    if binary == OPENMC_DD_AETHER:
        env["LD_LIBRARY_PATH"] = "/home/hridoy/Public/openmc/build_dd/lib:" + env.get("LD_LIBRARY_PATH", "")
    env.update(extra_env)

    t0 = time.perf_counter()
    proc = subprocess.run(
        [binary, "-s", str(threads)],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"  [ERROR] {label} failed (rc={proc.returncode}):")
        print(proc.stdout[-1500:])
        print(proc.stderr[-1500:])
        return None
    parsed = parse_openmc_output(proc.stdout)
    parsed["wall_s"] = wall

    # Check statepoint tally if present
    sps = sorted(run_dir.glob("statepoint.*.h5"))
    if sps:
        with openmc.StatePoint(sps[-1]) as sp:
            if sp.tallies:
                tid = sorted(sp.tallies.keys())[0]
                t = sp.tallies[tid]
                parsed["tally_mean"] = float(np.sum(t.mean))
                parsed["tally_std"] = float(np.sqrt(np.sum(t.std_dev ** 2)))
    return parsed


def setup_tokamak_case(case_dir: Path, n_particles: int = 200000):
    case_dir.mkdir(parents=True, exist_ok=True)
    h5m = str(MODELS_DIR / "tokamak_blanket.h5m")

    # Real ENDF/B-VIII.0 fusion materials
    tungsten = openmc.Material(name="tungsten")
    tungsten.add_element("W", 1.0)
    tungsten.set_density("g/cm3", 19.25)

    lipb = openmc.Material(name="lipb")
    lipb.add_nuclide("Li6", 0.15)
    lipb.add_nuclide("Li7", 0.02)
    lipb.add_element("Pb", 0.83)
    lipb.set_density("g/cm3", 9.4)

    steel = openmc.Material(name="steel")
    steel.add_element("Fe", 0.70)
    steel.add_element("Cr", 0.19)
    steel.add_element("Ni", 0.11)
    steel.set_density("g/cm3", 7.9)

    mats = openmc.Materials([tungsten, lipb, steel])
    mats.cross_sections = XS_XML
    mats.export_to_xml(case_dir / "materials.xml")

    dag_univ = openmc.DAGMCUniverse(filename=h5m)
    geom = openmc.Geometry(root=dag_univ)
    geom.export_to_xml(case_dir / "geometry.xml")

    # 14.1 MeV D-T fusion toroidal ring source at R = 620 cm, Z = 0 cm
    src = openmc.IndependentSource()
    src.space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.Discrete([620.0], [1.0]),
        phi=openmc.stats.Uniform(0.0, 2.0 * np.pi),
        z=openmc.stats.Discrete([0.0], [1.0]),
    )
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.Discrete([14.1e6], [1.0])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.batches = 10
    settings.particles = n_particles // 10
    settings.source = src
    settings.seed = 12345
    settings.export_to_xml(case_dir / "settings.xml")

    # TBR tally in LiPb blanket
    tbr = openmc.Tally(name="TBR")
    tbr.filters = [openmc.MaterialFilter([lipb])]
    tbr.scores = ["(n,Xt)"]
    tallies = openmc.Tallies([tbr])
    tallies.export_to_xml(case_dir / "tallies.xml")


def setup_pebble_bed_case(case_dir: Path, n_particles: int = 20000):
    case_dir.mkdir(parents=True, exist_ok=True)
    h5m = str(MODELS_DIR / "pebble_bed.h5m")

    uo2 = openmc.Material(name="uo2")
    uo2.add_nuclide("U235", 0.15)
    uo2.add_nuclide("U238", 0.85)
    uo2.add_nuclide("O16", 2.0)
    uo2.set_density("g/cm3", 10.5)

    helium = openmc.Material(name="helium")
    helium.add_nuclide("He4", 1.0)
    helium.set_density("g/cm3", 0.005)

    graphite = openmc.Material(name="graphite")
    graphite.add_element("C", 1.0)
    graphite.set_density("g/cm3", 1.75)

    mats = openmc.Materials([uo2, helium, graphite])
    mats.cross_sections = XS_XML
    mats.export_to_xml(case_dir / "materials.xml")

    dag_univ = openmc.DAGMCUniverse(filename=h5m)
    geom = openmc.Geometry(root=dag_univ)
    geom.export_to_xml(case_dir / "geometry.xml")

    src = openmc.IndependentSource()
    src.space = openmc.stats.Box([-20, -20, -20], [20, 20, 20], only_fissionable=True)
    src.energy = openmc.stats.Watt()

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = 25
    settings.inactive = 5
    settings.particles = n_particles
    settings.source = src
    settings.seed = 12345
    settings.export_to_xml(case_dir / "settings.xml")

    tallies = openmc.Tallies()
    tallies.export_to_xml(case_dir / "tallies.xml")


def setup_pwr_case(case_dir: Path, n_particles: int = 20000):
    case_dir.mkdir(parents=True, exist_ok=True)
    h5m = str(MODELS_DIR / "pwr_assembly.h5m")

    uo2 = openmc.Material(name="uo2")
    uo2.add_nuclide("U235", 0.045)
    uo2.add_nuclide("U238", 0.955)
    uo2.add_nuclide("O16", 2.0)
    uo2.set_density("g/cm3", 10.3)

    zirc = openmc.Material(name="zircaloy")
    zirc.add_element("Zr", 1.0)
    zirc.set_density("g/cm3", 6.55)

    water = openmc.Material(name="water")
    water.add_nuclide("H1", 2.0)
    water.add_nuclide("O16", 1.0)
    water.set_density("g/cm3", 0.75)

    steel = openmc.Material(name="steel")
    steel.add_element("Fe", 0.70)
    steel.add_element("Cr", 0.19)
    steel.add_element("Ni", 0.11)
    steel.set_density("g/cm3", 7.9)

    mats = openmc.Materials([uo2, zirc, water, steel])
    mats.cross_sections = XS_XML
    mats.export_to_xml(case_dir / "materials.xml")

    dag_univ = openmc.DAGMCUniverse(filename=h5m)
    geom = openmc.Geometry(root=dag_univ)
    geom.export_to_xml(case_dir / "geometry.xml")

    src = openmc.IndependentSource()
    src.space = openmc.stats.Box([-4.5, -4.5, -18.0], [4.5, 4.5, 18.0], only_fissionable=True)
    src.energy = openmc.stats.Watt()

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = 25
    settings.inactive = 5
    settings.particles = n_particles
    settings.source = src
    settings.seed = 12345
    settings.export_to_xml(case_dir / "settings.xml")

    tallies = openmc.Tallies()
    tallies.export_to_xml(case_dir / "tallies.xml")


def run_benchmark_suite():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)

    cases = [
        ("1_Tokamak_DT_Fusion_102kTris", setup_tokamak_case, 200000),
        ("2_PebbleBed_HTGR_177kTris", setup_pebble_bed_case, 15000),
        ("3_PWR_7x7_Assembly_35kTris", setup_pwr_case, 15000),
    ]

    for cname, setup_fn, n_p in cases:
        print("\n" + "=" * 86)
        print(f"  OPENMC FULL ENDF/B-VIII.0 SIMULATION: {cname}")
        print("=" * 86)
        cdir = WORK_DIR / cname
        setup_fn(cdir, n_p)

        r_moab = run_engine(cdir, "moab_dagmc", OPENMC_MOAB, {}, threads=16)
        r_dd = run_engine(cdir, "double_down", OPENMC_DD_AETHER, {"OPENMC_AETHERMC": "0"}, threads=16)
        r_ae = run_engine(cdir, "aethermc", OPENMC_DD_AETHER, {"OPENMC_AETHERMC": "1"}, threads=16)

        if r_ae and r_ae["aether_msg"]:
            print(" ", r_ae["aether_msg"])

        print(f"  {'Engine':<28} {'Init(s)':>8} {'Transp(s)':>10} {'Rate (p/s)':>13} {'vs DAGMC':>10} {'vs DD':>8} {'Physics Check':>26}")
        print("  " + "-" * 107)
        for name, r in [("MOAB DAGMC (OBBTree)", r_moab), ("Double-Down (Embree 4.4)", r_dd), ("AetherMC (Ours)", r_ae)]:
            if not r:
                continue
            rate = r["rate_active"] or 0.0
            sp_dag = (rate / r_moab["rate_active"]) if (r_moab and r_moab["rate_active"]) else 0.0
            sp_dd = (rate / r_dd["rate_active"]) if (r_dd and r_dd["rate_active"]) else 0.0
            if r["keff"] is not None:
                phys = f"k={r['keff']:.5f}+/-{r['keff_std']:.5f} lost={r['lost']}"
            elif "tally_mean" in r:
                phys = f"TBR={r['tally_mean']:.5f}+/-{r['tally_std']:.5f} lost={r['lost']}"
            else:
                phys = f"lost={r['lost']}"
            print(f"  {name:<28} {r['init_s']:>8.3f} {r['transport_s']:>10.3f} {rate:>13.1f} {sp_dag:>9.2f}x {sp_dd:>7.2f}x   {phys}")


if __name__ == "__main__":
    run_benchmark_suite()
