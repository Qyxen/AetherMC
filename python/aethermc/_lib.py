"""Low-level ctypes bindings to libaethermc."""

from __future__ import annotations

import ctypes
import glob
from pathlib import Path


class CConfig(ctypes.Structure):
    _fields_ = [
        ("enable_csdf", ctypes.c_int32),
        ("enable_convex_fastpath", ctypes.c_int32),
        ("enable_bvh8", ctypes.c_int32),
        ("csdf_target_res", ctypes.c_int32),
        ("max_convex_planes", ctypes.c_int32),
        ("small_vol_tri_threshold", ctypes.c_int32),
        ("neg_hit_tol", ctypes.c_double),
        ("enable_analytic_surfaces", ctypes.c_int32),
    ]


class CRayHit(ctypes.Structure):
    _fields_ = [
        ("dist", ctypes.c_double),
        ("surf_idx", ctypes.c_int32),
        ("next_vol_idx", ctypes.c_int32),
        ("tri_id", ctypes.c_int32),
        ("short_circuited", ctypes.c_int32),
    ]


class CAnalyticPatch(ctypes.Structure):
    _fields_ = [
        ("surf_idx", ctypes.c_int32),
        ("kind", ctypes.c_uint8),
        ("has_caps", ctypes.c_uint8),
        ("has_sector", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("sign_fwd", ctypes.c_double),
        ("p0", ctypes.c_double * 3),
        ("ax", ctypes.c_double * 3),
        ("r", ctypes.c_double),
        ("r_in", ctypes.c_double),
        ("len", ctypes.c_double),
        ("sec_n0", ctypes.c_double * 3),
        ("sec_n1", ctypes.c_double * 3),
    ]


class CStats(ctypes.Structure):
    _fields_ = [
        ("num_volumes", ctypes.c_int32),
        ("num_surfaces", ctypes.c_int32),
        ("num_unique_tris", ctypes.c_int32),
        ("num_volume_tri_refs", ctypes.c_int32),
        ("num_convex_volumes", ctypes.c_int32),
        ("num_small_volumes", ctypes.c_int32),
        ("num_bvh_volumes", ctypes.c_int32),
        ("num_inscribed_volumes", ctypes.c_int32),
        ("csdf_nx", ctypes.c_int32),
        ("csdf_ny", ctypes.c_int32),
        ("csdf_nz", ctypes.c_int32),
        ("csdf_interior_voxels", ctypes.c_int32),
        ("csdf_total_voxels", ctypes.c_int32),
        ("build_time_bvh_ms", ctypes.c_double),
        ("build_time_csdf_ms", ctypes.c_double),
        ("build_time_total_ms", ctypes.c_double),
        ("memory_bytes", ctypes.c_uint64),
        ("num_non_watertight_volumes", ctypes.c_int32),
    ]


class CTetMeshStats(ctypes.Structure):
    _fields_ = [
        ("num_vertices", ctypes.c_int32),
        ("num_tets", ctypes.c_int32),
        ("num_boundary_faces", ctypes.c_int32),
        ("total_volume", ctypes.c_double),
        ("build_time_ms", ctypes.c_double),
        ("memory_bytes", ctypes.c_uint64),
    ]


_LIB = None


def _find_library() -> str:
    pkg_dir = Path(__file__).resolve().parent
    patterns = [
        str(pkg_dir / "_libaethermc*.so"),
        str(pkg_dir / "_libaethermc*.dylib"),
        str(pkg_dir / "_libaethermc*.pyd"),
        str(pkg_dir / "libaethermc.so"),
        str(pkg_dir.parent.parent / "build_cmake" / "libaethermc.so"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return matches[0]
    raise RuntimeError(
        "Could not locate compiled AetherMC shared library (_libaethermc). "
        "Install with `pip install -e .` from the AetherMC repository root."
    )


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib = ctypes.CDLL(_find_library())

    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f64 = ctypes.c_double
    p_f64 = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_i8 = ctypes.POINTER(ctypes.c_int8)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)

    lib.aethermc_default_config.argtypes = []
    lib.aethermc_default_config.restype = CConfig

    lib.aethermc_create.argtypes = [ctypes.POINTER(CConfig)]
    lib.aethermc_create.restype = c_vp

    lib.aethermc_destroy.argtypes = [c_vp]
    lib.aethermc_destroy.restype = None

    lib.aethermc_build.argtypes = [
        c_vp, c_i32, p_f64, c_i32, p_i32, p_i32,
        c_i32, p_i32, p_i8, p_i8,
        c_i32, p_i32, p_i32, p_i32, p_u8,
    ]
    lib.aethermc_build.restype = c_i32

    lib.aethermc_build_analytic.argtypes = [
        c_vp, c_i32, p_f64, c_i32, p_i32, p_i32,
        c_i32, p_i32, p_i8, p_i8,
        c_i32, p_i32, p_i32, p_i32, p_u8,
        c_i32, ctypes.POINTER(CAnalyticPatch),
    ]
    lib.aethermc_build_analytic.restype = c_i32

    lib.aethermc_ray_fire.argtypes = [c_vp, c_i32, p_f64, p_f64, c_f64, c_i32, c_i32]
    lib.aethermc_ray_fire.restype = CRayHit

    lib.aethermc_ray_fire_batch.argtypes = [
        c_vp, c_i64, p_i32, p_f64, p_f64, p_f64, p_f64, p_i32, p_i32, p_i32
    ]
    lib.aethermc_ray_fire_batch.restype = None

    lib.aethermc_point_in_volume.argtypes = [c_vp, c_i32, p_f64, p_f64]
    lib.aethermc_point_in_volume.restype = c_i32

    lib.aethermc_find_volume.argtypes = [c_vp, p_f64, p_f64]
    lib.aethermc_find_volume.restype = c_i32

    lib.aethermc_find_volume_batch.argtypes = [c_vp, c_i64, p_f64, p_f64, p_i32]
    lib.aethermc_find_volume_batch.restype = None

    lib.aethermc_get_normal.argtypes = [c_vp, c_i32, p_f64, p_f64, c_i32]
    lib.aethermc_get_normal.restype = None

    lib.aethermc_next_volume.argtypes = [c_vp, c_i32, c_i32]
    lib.aethermc_next_volume.restype = c_i32

    lib.aethermc_resolve_next_volume.argtypes = [c_vp, c_i32, c_i32, p_f64, p_f64]
    lib.aethermc_resolve_next_volume.restype = c_i32

    lib.aethermc_measure_volume.argtypes = [c_vp, c_i32]
    lib.aethermc_measure_volume.restype = c_f64

    lib.aethermc_measure_area.argtypes = [c_vp, c_i32]
    lib.aethermc_measure_area.restype = c_f64

    lib.aethermc_volume_bbox.argtypes = [c_vp, c_i32, p_f64, p_f64]
    lib.aethermc_volume_bbox.restype = None

    lib.aethermc_volume_is_watertight.argtypes = [c_vp, c_i32]
    lib.aethermc_volume_is_watertight.restype = c_i32

    lib.aethermc_is_watertight.argtypes = [c_vp]
    lib.aethermc_is_watertight.restype = c_i32

    lib.aethermc_stats.argtypes = [c_vp]
    lib.aethermc_stats.restype = CStats

    # TetMesh C ABI
    c_cp = ctypes.c_char_p
    p_cp = ctypes.POINTER(ctypes.c_char_p)
    p_p_f64 = ctypes.POINTER(p_f64)

    lib.aethermc_tetmesh_create.argtypes = []
    lib.aethermc_tetmesh_create.restype = c_vp

    lib.aethermc_tetmesh_destroy.argtypes = [c_vp]
    lib.aethermc_tetmesh_destroy.restype = None

    lib.aethermc_tetmesh_build.argtypes = [c_vp, c_i32, p_f64, c_i32, p_i32, c_f64]
    lib.aethermc_tetmesh_build.restype = c_i32

    lib.aethermc_tetmesh_load_file.argtypes = [c_vp, c_cp, c_f64]
    lib.aethermc_tetmesh_load_file.restype = c_i32

    lib.aethermc_tetmesh_save_amsh.argtypes = [c_vp, c_cp]
    lib.aethermc_tetmesh_save_amsh.restype = c_i32

    lib.aethermc_tetmesh_write_vtk.argtypes = [c_vp, c_cp, c_i32, p_cp, p_p_f64]
    lib.aethermc_tetmesh_write_vtk.restype = c_i32

    lib.aethermc_tetmesh_find_element.argtypes = [c_vp, p_f64, p_f64]
    lib.aethermc_tetmesh_find_element.restype = c_i32

    lib.aethermc_tetmesh_find_element_batch.argtypes = [c_vp, c_i64, p_f64, p_i32]
    lib.aethermc_tetmesh_find_element_batch.restype = None

    lib.aethermc_tetmesh_track_segments.argtypes = [c_vp, p_f64, p_f64, p_i32, p_f64, c_i32]
    lib.aethermc_tetmesh_track_segments.restype = c_i32

    lib.aethermc_tetmesh_num_vertices.argtypes = [c_vp]
    lib.aethermc_tetmesh_num_vertices.restype = c_i32

    lib.aethermc_tetmesh_num_tets.argtypes = [c_vp]
    lib.aethermc_tetmesh_num_tets.restype = c_i32

    lib.aethermc_tetmesh_num_boundary_faces.argtypes = [c_vp]
    lib.aethermc_tetmesh_num_boundary_faces.restype = c_i32

    lib.aethermc_tetmesh_volume.argtypes = [c_vp, c_i32]
    lib.aethermc_tetmesh_volume.restype = c_f64

    lib.aethermc_tetmesh_centroid.argtypes = [c_vp, c_i32, p_f64]
    lib.aethermc_tetmesh_centroid.restype = None

    lib.aethermc_tetmesh_vertex.argtypes = [c_vp, c_i32, p_f64]
    lib.aethermc_tetmesh_vertex.restype = None

    lib.aethermc_tetmesh_connectivity.argtypes = [c_vp, c_i32, p_i32]
    lib.aethermc_tetmesh_connectivity.restype = None

    lib.aethermc_tetmesh_bbox.argtypes = [c_vp, p_f64, p_f64]
    lib.aethermc_tetmesh_bbox.restype = None

    lib.aethermc_tetmesh_stats.argtypes = [c_vp]
    lib.aethermc_tetmesh_stats.restype = CTetMeshStats

    _LIB = lib
    return _LIB
