"""High-level Python interface to the AetherMC CAD geometry engine."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Sequence

import numpy as np

from ._lib import CAnalyticPatch, CConfig, get_lib


class BoundaryCondition(IntEnum):
    TRANSMISSION = 0
    VACUUM = 1
    REFLECTIVE = 2


class AnalyticKind(IntEnum):
    FREEFORM = 0
    SPHERE = 1
    GCYL = 2
    REVOLUTION_Z = 3
    DISK = 4


@dataclass
class Config:
    enable_csdf: bool = True
    enable_convex_fastpath: bool = True
    enable_bvh8: bool = True
    csdf_target_res: int = 64
    max_convex_planes: int = 48
    small_vol_tri_threshold: int = 16
    neg_hit_tol: float = 1e-11
    enable_analytic_surfaces: bool = False

    def to_c(self) -> CConfig:
        return CConfig(
            enable_csdf=int(self.enable_csdf),
            enable_convex_fastpath=int(self.enable_convex_fastpath),
            enable_bvh8=int(self.enable_bvh8),
            csdf_target_res=int(self.csdf_target_res),
            max_convex_planes=int(self.max_convex_planes),
            small_vol_tri_threshold=int(self.small_vol_tri_threshold),
            neg_hit_tol=float(self.neg_hit_tol),
            enable_analytic_surfaces=int(self.enable_analytic_surfaces),
        )


@dataclass(frozen=True)
class RayHit:
    dist: float
    surf_idx: int
    next_vol_idx: int
    tri_id: int
    short_circuited: bool


@dataclass(frozen=True)
class BuildStats:
    num_volumes: int
    num_surfaces: int
    num_unique_tris: int
    num_volume_tri_refs: int
    num_convex_volumes: int
    num_small_volumes: int
    num_bvh_volumes: int
    num_inscribed_volumes: int
    csdf_shape: tuple[int, int, int]
    csdf_interior_voxels: int
    csdf_total_voxels: int
    build_time_bvh_ms: float
    build_time_csdf_ms: float
    build_time_total_ms: float
    memory_bytes: int
    num_non_watertight_volumes: int = 0


@dataclass(frozen=True)
class VolumeInfo:
    vol_idx: int
    global_id: int
    material: str
    is_implicit_complement: bool = False
    is_graveyard: bool = False


@dataclass(frozen=True)
class SurfaceInfo:
    surf_idx: int
    global_id: int
    fwd_vol_idx: int
    bwd_vol_idx: int
    boundary_condition: BoundaryCondition = BoundaryCondition.TRANSMISSION


@dataclass(frozen=True)
class AnalyticPatch:
    surf_idx: int
    kind: AnalyticKind
    sign_fwd: float = 1.0
    p0: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ax: tuple[float, float, float] = (0.0, 0.0, 1.0)
    r: float = 0.0
    r_in: float = 0.0
    len: float = 0.0
    has_caps: bool = False
    has_sector: bool = False
    sec_n0: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sec_n1: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_c(self) -> CAnalyticPatch:
        return CAnalyticPatch(
            surf_idx=int(self.surf_idx),
            kind=int(self.kind),
            has_caps=int(bool(self.has_caps)),
            has_sector=int(bool(self.has_sector)),
            pad=0,
            sign_fwd=float(self.sign_fwd),
            p0=(ctypes.c_double * 3)(*(float(x) for x in self.p0)),
            ax=(ctypes.c_double * 3)(*(float(x) for x in self.ax)),
            r=float(self.r),
            r_in=float(self.r_in),
            len=float(self.len),
            sec_n0=(ctypes.c_double * 3)(*(float(x) for x in self.sec_n0)),
            sec_n1=(ctypes.c_double * 3)(*(float(x) for x in self.sec_n1)),
        )


class Engine:
    """Watertight AVX-512 BVH8 + Conservative SDF CAD geometry engine."""

    def __init__(self, config: Optional[Config] = None) -> None:
        self._lib = get_lib()
        self.config = config or Config()
        c_cfg = self.config.to_c()
        self._handle = self._lib.aethermc_create(ctypes.byref(c_cfg))
        if not self._handle:
            raise MemoryError("Failed to allocate AetherMC engine")
        self.volumes: list[VolumeInfo] = []
        self.surfaces: list[SurfaceInfo] = []
        self._mesh_cache: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, list[AnalyticPatch]]] = None

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.aethermc_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @classmethod
    def from_arrays(
        cls,
        vertices: np.ndarray,
        triangles: np.ndarray,
        tri_surf_idx: np.ndarray,
        volumes: Sequence[VolumeInfo],
        surfaces: Sequence[SurfaceInfo],
        config: Optional[Config] = None,
        analytic_patches: Optional[Sequence[AnalyticPatch]] = None,
    ) -> "Engine":
        eng = cls(config=config)
        eng.build_from_arrays(
            vertices, triangles, tri_surf_idx, volumes, surfaces, analytic_patches=analytic_patches
        )
        return eng

    def build_from_arrays(
        self,
        vertices: np.ndarray,
        triangles: np.ndarray,
        tri_surf_idx: np.ndarray,
        volumes: Sequence[VolumeInfo],
        surfaces: Sequence[SurfaceInfo],
        analytic_patches: Optional[Sequence[AnalyticPatch]] = None,
    ) -> None:
        patches = list(analytic_patches) if analytic_patches else []
        verts = np.ascontiguousarray(vertices, dtype=np.float64)
        tris = np.ascontiguousarray(triangles, dtype=np.int32)
        tsurf = np.ascontiguousarray(tri_surf_idx, dtype=np.int32)

        if verts.size == 0 and tris.size == 0 and patches:
            verts = np.zeros((0, 3), dtype=np.float64)
            tris = np.zeros((0, 3), dtype=np.int32)
            tsurf = np.zeros((0,), dtype=np.int32)

        if verts.ndim != 2 or verts.shape[1] != 3 or (not patches and verts.shape[0] <= 0):
            raise ValueError(f"vertices must have shape (N, 3) with N > 0, got {verts.shape}")
        if tris.ndim != 2 or tris.shape[1] != 3 or (not patches and tris.shape[0] <= 0):
            raise ValueError(f"triangles must have shape (M, 3) with M > 0, got {tris.shape}")
        if tsurf.ndim != 1 or len(tsurf) != len(tris):
            raise ValueError(f"tri_surf_idx must be 1D with length {len(tris)}, got shape {tsurf.shape}")

        n_vols = len(volumes)
        n_surfs = len(surfaces)
        if n_vols <= 0 or n_surfs <= 0:
            raise ValueError(f"volumes and surfaces must be non-empty (got {n_vols} vols, {n_surfs} surfs)")
        if verts.size > 0 and not np.all(np.isfinite(verts)):
            raise ValueError("vertices contain non-finite coordinates")
        if tris.size > 0:
            if len(verts) == 0:
                raise ValueError("triangles provided with empty vertices")
            if np.any(tris < 0) or np.any(tris >= len(verts)):
                raise ValueError("triangles contain out-of-range vertex index")
            if np.any(tsurf < 0) or np.any(tsurf >= n_surfs):
                raise ValueError("tri_surf_idx contains out-of-range surface index")

        vol_gids = np.array([v.global_id for v in volumes], dtype=np.int32)
        vol_ic = np.array([1 if v.is_implicit_complement else 0 for v in volumes], dtype=np.int8)
        vol_gy = np.array([1 if v.is_graveyard else 0 for v in volumes], dtype=np.int8)

        surf_gids = np.array([s.global_id for s in surfaces], dtype=np.int32)
        surf_fwd = np.array([s.fwd_vol_idx for s in surfaces], dtype=np.int32)
        surf_bwd = np.array([s.bwd_vol_idx for s in surfaces], dtype=np.int32)
        if np.any(surf_fwd < -1) or np.any(surf_fwd >= n_vols) or np.any(surf_bwd < -1) or np.any(surf_bwd >= n_vols):
            raise ValueError("surface fwd_vol_idx/bwd_vol_idx out of range [-1, n_vols)")
        surf_bcs = np.array([int(s.boundary_condition) for s in surfaces], dtype=np.uint8)
        if np.any(surf_bcs > int(BoundaryCondition.REFLECTIVE)):
            raise ValueError("surface boundary_condition out of range")

        for p in patches:
            if p.surf_idx < 0 or p.surf_idx >= n_surfs:
                raise ValueError(f"AnalyticPatch surf_idx {p.surf_idx} out of range [0, {n_surfs})")

        v_ptr = verts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if len(verts) > 0 else ctypes.POINTER(ctypes.c_double)()
        t_ptr = tris.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if len(tris) > 0 else ctypes.POINTER(ctypes.c_int32)()
        ts_ptr = tsurf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if len(tsurf) > 0 else ctypes.POINTER(ctypes.c_int32)()

        if patches:
            c_patches = (CAnalyticPatch * len(patches))(*(p.to_c() for p in patches))
            ok = self._lib.aethermc_build_analytic(
                self._handle,
                len(verts), v_ptr,
                len(tris), t_ptr, ts_ptr,
                n_vols,
                vol_gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                vol_ic.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                vol_gy.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                n_surfs,
                surf_gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                surf_fwd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                surf_bwd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                surf_bcs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                len(patches),
                c_patches,
            )
        else:
            ok = self._lib.aethermc_build(
                self._handle,
                len(verts), v_ptr,
                len(tris), t_ptr, ts_ptr,
                n_vols,
                vol_gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                vol_ic.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                vol_gy.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                n_surfs,
                surf_gids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                surf_fwd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                surf_bwd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                surf_bcs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        if not ok:
            raise RuntimeError("AetherMC engine build failed (check mesh inputs)")

        self.volumes = list(volumes)
        self.surfaces = list(surfaces)
        self._mesh_cache = (verts, tris, tsurf, patches)

    def export_amc(self, filename) -> None:
        """Export this engine's welded geometry & topology to a compact .amc binary file."""
        if self._mesh_cache is None:
            raise RuntimeError("No mesh data available to export")
        from .io_amc import save_amc
        verts, tris, tsurf, patches = self._mesh_cache
        save_amc(filename, verts, tris, tsurf, self.volumes, self.surfaces, analytic_patches=patches)

    @property
    def num_volumes(self) -> int:
        return len(self.volumes)

    @property
    def num_surfaces(self) -> int:
        return len(self.surfaces)

    def ray_fire(
        self,
        vol_idx: int,
        origin: Sequence[float],
        direction: Sequence[float],
        max_dist: float = float("inf"),
        exclude_tri_id: int = -1,
        ray_orientation: int = 1,
    ) -> RayHit:
        org = (ctypes.c_double * 3)(float(origin[0]), float(origin[1]), float(origin[2]))
        u = (ctypes.c_double * 3)(float(direction[0]), float(direction[1]), float(direction[2]))
        h = self._lib.aethermc_ray_fire(
            self._handle, int(vol_idx), org, u, float(max_dist), int(exclude_tri_id), int(ray_orientation)
        )
        return RayHit(
            dist=h.dist,
            surf_idx=h.surf_idx,
            next_vol_idx=h.next_vol_idx,
            tri_id=h.tri_id,
            short_circuited=bool(h.short_circuited),
        )

    def ray_fire_batch(
        self,
        vol_indices: np.ndarray,
        origins: np.ndarray,
        directions: np.ndarray,
        max_dists: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """OpenMP-parallel vectorized ray_fire over N rays.

        Returns (dists, surf_indices, next_vol_indices, tri_ids).
        """
        v_arr = np.ascontiguousarray(vol_indices, dtype=np.int32).reshape(-1)
        o_arr = np.ascontiguousarray(origins, dtype=np.float64).reshape(-1, 3)
        d_arr = np.ascontiguousarray(directions, dtype=np.float64).reshape(-1, 3)
        n = len(v_arr)
        if len(o_arr) != n or len(d_arr) != n:
            raise ValueError("vol_indices, origins, and directions must have matching lengths")

        md_ptr = ctypes.POINTER(ctypes.c_double)()
        if max_dists is not None:
            md_arr = np.ascontiguousarray(max_dists, dtype=np.float64).reshape(-1)
            if len(md_arr) != n:
                raise ValueError("max_dists must have length N")
            md_ptr = md_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        out_dists = np.empty(n, dtype=np.float64)
        out_surfs = np.empty(n, dtype=np.int32)
        out_next = np.empty(n, dtype=np.int32)
        out_tids = np.empty(n, dtype=np.int32)

        self._lib.aethermc_ray_fire_batch(
            self._handle,
            n,
            v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            o_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            md_ptr,
            out_dists.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_surfs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_next.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_tids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out_dists, out_surfs, out_next, out_tids

    def point_in_volume(
        self,
        vol_idx: int,
        point: Sequence[float],
        direction: Optional[Sequence[float]] = None,
    ) -> bool:
        pt = (ctypes.c_double * 3)(float(point[0]), float(point[1]), float(point[2]))
        u_ptr = (
            (ctypes.c_double * 3)(float(direction[0]), float(direction[1]), float(direction[2]))
            if direction is not None
            else ctypes.POINTER(ctypes.c_double)()
        )
        return bool(self._lib.aethermc_point_in_volume(self._handle, int(vol_idx), pt, u_ptr))

    def find_volume(
        self,
        point: Sequence[float],
        direction: Optional[Sequence[float]] = None,
    ) -> int:
        pt = (ctypes.c_double * 3)(float(point[0]), float(point[1]), float(point[2]))
        u_ptr = (
            (ctypes.c_double * 3)(float(direction[0]), float(direction[1]), float(direction[2]))
            if direction is not None
            else ctypes.POINTER(ctypes.c_double)()
        )
        return int(self._lib.aethermc_find_volume(self._handle, pt, u_ptr))

    def find_volume_batch(
        self,
        points: np.ndarray,
        directions: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        d_ptr = ctypes.POINTER(ctypes.c_double)()
        if directions is not None:
            dirs = np.ascontiguousarray(directions, dtype=np.float64).reshape(-1, 3)
            if len(dirs) != n:
                raise ValueError("directions must match points length")
            d_ptr = dirs.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        out = np.empty(n, dtype=np.int32)
        self._lib.aethermc_find_volume_batch(
            self._handle,
            n,
            pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            d_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out

    def get_normal(
        self,
        surf_idx: int,
        point: Sequence[float],
        last_tri_id: int = -1,
    ) -> np.ndarray:
        pt = (ctypes.c_double * 3)(float(point[0]), float(point[1]), float(point[2]))
        out = (ctypes.c_double * 3)()
        self._lib.aethermc_get_normal(self._handle, int(surf_idx), pt, out, int(last_tri_id))
        return np.array([out[0], out[1], out[2]], dtype=np.float64)

    def next_volume(self, surf_idx: int, curr_vol_idx: int) -> int:
        return int(self._lib.aethermc_next_volume(self._handle, int(surf_idx), int(curr_vol_idx)))

    def resolve_next_volume(
        self,
        surf_idx: int,
        curr_vol_idx: int,
        hit_pt: Sequence[float],
        direction: Sequence[float],
    ) -> int:
        pt = (ctypes.c_double * 3)(float(hit_pt[0]), float(hit_pt[1]), float(hit_pt[2]))
        u = (ctypes.c_double * 3)(float(direction[0]), float(direction[1]), float(direction[2]))
        return int(self._lib.aethermc_resolve_next_volume(self._handle, int(surf_idx), int(curr_vol_idx), pt, u))

    def measure_volume(self, vol_idx: int) -> float:
        return float(self._lib.aethermc_measure_volume(self._handle, int(vol_idx)))

    def measure_area(self, surf_idx: int) -> float:
        return float(self._lib.aethermc_measure_area(self._handle, int(surf_idx)))

    def volume_bbox(self, vol_idx: int) -> tuple[np.ndarray, np.ndarray]:
        mn = (ctypes.c_double * 3)()
        mx = (ctypes.c_double * 3)()
        self._lib.aethermc_volume_bbox(self._handle, int(vol_idx), mn, mx)
        return np.array([mn[0], mn[1], mn[2]]), np.array([mx[0], mx[1], mx[2]])

    def volume_is_watertight(self, vol_idx: int) -> bool:
        return bool(self._lib.aethermc_volume_is_watertight(self._handle, int(vol_idx)))

    @property
    def is_watertight(self) -> bool:
        return bool(self._lib.aethermc_is_watertight(self._handle))

    def stats(self) -> BuildStats:
        s = self._lib.aethermc_stats(self._handle)
        return BuildStats(
            num_volumes=s.num_volumes,
            num_surfaces=s.num_surfaces,
            num_unique_tris=s.num_unique_tris,
            num_volume_tri_refs=s.num_volume_tri_refs,
            num_convex_volumes=s.num_convex_volumes,
            num_small_volumes=s.num_small_volumes,
            num_bvh_volumes=s.num_bvh_volumes,
            num_inscribed_volumes=s.num_inscribed_volumes,
            csdf_shape=(s.csdf_nx, s.csdf_ny, s.csdf_nz),
            csdf_interior_voxels=s.csdf_interior_voxels,
            csdf_total_voxels=s.csdf_total_voxels,
            build_time_bvh_ms=s.build_time_bvh_ms,
            build_time_csdf_ms=s.build_time_csdf_ms,
            build_time_total_ms=s.build_time_total_ms,
            memory_bytes=s.memory_bytes,
            num_non_watertight_volumes=s.num_non_watertight_volumes,
        )
