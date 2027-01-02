"""Compact zero-dependency .amc binary container reader/writer for AetherMC."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .engine import AnalyticKind, AnalyticPatch, BoundaryCondition, Config, Engine, SurfaceInfo, VolumeInfo

_AMC_MAGIC = b"AETHERMC"
_AMC_VERSION = 1
_AMC_VERSION_V2 = 2
_PATCH_STRUCT = struct.Struct("<iBBBx16d")


def save_amc(
    filename: Union[str, Path],
    vertices: np.ndarray,
    triangles: np.ndarray,
    tri_surf_idx: np.ndarray,
    volumes: Sequence[VolumeInfo],
    surfaces: Sequence[SurfaceInfo],
    analytic_patches: Optional[Sequence[AnalyticPatch]] = None,
) -> Path:
    """Write a complete AetherMC geometry & topology assembly to a compact .amc binary file."""
    patches = list(analytic_patches) if analytic_patches else []
    verts = np.ascontiguousarray(vertices, dtype="<f8")
    tris = np.ascontiguousarray(triangles, dtype="<i4")
    tsurf = np.ascontiguousarray(tri_surf_idx, dtype="<i4")
    if verts.size == 0 and tris.size == 0 and patches:
        verts = np.zeros((0, 3), dtype="<f8")
        tris = np.zeros((0, 3), dtype="<i4")
        tsurf = np.zeros((0,), dtype="<i4")
    else:
        verts = verts.reshape(-1, 3)
        tris = tris.reshape(-1, 3)
        tsurf = tsurf.reshape(-1)
    if len(tsurf) != len(tris):
        raise ValueError("tri_surf_idx length must match number of triangles")

    ver = _AMC_VERSION_V2 if patches else _AMC_VERSION
    out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(_AMC_MAGIC)
        f.write(struct.pack("<Iiiii", ver, len(verts), len(tris), len(volumes), len(surfaces)))
        if len(verts) > 0:
            f.write(verts.tobytes())
        if len(tris) > 0:
            f.write(tris.tobytes())
            f.write(tsurf.tobytes())
        for v in volumes:
            mb = v.material.encode("utf-8")
            f.write(struct.pack("<iBBI", int(v.global_id), int(v.is_implicit_complement), int(v.is_graveyard), len(mb)))
            if mb:
                f.write(mb)
        for s in surfaces:
            f.write(struct.pack("<iiiB", int(s.global_id), int(s.fwd_vol_idx), int(s.bwd_vol_idx), int(s.boundary_condition)))
        if patches:
            f.write(struct.pack("<I", len(patches)))
            for p in patches:
                f.write(
                    _PATCH_STRUCT.pack(
                        int(p.surf_idx),
                        int(p.kind),
                        int(bool(p.has_caps)),
                        int(bool(p.has_sector)),
                        float(p.sign_fwd),
                        float(p.p0[0]), float(p.p0[1]), float(p.p0[2]),
                        float(p.ax[0]), float(p.ax[1]), float(p.ax[2]),
                        float(p.r),
                        float(p.r_in),
                        float(p.len),
                        float(p.sec_n0[0]), float(p.sec_n0[1]), float(p.sec_n0[2]),
                        float(p.sec_n1[0]), float(p.sec_n1[1]), float(p.sec_n1[2]),
                    )
                )
    return out_path


def load_amc_data(
    filename: Union[str, Path],
    length_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo], list[AnalyticPatch]]:
    """Read a compact .amc binary file (v1 or v2) into NumPy arrays, metadata, and analytic patches."""
    lm = float(length_multiplier)
    if not np.isfinite(lm) or lm <= 0.0:
        raise ValueError(f"length_multiplier must be finite and > 0, got {length_multiplier}")

    path = Path(filename)
    data = path.read_bytes()
    if len(data) < 28 or data[:8] != _AMC_MAGIC:
        raise ValueError(f"Invalid .amc file: {path}")
    ver, n_verts, n_tris, n_vols, n_surfs = struct.unpack_from("<Iiiii", data, 8)
    if ver not in (_AMC_VERSION, _AMC_VERSION_V2):
        raise ValueError(f"Unsupported .amc version {ver} in {path}")
    if (
        n_vols <= 0
        or n_surfs <= 0
        or n_verts < 0
        or n_tris < 0
        or (ver == _AMC_VERSION and (n_verts == 0 or n_tris == 0))
        or (n_tris > 0 and n_verts == 0)
    ):
        raise ValueError(
            f"Corrupt .amc header counts in {path}: "
            f"verts={n_verts}, tris={n_tris}, vols={n_vols}, surfs={n_surfs}"
        )

    min_bytes = (32 if ver == _AMC_VERSION_V2 else 28) + n_verts * 24 + n_tris * 16 + n_vols * 10 + n_surfs * 13
    if len(data) < min_bytes:
        raise ValueError(
            f"Truncated .amc file {path}: expected at least {min_bytes} bytes, got {len(data)}"
        )
    rem_tail_bytes = len(data) - min_bytes
    pos = 28

    if n_verts > 0:
        v_bytes = n_verts * 3 * 8
        vertices = np.frombuffer(data, dtype="<f8", count=n_verts * 3, offset=pos).reshape(n_verts, 3).astype(np.float64, copy=True)
        pos += v_bytes
        if lm != 1.0:
            vertices *= lm
        if not np.all(np.isfinite(vertices)):
            raise ValueError(f"Non-finite vertex coordinates in .amc file: {path}")
    else:
        vertices = np.zeros((0, 3), dtype=np.float64)

    if n_tris > 0:
        t_bytes = n_tris * 3 * 4
        triangles = np.frombuffer(data, dtype="<i4", count=n_tris * 3, offset=pos).reshape(n_tris, 3).astype(np.int32, copy=True)
        pos += t_bytes
        if np.any(triangles < 0) or np.any(triangles >= n_verts):
            raise ValueError(f"Out-of-range triangle vertex index in .amc file: {path}")

        ts_bytes = n_tris * 4
        tri_surf_idx = np.frombuffer(data, dtype="<i4", count=n_tris, offset=pos).astype(np.int32, copy=True)
        pos += ts_bytes
        if np.any(tri_surf_idx < 0) or np.any(tri_surf_idx >= n_surfs):
            raise ValueError(f"Out-of-range tri_surf_idx in .amc file: {path}")
    else:
        triangles = np.zeros((0, 3), dtype=np.int32)
        tri_surf_idx = np.zeros((0,), dtype=np.int32)

    volumes: list[VolumeInfo] = []
    for i in range(n_vols):
        gid, is_ic, is_gy, mlen = struct.unpack_from("<iBBI", data, pos)
        pos += 10
        if mlen > rem_tail_bytes:
            raise ValueError(f"Corrupt material length ({mlen}) in .amc file: {path}")
        rem_tail_bytes -= mlen
        mat = data[pos : pos + mlen].decode("utf-8") if mlen > 0 else ""
        pos += mlen
        volumes.append(VolumeInfo(i, gid, mat, bool(is_ic), bool(is_gy)))

    surfaces: list[SurfaceInfo] = []
    for i in range(n_surfs):
        gid, fwd, bwd, bc = struct.unpack_from("<iiiB", data, pos)
        pos += 13
        if fwd < -1 or fwd >= n_vols or bwd < -1 or bwd >= n_vols:
            raise ValueError(f"Out-of-range volume reference on surface {i} in .amc file: {path}")
        try:
            bc_enum = BoundaryCondition(bc)
        except ValueError as exc:
            raise ValueError(f"Invalid boundary condition ({bc}) on surface {i} in .amc file: {path}") from exc
        surfaces.append(SurfaceInfo(i, gid, fwd, bwd, bc_enum))

    patches: list[AnalyticPatch] = []
    if ver == _AMC_VERSION:
        if rem_tail_bytes != 0:
            raise ValueError(f"Unexpected trailing bytes in .amc file: {path}")
    else:
        (n_patches,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if n_patches == 0 and n_tris == 0:
            raise ValueError(f"Empty .amc v2 file with 0 triangles and 0 analytic patches: {path}")
        if n_patches * _PATCH_STRUCT.size != rem_tail_bytes:
            raise ValueError(f"Corrupt .amc v2 analytic patch block size in {path}")
        for _ in range(n_patches):
            vals = _PATCH_STRUCT.unpack_from(data, pos)
            pos += _PATCH_STRUCT.size
            sidx, kind_raw, hc, hs = vals[0], vals[1], vals[2], vals[3]
            if sidx < 0 or sidx >= n_surfs:
                raise ValueError(f"AnalyticPatch surf_idx {sidx} out of range in {path}")
            kind_enum = AnalyticKind(kind_raw)
            if kind_enum not in (AnalyticKind.SPHERE, AnalyticKind.GCYL, AnalyticKind.REVOLUTION_Z, AnalyticKind.DISK):
                raise ValueError(f"Unsupported AnalyticKind {kind_raw} in {path}")
            sign_fwd = float(vals[4])
            p0 = tuple(float(x) * lm for x in vals[5:8])
            ax = tuple(float(x) * lm if kind_enum == AnalyticKind.REVOLUTION_Z else float(x) for x in vals[8:11])
            r = float(vals[11]) * lm
            r_in = float(vals[12]) * lm
            plen = float(vals[13]) * lm
            sec_n0 = tuple(float(x) for x in vals[14:17])
            sec_n1 = tuple(float(x) for x in vals[17:20])
            patches.append(
                AnalyticPatch(
                    surf_idx=sidx,
                    kind=kind_enum,
                    sign_fwd=sign_fwd,
                    p0=p0,
                    ax=ax,
                    r=r,
                    r_in=r_in,
                    len=plen,
                    has_caps=bool(hc),
                    has_sector=bool(hs),
                    sec_n0=sec_n0,
                    sec_n1=sec_n1,
                )
            )

    return vertices, triangles, tri_surf_idx, volumes, surfaces, patches


def load_amc_arrays(
    filename: Union[str, Path],
    length_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo]]:
    """Read a compact .amc binary file back into NumPy arrays and metadata."""
    verts, tris, tsurf, vols, surfs, _ = load_amc_data(filename, length_multiplier=length_multiplier)
    return verts, tris, tsurf, vols, surfs


def from_amc(
    filename: Union[str, Path],
    config: Optional[Config] = None,
    length_multiplier: float = 1.0,
) -> Engine:
    """Load a compact .amc binary file and build an AetherMC Engine."""
    verts, tris, tsurf, vols, surfs, patches = load_amc_data(filename, length_multiplier=length_multiplier)
    return Engine.from_arrays(verts, tris, tsurf, vols, surfs, config=config, analytic_patches=patches)
