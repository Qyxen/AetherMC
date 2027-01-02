"""Compact zero-dependency .amc binary container reader/writer for AetherMC."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from .engine import BoundaryCondition, Config, Engine, SurfaceInfo, VolumeInfo

_AMC_MAGIC = b"AETHERMC"
_AMC_VERSION = 1


def save_amc(
    filename: Union[str, Path],
    vertices: np.ndarray,
    triangles: np.ndarray,
    tri_surf_idx: np.ndarray,
    volumes: Sequence[VolumeInfo],
    surfaces: Sequence[SurfaceInfo],
) -> Path:
    """Write a complete AetherMC geometry & topology assembly to a compact .amc binary file."""
    verts = np.ascontiguousarray(vertices, dtype="<f8").reshape(-1, 3)
    tris = np.ascontiguousarray(triangles, dtype="<i4").reshape(-1, 3)
    tsurf = np.ascontiguousarray(tri_surf_idx, dtype="<i4").reshape(-1)
    if len(tsurf) != len(tris):
        raise ValueError("tri_surf_idx length must match number of triangles")

    out_path = Path(filename)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(_AMC_MAGIC)
        f.write(struct.pack("<Iiiii", _AMC_VERSION, len(verts), len(tris), len(volumes), len(surfaces)))
        f.write(verts.tobytes())
        f.write(tris.tobytes())
        f.write(tsurf.tobytes())
        for v in volumes:
            mb = v.material.encode("utf-8")
            f.write(struct.pack("<iBBI", int(v.global_id), int(v.is_implicit_complement), int(v.is_graveyard), len(mb)))
            if mb:
                f.write(mb)
        for s in surfaces:
            f.write(struct.pack("<iiiB", int(s.global_id), int(s.fwd_vol_idx), int(s.bwd_vol_idx), int(s.boundary_condition)))
    return out_path


def load_amc_arrays(
    filename: Union[str, Path],
    length_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo]]:
    """Read a compact .amc binary file back into NumPy arrays and metadata."""
    lm = float(length_multiplier)
    if not np.isfinite(lm) or lm <= 0.0:
        raise ValueError(f"length_multiplier must be finite and > 0, got {length_multiplier}")

    path = Path(filename)
    data = path.read_bytes()
    if len(data) < 28 or data[:8] != _AMC_MAGIC:
        raise ValueError(f"Invalid .amc file: {path}")
    ver, n_verts, n_tris, n_vols, n_surfs = struct.unpack_from("<Iiiii", data, 8)
    if ver != _AMC_VERSION:
        raise ValueError(f"Unsupported .amc version {ver} in {path}")
    if n_verts <= 0 or n_tris <= 0 or n_vols <= 0 or n_surfs <= 0:
        raise ValueError(
            f"Corrupt .amc header counts in {path}: "
            f"verts={n_verts}, tris={n_tris}, vols={n_vols}, surfs={n_surfs}"
        )

    min_bytes = 28 + n_verts * 24 + n_tris * 16 + n_vols * 10 + n_surfs * 13
    if len(data) < min_bytes:
        raise ValueError(
            f"Truncated .amc file {path}: expected at least {min_bytes} bytes, got {len(data)}"
        )
    rem_mat_bytes = len(data) - min_bytes
    pos = 28

    v_bytes = n_verts * 3 * 8
    vertices = np.frombuffer(data, dtype="<f8", count=n_verts * 3, offset=pos).reshape(n_verts, 3).astype(np.float64, copy=True)
    pos += v_bytes
    if lm != 1.0:
        vertices *= lm
    if not np.all(np.isfinite(vertices)):
        raise ValueError(f"Non-finite vertex coordinates in .amc file: {path}")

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

    volumes: list[VolumeInfo] = []
    for i in range(n_vols):
        gid, is_ic, is_gy, mlen = struct.unpack_from("<iBBI", data, pos)
        pos += 10
        if mlen > rem_mat_bytes:
            raise ValueError(f"Corrupt material length ({mlen}) in .amc file: {path}")
        rem_mat_bytes -= mlen
        mat = data[pos : pos + mlen].decode("utf-8") if mlen > 0 else ""
        pos += mlen
        volumes.append(VolumeInfo(i, gid, mat, bool(is_ic), bool(is_gy)))

    if rem_mat_bytes != 0:
        raise ValueError(f"Unexpected trailing bytes in .amc file: {path}")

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

    return vertices, triangles, tri_surf_idx, volumes, surfaces


def from_amc(
    filename: Union[str, Path],
    config: Optional[Config] = None,
    length_multiplier: float = 1.0,
) -> Engine:
    """Load a compact .amc binary file and build an AetherMC Engine."""
    verts, tris, tsurf, vols, surfs = load_amc_arrays(filename, length_multiplier=length_multiplier)
    return Engine.from_arrays(verts, tris, tsurf, vols, surfs, config=config)
