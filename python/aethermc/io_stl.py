"""Native binary & ASCII STL assembly reader with vertex welding and shared-face stitching."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import numpy as np

from .engine import BoundaryCondition, Config, Engine, SurfaceInfo, VolumeInfo

_BINARY_STL_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)


def read_stl_triangles(filename: Union[str, Path]) -> np.ndarray:
    """Read a binary or ASCII STL file into an (N_tris, 3, 3) float64 array of triangle vertices."""
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f"STL file not found: {path}")

    data = path.read_bytes()
    if len(data) >= 84:
        n_tris = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n_tris == len(data):
            rec = np.frombuffer(data, dtype=_BINARY_STL_DTYPE, offset=84, count=n_tris)
            tris = np.empty((n_tris, 3, 3), dtype=np.float64)
            tris[:, 0, :] = rec["v0"]
            tris[:, 1, :] = rec["v1"]
            tris[:, 2, :] = rec["v2"]
            return tris

    # Parse ASCII STL
    text = data.decode("utf-8", errors="ignore")
    verts: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("vertex ") or s.startswith("vertex\t"):
            parts = s.split()
            if len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if len(verts) == 0 or len(verts) % 3 != 0:
        raise ValueError(f"Invalid ASCII STL file {path}: found {len(verts)} vertex entries")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def write_stl_binary(
    filename: Union[str, Path],
    vertices: np.ndarray,
    triangles: np.ndarray,
    header: str = "AetherMC Binary STL",
) -> None:
    """Write a triangle mesh to a binary STL file."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    n = len(tris)
    rec = np.zeros(n, dtype=_BINARY_STL_DTYPE)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    nrm = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    lens = np.where(lens > 0.0, lens, 1.0)
    rec["normal"] = (nrm / lens).astype(np.float32)
    rec["v0"] = v0.astype(np.float32)
    rec["v1"] = v1.astype(np.float32)
    rec["v2"] = v2.astype(np.float32)

    hdr = header.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    Path(filename).write_bytes(hdr + struct.pack("<I", n) + rec.tobytes())


def _signed_volume(tris_xyz: np.ndarray) -> float:
    v0 = tris_xyz[:, 0, :]
    v1 = tris_xyz[:, 1, :]
    v2 = tris_xyz[:, 2, :]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _make_box_tris(mn: np.ndarray, mx: np.ndarray) -> np.ndarray:
    x0, y0, z0 = mn
    x1, y1, z1 = mx
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    idx = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return v[idx]


StlSpec = Union[
    str,
    Path,
    Mapping[str, Union[str, Path, Sequence[Union[str, Path]]]],
    Sequence[tuple[str, Union[str, Path]]],
]


def load_stl_arrays(
    sources: StlSpec,
    *,
    material: str = "material_1",
    length_multiplier: float = 1.0,
    merge_tol: float = 1e-7,
    auto_orient: bool = True,
    auto_graveyard: bool = False,
    graveyard_padding: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo]]:
    """Load one or more STL files into a welded, stitched AetherMC mesh assembly.

    - Supports a single STL path, a dict `{material: path_or_paths}`, or a sequence of `(material, path)`.
    - Automatically welds shared vertices within `merge_tol`.
    - Automatically verifies outward orientation via signed volume (`auto_orient=True`).
    - Automatically detects conformal shared faces between touching volumes and stitches them
      into single two-sided topological surfaces `(fwd_vol, bwd_vol)`.
    - Automatically adds an implicit complement volume (and optional graveyard box).
    """
    parts: list[tuple[str, Path]] = []
    if isinstance(sources, (str, Path)):
        parts.append((material, Path(sources)))
    elif isinstance(sources, Mapping):
        for mat_name, val in sources.items():
            if isinstance(val, (str, Path)):
                parts.append((str(mat_name), Path(val)))
            else:
                for p in val:
                    parts.append((str(mat_name), Path(p)))
    else:
        for mat_name, p in sources:
            parts.append((str(mat_name), Path(p)))

    if not parts:
        raise ValueError("No STL files provided")

    # 1. Read all STL parts and enforce outward orientation
    part_tris: list[np.ndarray] = []
    volumes: list[VolumeInfo] = []
    for vol_idx, (mat_name, path) in enumerate(parts):
        t_xyz = read_stl_triangles(path)
        if length_multiplier != 1.0:
            t_xyz = t_xyz * float(length_multiplier)
        if auto_orient and len(t_xyz) > 0 and _signed_volume(t_xyz) < 0.0:
            t_xyz = t_xyz[:, [0, 2, 1], :].copy()
        part_tris.append(t_xyz)
        volumes.append(
            VolumeInfo(
                vol_idx=vol_idx,
                global_id=vol_idx + 1,
                material=mat_name,
                is_implicit_complement=False,
                is_graveyard=(mat_name.lower() == "graveyard"),
            )
        )

    n_user_vols = len(volumes)
    ic_idx = n_user_vols
    gy_idx = -1

    # Optional automatic graveyard shell enclosing all parts
    gy_inner_tris = None
    gy_outer_tris = None
    if auto_graveyard:
        all_pts = np.vstack([t.reshape(-1, 3) for t in part_tris if len(t) > 0])
        mn = all_pts.min(axis=0)
        mx = all_pts.max(axis=0)
        pad = float(graveyard_padding)
        gy_inner_tris = _make_box_tris(mn - pad, mx + pad)
        gy_outer_tris = _make_box_tris(mn - 2.0 * pad, mx + 2.0 * pad)
        gy_idx = n_user_vols
        ic_idx = n_user_vols + 1
        volumes.append(
            VolumeInfo(
                vol_idx=gy_idx,
                global_id=gy_idx + 1,
                material="graveyard",
                is_implicit_complement=False,
                is_graveyard=True,
            )
        )

    volumes.append(
        VolumeInfo(
            vol_idx=ic_idx,
            global_id=ic_idx + 1,
            material="void",
            is_implicit_complement=True,
            is_graveyard=False,
        )
    )

    # 2. Global quantized vertex welding
    all_raw_chunks = list(part_tris)
    if gy_inner_tris is not None:
        all_raw_chunks.extend([gy_inner_tris, gy_outer_tris])
    flat_xyz = np.vstack([c.reshape(-1, 3) for c in all_raw_chunks])

    if merge_tol > 0.0:
        quant = np.round(flat_xyz / float(merge_tol)).astype(np.int64)
        # Lexicographic unique via structured void view (fast, C-speed NumPy)
        q_view = np.ascontiguousarray(quant).view(np.dtype((np.void, quant.dtype.itemsize * 3))).ravel()
        _, uniq_idx, inv_idx = np.unique(q_view, return_index=True, return_inverse=True)
        vertices = np.ascontiguousarray(flat_xyz[uniq_idx], dtype=np.float64)
        flat_vids = inv_idx.astype(np.int32)
    else:
        vertices = np.ascontiguousarray(flat_xyz, dtype=np.float64)
        flat_vids = np.arange(len(flat_xyz), dtype=np.int32)

    # Slice welded triangle indices back per volume
    offset = 0
    vol_tri_ids: list[np.ndarray] = []
    for c in part_tris:
        n_t = len(c)
        vol_tri_ids.append(flat_vids[offset : offset + 3 * n_t].reshape(n_t, 3))
        offset += 3 * n_t

    gy_inner_ids = None
    gy_outer_ids = None
    if gy_inner_tris is not None:
        n_i = len(gy_inner_tris)
        gy_inner_ids = flat_vids[offset : offset + 3 * n_i].reshape(n_i, 3)
        offset += 3 * n_i
        n_o = len(gy_outer_tris)
        gy_outer_ids = flat_vids[offset : offset + 3 * n_o].reshape(n_o, 3)
        offset += 3 * n_o

    # 3. Conformal shared-face stitching:
    # Map sorted vertex triple (a, b, c) -> list of (vol_idx, oriented_tri)
    face_owners: dict[tuple[int, int, int], list[tuple[int, tuple[int, int, int]]]] = {}
    for v_idx, tids in enumerate(vol_tri_ids):
        for i0, i1, i2 in tids.tolist():
            if i0 == i1 or i1 == i2 or i2 == i0:
                continue  # drop degenerate zero-area triangles
            key = tuple(sorted((i0, i1, i2)))
            face_owners.setdefault(key, []).append((v_idx, (i0, i1, i2)))

    # Group triangles into surfaces by (fwd_vol_idx, bwd_vol_idx) pair
    pair_to_tris: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for owners in face_owners.values():
        if len(owners) == 1:
            v_fwd, tri = owners[0]
            pair_to_tris.setdefault((v_fwd, ic_idx), []).append(tri)
        elif len(owners) == 2 and owners[0][0] != owners[1][0]:
            # Shared conformal interface between two touching volumes!
            # Keep first volume's outward winding -> fwd = owners[0][0], bwd = owners[1][0]
            v_fwd, tri = owners[0]
            v_bwd = owners[1][0]
            pair_to_tris.setdefault((v_fwd, v_bwd), []).append(tri)
        else:
            # Non-manifold / overlapping duplicate: attach each distinct owner to implicit complement
            for v_fwd, tri in owners:
                pair_to_tris.setdefault((v_fwd, ic_idx), []).append(tri)

    surfaces: list[SurfaceInfo] = []
    tri_blocks: list[np.ndarray] = []
    surf_blocks: list[np.ndarray] = []

    for s_idx, ((fwd_v, bwd_v), tlist) in enumerate(sorted(pair_to_tris.items())):
        bc = BoundaryCondition.VACUUM if (volumes[fwd_v].is_graveyard or volumes[bwd_v].is_graveyard) else BoundaryCondition.TRANSMISSION
        surfaces.append(
            SurfaceInfo(
                surf_idx=s_idx,
                global_id=s_idx + 1,
                fwd_vol_idx=fwd_v,
                bwd_vol_idx=bwd_v,
                boundary_condition=bc,
            )
        )
        arr = np.asarray(tlist, dtype=np.int32)
        tri_blocks.append(arr)
        surf_blocks.append(np.full(len(arr), s_idx, dtype=np.int32))

    # Append automatic graveyard inner & outer surfaces if enabled
    if gy_inner_ids is not None and gy_outer_ids is not None:
        s_in = len(surfaces)
        surfaces.append(
            SurfaceInfo(
                surf_idx=s_in,
                global_id=s_in + 1,
                fwd_vol_idx=ic_idx,
                bwd_vol_idx=gy_idx,
                boundary_condition=BoundaryCondition.VACUUM,
            )
        )
        tri_blocks.append(gy_inner_ids)
        surf_blocks.append(np.full(len(gy_inner_ids), s_in, dtype=np.int32))

        s_out = len(surfaces)
        surfaces.append(
            SurfaceInfo(
                surf_idx=s_out,
                global_id=s_out + 1,
                fwd_vol_idx=gy_idx,
                bwd_vol_idx=ic_idx,
                boundary_condition=BoundaryCondition.VACUUM,
            )
        )
        tri_blocks.append(gy_outer_ids)
        surf_blocks.append(np.full(len(gy_outer_ids), s_out, dtype=np.int32))

    triangles = np.ascontiguousarray(np.vstack(tri_blocks), dtype=np.int32)
    tri_surf_idx = np.ascontiguousarray(np.concatenate(surf_blocks), dtype=np.int32)
    return vertices, triangles, tri_surf_idx, volumes, surfaces


def from_stl(
    sources: StlSpec,
    *,
    material: str = "material_1",
    config: Optional[Config] = None,
    length_multiplier: float = 1.0,
    merge_tol: float = 1e-7,
    auto_orient: bool = True,
    auto_graveyard: bool = False,
    graveyard_padding: float = 5.0,
) -> Engine:
    """Load one or more STL files (binary or ASCII) and build an AetherMC Engine."""
    verts, tris, tsurf, vols, surfs = load_stl_arrays(
        sources,
        material=material,
        length_multiplier=length_multiplier,
        merge_tol=merge_tol,
        auto_orient=auto_orient,
        auto_graveyard=auto_graveyard,
        graveyard_padding=graveyard_padding,
    )
    return Engine.from_arrays(verts, tris, tsurf, vols, surfs, config=config)
