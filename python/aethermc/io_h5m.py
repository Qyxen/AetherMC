"""Pure-HDF5 reader for MOAB/DAGMC .h5m CAD geometry files (zero MOAB/DAGMC dependency!)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import h5py
import numpy as np

from .engine import BoundaryCondition, Config, Engine, SurfaceInfo, VolumeInfo

# MOAB MHDF set flag bit indicating range-compressed (start_handle, count) pairs
_MHDF_SET_RANGE_BIT = 0x08


def _decode_bytes(val) -> str:
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        raw = bytes(val)
    elif isinstance(val, np.void):
        raw = val.tobytes()
    else:
        raw = str(val).encode("utf-8")
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()


def _read_tag_map(f: h5py.File, tag_name: str, sets_start_id: int) -> dict[int, object]:
    """Read both dense (/tstt/sets/tags/<tag>) and sparse (/tstt/tags/<tag>/{id_list,values}) tags."""
    out: dict[int, object] = {}
    dense_path = f"tstt/sets/tags/{tag_name}"
    if dense_path in f:
        vals = f[dense_path][:]
        for i, v in enumerate(vals):
            out[sets_start_id + i] = v
    sparse_ids = f"tstt/tags/{tag_name}/id_list"
    sparse_vals = f"tstt/tags/{tag_name}/values"
    if sparse_ids in f and sparse_vals in f:
        ids = f[sparse_ids][:]
        vals = f[sparse_vals][:]
        for h, v in zip(ids, vals):
            out[int(h)] = v
    return out


def _expand_set_contents(
    contents: np.ndarray, start_idx: int, end_idx: int, flags: int
) -> np.ndarray:
    if end_idx < start_idx:
        return np.empty(0, dtype=np.uint64)
    raw = contents[start_idx : end_idx + 1]
    if flags & _MHDF_SET_RANGE_BIT:
        if len(raw) == 0:
            return np.empty(0, dtype=np.uint64)
        starts = raw[0::2]
        counts = raw[1::2]
        parts = [np.arange(int(s), int(s) + int(c), dtype=np.uint64) for s, c in zip(starts, counts)]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.uint64)
    return raw.astype(np.uint64, copy=False)


def load_h5m_arrays(
    filename: Union[str, Path],
    length_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo]]:
    """Parse a MOAB/DAGMC .h5m file directly via h5py without MOAB or DAGMC.

    Returns (vertices, triangles, tri_surf_idx, volumes, surfaces).
    """
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f"H5M file not found: {path}")

    with h5py.File(path, "r") as f:
        # 1. Vertices
        nodes_ds = f["tstt/nodes/coordinates"]
        v_start = int(nodes_ds.attrs["start_id"])
        vertices = np.ascontiguousarray(nodes_ds[:], dtype=np.float64)
        if length_multiplier != 1.0:
            vertices = vertices * float(length_multiplier)

        # 2. Triangles (Tri3)
        if "tstt/elements/Tri3/connectivity" not in f:
            raise ValueError(f"No Tri3 elements found in {path}")
        tri_ds = f["tstt/elements/Tri3/connectivity"]
        t_start = int(tri_ds.attrs["start_id"])
        tri_conn_handles = tri_ds[:]
        n_all_tris = len(tri_conn_handles)
        t_end_excl = t_start + n_all_tris
        all_tris_idx = (tri_conn_handles.astype(np.int64) - v_start).astype(np.int32)

        # 3. Entity sets table
        sets_list_ds = f["tstt/sets/list"]
        s_start = int(sets_list_ds.attrs["start_id"])
        sets_list = sets_list_ds[:]
        sets_contents = f["tstt/sets/contents"][:] if "tstt/sets/contents" in f else np.empty(0, dtype=np.uint64)

        def get_set_members(handle: int) -> np.ndarray:
            row = handle - s_start
            if row < 0 or row >= len(sets_list):
                return np.empty(0, dtype=np.uint64)
            c_end = int(sets_list[row, 0])
            c_start = 0 if row == 0 else int(sets_list[row - 1, 0]) + 1
            flags = int(sets_list[row, 3])
            return _expand_set_contents(sets_contents, c_start, c_end, flags)

        # 4. Tags
        geom_dim = _read_tag_map(f, "GEOM_DIMENSION", s_start)
        global_id = _read_tag_map(f, "GLOBAL_ID", s_start)
        category = {h: _decode_bytes(v) for h, v in _read_tag_map(f, "CATEGORY", s_start).items()}
        # Collect all names per set handle (NAME plus separate alias tags EXTRA_NAME0..15)
        name_lists: dict[int, list[str]] = {}
        for h, v in _read_tag_map(f, "NAME", s_start).items():
            s = _decode_bytes(v)
            if s:
                name_lists.setdefault(h, []).append(s)
        for extra_idx in range(16):
            extra_tag = f"EXTRA_NAME{extra_idx}"
            if f"tstt/tags/{extra_tag}/id_list" not in f:
                break
            for h, v in _read_tag_map(f, extra_tag, s_start).items():
                s = _decode_bytes(v)
                if s:
                    name_lists.setdefault(h, []).append(s)

        sense2_raw = _read_tag_map(f, "GEOM_SENSE_2", s_start)
        sense2: dict[int, tuple[int, int]] = {}
        for h, v in sense2_raw.items():
            arr = np.asarray(v).reshape(-1)
            if len(arr) >= 2:
                sense2[int(h)] = (int(arr[0]), int(arr[1]))

        # 5. Collect volume and surface handles in deterministic sorted handle order
        vol_handles = sorted(h for h, d in geom_dim.items() if int(d) == 3)
        surf_handles = sorted(h for h, d in geom_dim.items() if int(d) == 2)

        # 6. Parse DAGMC Groups for materials, graveyard, and boundary conditions
        vol_material: dict[int, str] = {}
        vol_is_graveyard: set[int] = set()
        surf_bc: dict[int, BoundaryCondition] = {}
        ic_material = "void"

        for h, cat in category.items():
            if cat.lower() != "group":
                continue
            gnames = name_lists.get(h, [])
            if not gnames:
                continue
            members = get_set_members(h)
            for gname in gnames:
                gname_low = gname.strip().lower()
                if gname_low == "graveyard":
                    for m in members:
                        mh = int(m)
                        vol_is_graveyard.add(mh)
                        vol_material[mh] = "graveyard"
                elif gname_low.startswith("mat:"):
                    mat = gname[4:].strip()
                    if "/" in mat:
                        mat = mat.split("/", 1)[0].strip()
                    mat_low = mat.lower()
                    if mat_low.endswith("_comp"):
                        base = mat[:-5].strip()
                        if base and ic_material == "void":
                            ic_material = base
                        continue
                    is_gy_mat = mat_low == "graveyard"
                    for m in members:
                        mh = int(m)
                        if is_gy_mat:
                            vol_is_graveyard.add(mh)
                            vol_material[mh] = "graveyard"
                        elif mh not in vol_material:
                            vol_material[mh] = mat
                elif gname_low.startswith("boundary:") or gname_low.startswith("bc:"):
                    bc_str = gname.split(":", 1)[1].strip().lower()
                    if bc_str in ("vacuum", "vac"):
                        bc = BoundaryCondition.VACUUM
                    elif bc_str in ("reflective", "reflecting", "refl"):
                        bc = BoundaryCondition.REFLECTIVE
                    elif bc_str in ("transmission", "trans"):
                        bc = BoundaryCondition.TRANSMISSION
                    else:
                        raise ValueError(
                            f"Unknown boundary condition '{gname}' in '{path}'. "
                            "Supported: vacuum, reflective, transmission."
                        )
                    for m in members:
                        surf_bc[int(m)] = bc

        # Detect any existing implicit complement volume
        ic_handle: Optional[int] = None
        for vh in vol_handles:
            for nm in name_lists.get(vh, []):
                nml = nm.lower()
                if "implicit" in nml and "complement" in nml:
                    ic_handle = vh
                    break
            if ic_handle is not None:
                break

        # Move existing implicit complement to the back (matching DAGMC convention)
        if ic_handle is not None:
            vol_handles = [vh for vh in vol_handles if vh != ic_handle] + [ic_handle]

        vol_h_to_idx = {vh: i for i, vh in enumerate(vol_handles)}

        # Check if any surface has a missing parent side -> create implicit complement!
        needs_ic = False
        for sh in surf_handles:
            fv, bv = sense2.get(sh, (0, 0))
            if (fv == 0 or fv not in vol_h_to_idx) or (bv == 0 or bv not in vol_h_to_idx):
                needs_ic = True
                break

        if needs_ic and ic_handle is None:
            ic_idx = len(vol_handles)
            max_gid = max((int(global_id.get(vh, i + 1)) for i, vh in enumerate(vol_handles)), default=0)
            volumes = [
                VolumeInfo(
                    vol_idx=i,
                    global_id=int(global_id.get(vh, i + 1)),
                    material=vol_material.get(vh, ""),
                    is_implicit_complement=False,
                    is_graveyard=(vh in vol_is_graveyard),
                )
                for i, vh in enumerate(vol_handles)
            ]
            volumes.append(
                VolumeInfo(
                    vol_idx=ic_idx,
                    global_id=max_gid + 1,
                    material=ic_material,
                    is_implicit_complement=True,
                    is_graveyard=False,
                )
            )
        else:
            ic_idx = vol_h_to_idx[ic_handle] if ic_handle is not None else -1
            volumes = [
                VolumeInfo(
                    vol_idx=i,
                    global_id=int(global_id.get(vh, i + 1)),
                    material=vol_material.get(vh, ic_material if vh == ic_handle else ""),
                    is_implicit_complement=(vh == ic_handle),
                    is_graveyard=(vh in vol_is_graveyard),
                )
                for i, vh in enumerate(vol_handles)
            ]

        # 7. Build surfaces and collect triangles belonging to each surface
        surfaces: list[SurfaceInfo] = []
        tri_indices_list: list[np.ndarray] = []
        tri_surf_list: list[np.ndarray] = []

        for s_idx, sh in enumerate(surf_handles):
            fv_h, bv_h = sense2.get(sh, (0, 0))
            fwd_idx = vol_h_to_idx.get(fv_h, ic_idx if (fv_h == 0 and ic_idx >= 0) else -1)
            bwd_idx = vol_h_to_idx.get(bv_h, ic_idx if (bv_h == 0 and ic_idx >= 0) else -1)

            bc = surf_bc.get(sh, BoundaryCondition.TRANSMISSION)
            if (fv_h in vol_is_graveyard) or (bv_h in vol_is_graveyard):
                bc = BoundaryCondition.VACUUM

            surfaces.append(
                SurfaceInfo(
                    surf_idx=s_idx,
                    global_id=int(global_id.get(sh, s_idx + 1)),
                    fwd_vol_idx=fwd_idx,
                    bwd_vol_idx=bwd_idx,
                    boundary_condition=bc,
                )
            )

            members = get_set_members(sh)
            if len(members) > 0:
                mask = (members >= t_start) & (members < t_end_excl)
                tri_handles = members[mask]
                if len(tri_handles) > 0:
                    local_tri_ids = (tri_handles.astype(np.int64) - t_start).astype(np.int64)
                    tri_indices_list.append(all_tris_idx[local_tri_ids])
                    tri_surf_list.append(np.full(len(local_tri_ids), s_idx, dtype=np.int32))

        if not tri_indices_list:
            raise ValueError(f"No surface triangles extracted from {path}")

        triangles = np.ascontiguousarray(np.vstack(tri_indices_list), dtype=np.int32)
        tri_surf_idx = np.ascontiguousarray(np.concatenate(tri_surf_list), dtype=np.int32)

    return vertices, triangles, tri_surf_idx, volumes, surfaces


def from_h5m(
    filename: Union[str, Path],
    config: Optional[Config] = None,
    length_multiplier: float = 1.0,
) -> Engine:
    """Load a DAGMC/MOAB .h5m file directly via HDF5 (no MOAB/DAGMC required) and build an Engine."""
    verts, tris, tsurf, vols, surfs = load_h5m_arrays(filename, length_multiplier=length_multiplier)
    return Engine.from_arrays(verts, tris, tsurf, vols, surfs, config=config)
