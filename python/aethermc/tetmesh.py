"""Zero-MOAB SIMD tetrahedral volume mesh tally engine (AetherMesh)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from ._lib import get_lib

_P_F64 = ctypes.POINTER(ctypes.c_double)
_P_I32 = ctypes.POINTER(ctypes.c_int32)


@dataclass
class TetMeshStats:
    num_vertices: int
    num_tets: int
    num_boundary_faces: int
    total_volume: float
    build_time_ms: float
    memory_bytes: int


def _load_h5m_tet4_python(filename: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read MOAB-compatible Tet4 mesh directly from HDF5 (.h5m) via h5py."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading .h5m meshes from Python requires `h5py`.") from exc

    with h5py.File(str(filename), "r") as f:
        coords_ds = f["/tstt/nodes/coordinates"]
        start_id = int(coords_ds.attrs.get("start_id", 1))
        verts = np.ascontiguousarray(coords_ds[()], dtype=np.float64)

        conn_ds = None
        for path in ("/tstt/elements/Tet4/connectivity", "/tstt/elements/Tet/connectivity"):
            if path in f:
                conn_ds = f[path]
                break
        if conn_ds is None and "/tstt/elements" in f:
            for name in f["/tstt/elements"]:
                grp = f["/tstt/elements"][name]
                if isinstance(grp, h5py.Group) and "connectivity" in grp:
                    ds = grp["connectivity"]
                    if ds.ndim == 2 and ds.shape[1] == 4 and ds.shape[0] > 0:
                        conn_ds = ds
                        break
        if conn_ds is None:
            raise ValueError(f"No Tet4 connectivity dataset found in '{filename}'.")

        conn = np.ascontiguousarray(conn_ds[()].astype(np.int64) - start_id, dtype=np.int32)
    return verts, conn


class TetMesh:
    """High-speed SIMD tetrahedral mesh for unstructured volume tallies.

    Uses cache-aligned 4-plane convex stepping (AVX2 FP64), O(1) face-neighbor
    adjacency walking, a thread-local start hint cache, and a compact
    watertight boundary-only BVH8 for non-convex entry and cavity re-entry.
    """

    def __init__(self, _handle: ctypes.c_void_p) -> None:
        self._lib = get_lib()
        self._handle = _handle

    @classmethod
    def from_arrays(
        cls,
        vertices: np.ndarray,
        tets: np.ndarray,
        *,
        length_multiplier: float = 1.0,
    ) -> "TetMesh":
        """Build a TetMesh from vertex coordinates (N, 3) and tet indices (M, 4)."""
        lm = float(length_multiplier)
        if not np.isfinite(lm) or lm <= 0.0:
            raise ValueError(f"length_multiplier must be finite and > 0, got {length_multiplier}")
        v = np.ascontiguousarray(vertices, dtype=np.float64)
        t = np.ascontiguousarray(tets, dtype=np.int32)
        if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 4:
            raise ValueError(f"vertices must have shape (N, 3) with N >= 4, got {v.shape}")
        if t.ndim != 2 or t.shape[1] != 4 or t.shape[0] < 1:
            raise ValueError(f"tets must have shape (M, 4) with M >= 1, got {t.shape}")
        if not np.all(np.isfinite(v)):
            raise ValueError("vertices contain non-finite coordinates")
        if np.any(t < 0) or np.any(t >= len(v)):
            raise ValueError("tets contain out-of-range vertex index")

        lib = get_lib()
        handle = lib.aethermc_tetmesh_create()
        ok = lib.aethermc_tetmesh_build(
            handle,
            int(v.shape[0]),
            v.ctypes.data_as(_P_F64),
            int(t.shape[0]),
            t.ctypes.data_as(_P_I32),
            lm,
        )
        if not ok:
            lib.aethermc_tetmesh_destroy(handle)
            raise RuntimeError("aethermc_tetmesh_build failed")
        return cls(handle)

    @classmethod
    def from_file(
        cls,
        filename: Union[str, Path],
        *,
        length_multiplier: float = 1.0,
    ) -> "TetMesh":
        """Load a tetrahedral mesh from `.amsh`, `.vtk`, or `.h5m` (zero MOAB)."""
        p = Path(filename)
        if not p.exists():
            raise FileNotFoundError(f"Mesh file not found: {p}")

        lib = get_lib()
        handle = lib.aethermc_tetmesh_create()
        ok = lib.aethermc_tetmesh_load_file(
            handle,
            str(p).encode("utf-8"),
            float(length_multiplier),
        )
        if ok:
            return cls(handle)
        lib.aethermc_tetmesh_destroy(handle)

        # Fallback to h5py for .h5m when _libaethermc was built without libhdf5
        if p.suffix.lower() in (".h5m", ".h5"):
            verts, conn = _load_h5m_tet4_python(p)
            return cls.from_arrays(verts, conn, length_multiplier=length_multiplier)

        raise RuntimeError(f"Failed to load tetrahedral mesh from '{p}'")

    @classmethod
    def from_box(
        cls,
        lower_left: Sequence[float],
        upper_right: Sequence[float],
        shape: Tuple[int, int, int] = (10, 10, 10),
    ) -> "TetMesh":
        """Generate a conforming 6-tet-per-voxel tetrahedral mesh over a 3D box."""
        lo = np.asarray(lower_left, dtype=np.float64)
        hi = np.asarray(upper_right, dtype=np.float64)
        nx, ny, nz = (int(shape[0]), int(shape[1]), int(shape[2]))
        if nx < 1 or ny < 1 or nz < 1:
            raise ValueError("shape dimensions must be >= 1")

        xs = np.linspace(lo[0], hi[0], nx + 1)
        ys = np.linspace(lo[1], hi[1], ny + 1)
        zs = np.linspace(lo[2], hi[2], nz + 1)
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        verts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

        ix, iy, iz = np.meshgrid(
            np.arange(nx, dtype=np.int32),
            np.arange(ny, dtype=np.int32),
            np.arange(nz, dtype=np.int32),
            indexing="ij",
        )
        sy = nz + 1
        sx = (ny + 1) * sy
        v000 = (ix * sx + iy * sy + iz).ravel()
        v100 = v000 + sx
        v010 = v000 + sy
        v110 = v000 + sx + sy
        v001 = v000 + 1
        v101 = v100 + 1
        v011 = v010 + 1
        v111 = v110 + 1

        tets = np.empty((v000.size * 6, 4), dtype=np.int32)
        tets[0::6] = np.column_stack([v000, v100, v110, v111])
        tets[1::6] = np.column_stack([v000, v110, v010, v111])
        tets[2::6] = np.column_stack([v000, v010, v011, v111])
        tets[3::6] = np.column_stack([v000, v011, v001, v111])
        tets[4::6] = np.column_stack([v000, v001, v101, v111])
        tets[5::6] = np.column_stack([v000, v101, v100, v111])
        return cls.from_arrays(verts, tets)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.aethermc_tetmesh_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "TetMesh":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def num_vertices(self) -> int:
        return int(self._lib.aethermc_tetmesh_num_vertices(self._handle))

    @property
    def num_tets(self) -> int:
        return int(self._lib.aethermc_tetmesh_num_tets(self._handle))

    @property
    def num_boundary_faces(self) -> int:
        return int(self._lib.aethermc_tetmesh_num_boundary_faces(self._handle))

    def stats(self) -> TetMeshStats:
        s = self._lib.aethermc_tetmesh_stats(self._handle)
        return TetMeshStats(
            num_vertices=int(s.num_vertices),
            num_tets=int(s.num_tets),
            num_boundary_faces=int(s.num_boundary_faces),
            total_volume=float(s.total_volume),
            build_time_ms=float(s.build_time_ms),
            memory_bytes=int(s.memory_bytes),
        )

    def bbox(self) -> Tuple[np.ndarray, np.ndarray]:
        lo = np.empty(3, dtype=np.float64)
        hi = np.empty(3, dtype=np.float64)
        self._lib.aethermc_tetmesh_bbox(
            self._handle, lo.ctypes.data_as(_P_F64), hi.ctypes.data_as(_P_F64)
        )
        return lo, hi

    def vertex(self, vert_idx: int) -> np.ndarray:
        out = np.empty(3, dtype=np.float64)
        self._lib.aethermc_tetmesh_vertex(self._handle, int(vert_idx), out.ctypes.data_as(_P_F64))
        return out

    def connectivity(self, tet_idx: int) -> np.ndarray:
        out = np.empty(4, dtype=np.int32)
        self._lib.aethermc_tetmesh_connectivity(self._handle, int(tet_idx), out.ctypes.data_as(_P_I32))
        return out

    def vertices(self) -> np.ndarray:
        nv = self.num_vertices
        out = np.empty((nv, 3), dtype=np.float64)
        for i in range(nv):
            self._lib.aethermc_tetmesh_vertex(self._handle, i, out[i].ctypes.data_as(_P_F64))
        return out

    def tets(self) -> np.ndarray:
        nt = self.num_tets
        out = np.empty((nt, 4), dtype=np.int32)
        for i in range(nt):
            self._lib.aethermc_tetmesh_connectivity(self._handle, i, out[i].ctypes.data_as(_P_I32))
        return out

    def volume(self, tet_idx: int) -> float:
        return float(self._lib.aethermc_tetmesh_volume(self._handle, int(tet_idx)))

    def volumes(self) -> np.ndarray:
        nt = self.num_tets
        return np.array([self._lib.aethermc_tetmesh_volume(self._handle, i) for i in range(nt)], dtype=np.float64)

    def centroid(self, tet_idx: int) -> np.ndarray:
        out = np.empty(3, dtype=np.float64)
        self._lib.aethermc_tetmesh_centroid(self._handle, int(tet_idx), out.ctypes.data_as(_P_F64))
        return out

    def centroids(self) -> np.ndarray:
        nt = self.num_tets
        out = np.empty((nt, 3), dtype=np.float64)
        for i in range(nt):
            self._lib.aethermc_tetmesh_centroid(self._handle, i, out[i].ctypes.data_as(_P_F64))
        return out

    def find_element(
        self,
        xyz: Sequence[float],
        direction: Optional[Sequence[float]] = None,
    ) -> int:
        p = np.ascontiguousarray(xyz, dtype=np.float64)
        if direction is not None:
            d = np.ascontiguousarray(direction, dtype=np.float64)
            d_ptr = d.ctypes.data_as(_P_F64)
        else:
            d_ptr = ctypes.cast(0, _P_F64)
        return int(self._lib.aethermc_tetmesh_find_element(self._handle, p.ctypes.data_as(_P_F64), d_ptr))

    def find_element_batch(self, points: np.ndarray) -> np.ndarray:
        pts = np.ascontiguousarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
        out = np.empty(pts.shape[0], dtype=np.int32)
        self._lib.aethermc_tetmesh_find_element_batch(
            self._handle,
            int(pts.shape[0]),
            pts.ctypes.data_as(_P_F64),
            out.ctypes.data_as(_P_I32),
        )
        return out

    def track_segments(
        self,
        r0: Sequence[float],
        r1: Sequence[float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (tet_indices, segment_lengths) crossed by the segment r0 -> r1."""
        p0 = np.ascontiguousarray(r0, dtype=np.float64)
        p1 = np.ascontiguousarray(r1, dtype=np.float64)
        cap = 256
        tids = np.empty(cap, dtype=np.int32)
        lens = np.empty(cap, dtype=np.float64)
        n = int(
            self._lib.aethermc_tetmesh_track_segments(
                self._handle,
                p0.ctypes.data_as(_P_F64),
                p1.ctypes.data_as(_P_F64),
                tids.ctypes.data_as(_P_I32),
                lens.ctypes.data_as(_P_F64),
                cap,
            )
        )
        if n > cap:
            tids = np.empty(n, dtype=np.int32)
            lens = np.empty(n, dtype=np.float64)
            self._lib.aethermc_tetmesh_track_segments(
                self._handle,
                p0.ctypes.data_as(_P_F64),
                p1.ctypes.data_as(_P_F64),
                tids.ctypes.data_as(_P_I32),
                lens.ctypes.data_as(_P_F64),
                n,
            )
        return tids[:n].copy(), lens[:n].copy()

    def save_amsh(self, filename: Union[str, Path]) -> None:
        """Save to compact native binary `.amsh` format."""
        ok = self._lib.aethermc_tetmesh_save_amsh(self._handle, str(filename).encode("utf-8"))
        if not ok:
            raise OSError(f"Failed to save .amsh file to '{filename}'")

    def write_vtk(
        self,
        filename: Union[str, Path],
        cell_data: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """Write legacy ASCII `.vtk` file with optional per-tet scalar cell data."""
        if not cell_data:
            ok = self._lib.aethermc_tetmesh_write_vtk(
                self._handle,
                str(filename).encode("utf-8"),
                0,
                ctypes.cast(0, ctypes.POINTER(ctypes.c_char_p)),
                ctypes.cast(0, ctypes.POINTER(_P_F64)),
            )
            if not ok:
                raise OSError(f"Failed to write VTK file to '{filename}'")
            return

        nt = self.num_tets
        names_b = [str(k).encode("utf-8") for k in cell_data.keys()]
        arrays = []
        for k, v in cell_data.items():
            arr = np.ascontiguousarray(v, dtype=np.float64).ravel()
            if arr.size != nt:
                raise ValueError(f"Field '{k}' has length {arr.size}, expected {nt}")
            arrays.append(arr)

        n_fields = len(arrays)
        c_names = (ctypes.c_char_p * n_fields)(*names_b)
        c_vals = (_P_F64 * n_fields)(*[a.ctypes.data_as(_P_F64) for a in arrays])
        ok = self._lib.aethermc_tetmesh_write_vtk(
            self._handle,
            str(filename).encode("utf-8"),
            n_fields,
            c_names,
            c_vals,
        )
        if not ok:
            raise OSError(f"Failed to write VTK file to '{filename}'")

    def save_h5m(self, filename: Union[str, Path]) -> None:
        """Write a MOAB-compatible `.h5m` Tet4 mesh file using h5py (zero MOAB)."""
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("Writing .h5m meshes requires `h5py`.") from exc

        verts = self.vertices()
        conn = self.tets().astype(np.uint64) + np.uint64(1)
        nt = conn.shape[0]
        nv = verts.shape[0]
        with h5py.File(str(filename), "w") as f:
            g_tstt = f.create_group("tstt")
            g_tstt.attrs["max_id"] = np.uint64(nv + nt)
            g_nodes = g_tstt.create_group("nodes")
            dc = g_nodes.create_dataset("coordinates", data=verts)
            dc.attrs["start_id"] = np.uint64(1)
            g_elems = g_tstt.create_group("elements")
            g_tet4 = g_elems.create_group("Tet4")
            elem_type_dt = h5py.enum_dtype({"Tet": 6}, basetype=np.int32)
            g_tet4.attrs.create("element_type", 6, dtype=elem_type_dt)
            dt = g_tet4.create_dataset("connectivity", data=conn)
            dt.attrs["start_id"] = np.uint64(nv + 1)
            g_tstt.create_group("sets")
            g_tstt.create_group("tags")
