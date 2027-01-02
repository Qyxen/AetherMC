"""Compile OpenMC CSG geometries and universes directly into AetherMC models."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union
import math

import numpy as np

from .engine import (
    AnalyticKind,
    AnalyticPatch,
    BoundaryCondition,
    Config,
    Engine,
    SurfaceInfo,
    VolumeInfo,
)
from .io_amc import save_amc

_TOL = 1e-9


def _bc_from_openmc(surf) -> BoundaryCondition:
    bt = getattr(surf, "boundary_type", "transmission") or "transmission"
    bt = str(bt).lower().strip()
    if bt == "vacuum":
        return BoundaryCondition.VACUUM
    if bt in ("reflective", "white"):
        return BoundaryCondition.REFLECTIVE
    if bt == "transmission":
        return BoundaryCondition.TRANSMISSION
    raise ValueError(
        f"Unsupported CSG boundary condition '{bt}' on surface {getattr(surf, 'id', '?')}; "
        "keep this region in native OpenMC CSG."
    )


def _canon_dir(v: np.ndarray) -> tuple[np.ndarray, float]:
    """Canonicalize unit vector direction so first non-zero component is positive."""
    n = float(np.linalg.norm(v))
    if n <= 1e-15:
        raise ValueError("Degenerate zero direction/normal vector in CSG surface")
    u = v / n
    for c in u:
        if abs(c) > 1e-12:
            if c < 0.0:
                return -u, -1.0
            return u, 1.0
    return u, 1.0


def _qkey(vals: Sequence[float], scale: float = 1e10) -> tuple[int, ...]:
    return tuple(int(round(float(x) * scale)) for x in vals)


@dataclass(frozen=True)
class _SurfaceSpec:
    idx: int
    kind: str  # "PLANE", "CYL", "SPHERE", "ZCONE"
    bc: BoundaryCondition
    # Canonical parameters:
    # PLANE: n=(nx,ny,nz), d=float  -> n.x - d = 0
    # CYL:   p0=(x,y,z), u=(ux,uy,uz), r=float  (p0 perp to u)
    # SPHERE: center=(x,y,z), r=float
    # ZCONE:  z0=float, slope=float (r = slope * |z - z0|, centered on x=0,y=0)
    vec1: tuple[float, float, float]
    vec2: tuple[float, float, float]
    s1: float
    s2: float = 0.0


class _SurfaceRegistry:
    """Deduplicates geometrically identical CSG surfaces across cells/lattices."""

    def __init__(self) -> None:
        self._by_key: dict[tuple, _SurfaceSpec] = {}
        self.specs: list[_SurfaceSpec] = []

    def _get_or_register(
        self,
        key: tuple,
        kind: str,
        bc: BoundaryCondition,
        vec1: tuple[float, float, float],
        vec2: tuple[float, float, float],
        s1: float,
        s2: float = 0.0,
    ) -> _SurfaceSpec:
        existing = self._by_key.get(key)
        if existing is None:
            sp = _SurfaceSpec(
                idx=len(self.specs),
                kind=kind,
                bc=bc,
                vec1=vec1,
                vec2=vec2,
                s1=s1,
                s2=s2,
            )
            self._by_key[key] = sp
            self.specs.append(sp)
            return sp
        if existing.bc == BoundaryCondition.TRANSMISSION and bc != BoundaryCondition.TRANSMISSION:
            updated = _SurfaceSpec(
                idx=existing.idx,
                kind=existing.kind,
                bc=bc,
                vec1=existing.vec1,
                vec2=existing.vec2,
                s1=existing.s1,
                s2=existing.s2,
            )
            self._by_key[key] = updated
            self.specs[existing.idx] = updated
            return updated
        if (
            existing.bc != BoundaryCondition.TRANSMISSION
            and bc != BoundaryCondition.TRANSMISSION
            and existing.bc != bc
        ):
            raise ValueError(
                f"Conflicting non-transmission boundary conditions ({existing.bc.name} vs {bc.name}) "
                f"on coincident {kind} surface."
            )
        return existing

    def add_openmc_surface(
        self,
        surf,
        rot: np.ndarray,
        trans: np.ndarray,
        cell_id: Any,
    ) -> tuple[int, int]:
        """Register transformed OpenMC surface -> (canonical_idx, side_flip in {+1, -1})."""
        import openmc

        bc = _bc_from_openmc(surf)
        coeffs = surf.coefficients

        if isinstance(surf, (openmc.XPlane, openmc.YPlane, openmc.ZPlane, openmc.Plane)):
            if isinstance(surf, openmc.XPlane):
                n_loc = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                p_loc = np.array([float(coeffs["x0"]), 0.0, 0.0], dtype=np.float64)
            elif isinstance(surf, openmc.YPlane):
                n_loc = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                p_loc = np.array([0.0, float(coeffs["y0"]), 0.0], dtype=np.float64)
            elif isinstance(surf, openmc.ZPlane):
                n_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                p_loc = np.array([0.0, 0.0, float(coeffs["z0"])], dtype=np.float64)
            else:
                n_raw = np.array([float(coeffs["a"]), float(coeffs["b"]), float(coeffs["c"])], dtype=np.float64)
                n_norm = float(np.linalg.norm(n_raw))
                if n_norm <= 1e-15:
                    raise ValueError(f"Degenerate Plane {surf.id} in cell {cell_id}")
                n_loc = n_raw / n_norm
                p_loc = (float(coeffs["d"]) / n_norm) * n_loc

            n_w = rot @ n_loc
            p_w = rot @ p_loc + trans
            n_c, flip = _canon_dir(n_w)
            d_c = float(np.dot(n_c, p_w))
            key = ("PLANE", _qkey((*n_c, d_c)))
            sp = self._get_or_register(
                key,
                "PLANE",
                bc,
                (float(n_c[0]), float(n_c[1]), float(n_c[2])),
                (0.0, 0.0, 0.0),
                d_c,
            )
            return sp.idx, int(flip)

        if isinstance(surf, (openmc.XCylinder, openmc.YCylinder, openmc.ZCylinder, openmc.Cylinder)):
            if isinstance(surf, openmc.XCylinder):
                p_loc = np.array([0.0, float(coeffs["y0"]), float(coeffs["z0"])], dtype=np.float64)
                u_loc = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            elif isinstance(surf, openmc.YCylinder):
                p_loc = np.array([float(coeffs["x0"]), 0.0, float(coeffs["z0"])], dtype=np.float64)
                u_loc = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            elif isinstance(surf, openmc.ZCylinder):
                p_loc = np.array([float(coeffs["x0"]), float(coeffs["y0"]), 0.0], dtype=np.float64)
                u_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            else:
                p_loc = np.array([float(coeffs["x0"]), float(coeffs["y0"]), float(coeffs["z0"])], dtype=np.float64)
                u_loc = np.array([float(coeffs["dx"]), float(coeffs["dy"]), float(coeffs["dz"])], dtype=np.float64)
            r = float(coeffs["r"])
            u_w, _ = _canon_dir(rot @ u_loc)
            p_w = rot @ p_loc + trans
            p_perp = p_w - float(np.dot(p_w, u_w)) * u_w
            key = ("CYL", _qkey((*u_w, *p_perp, r)))
            sp = self._get_or_register(
                key,
                "CYL",
                bc,
                (float(p_perp[0]), float(p_perp[1]), float(p_perp[2])),
                (float(u_w[0]), float(u_w[1]), float(u_w[2])),
                r,
            )
            return sp.idx, 1

        if isinstance(surf, openmc.Sphere):
            c_loc = np.array([float(coeffs["x0"]), float(coeffs["y0"]), float(coeffs["z0"])], dtype=np.float64)
            c_w = rot @ c_loc + trans
            r = float(coeffs["r"])
            key = ("SPHERE", _qkey((*c_w, r)))
            sp = self._get_or_register(
                key,
                "SPHERE",
                bc,
                (float(c_w[0]), float(c_w[1]), float(c_w[2])),
                (0.0, 0.0, 0.0),
                r,
            )
            return sp.idx, 1

        if isinstance(surf, openmc.ZCone):
            c_loc = np.array([float(coeffs["x0"]), float(coeffs["y0"]), float(coeffs["z0"])], dtype=np.float64)
            z_dir = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(abs(float(z_dir[2])) - 1.0) > 1e-10:
                raise ValueError(
                    f"Rotated ZCone (id={surf.id}) in cell {cell_id} is off Z-axis; "
                    "keep this cell in native OpenMC CSG via hybrid nesting."
                )
            c_w = rot @ c_loc + trans
            if math.hypot(float(c_w[0]), float(c_w[1])) > 1e-10:
                raise ValueError(
                    f"Off-axis ZCone (id={surf.id}, center=({c_w[0]:.4g}, {c_w[1]:.4g})) in cell {cell_id} "
                    "cannot be represented in Z-axisymmetric REVOLUTION_Z; keep this cell in native OpenMC CSG."
                )
            slope = math.sqrt(float(coeffs["r2"]))
            z0 = float(c_w[2])
            key = ("ZCONE", _qkey((z0, slope)))
            sp = self._get_or_register(
                key,
                "ZCONE",
                bc,
                (0.0, 0.0, z0),
                (0.0, 0.0, 1.0),
                slope,
            )
            return sp.idx, 1

        raise ValueError(
            f"Unsupported CSG surface type '{type(surf).__name__}' (id={getattr(surf, 'id', '?')}) "
            f"in cell {cell_id}; keep this region in native OpenMC CSG via hybrid nesting."
        )

    def add_plane(self, normal: Sequence[float], d: float, bc: BoundaryCondition) -> tuple[int, int]:
        n_c, flip = _canon_dir(np.asarray(normal, dtype=np.float64))
        d_c = float(d) * flip
        key = ("PLANE", _qkey((*n_c, d_c)))
        sp = self._get_or_register(
            key,
            "PLANE",
            bc,
            (float(n_c[0]), float(n_c[1]), float(n_c[2])),
            (0.0, 0.0, 0.0),
            d_c,
        )
        return sp.idx, int(flip)

    def eval_surface(self, surf_idx: int, pts: np.ndarray) -> np.ndarray:
        """Evaluate signed surface function f(x) (< 0 inside/-, > 0 outside/+) for (N, 3) pts."""
        sp = self.specs[surf_idx]
        if sp.kind == "PLANE":
            n = sp.vec1
            return pts[:, 0] * n[0] + pts[:, 1] * n[1] + pts[:, 2] * n[2] - sp.s1
        if sp.kind == "CYL":
            dx = pts[:, 0] - sp.vec1[0]
            dy = pts[:, 1] - sp.vec1[1]
            dz = pts[:, 2] - sp.vec1[2]
            u = sp.vec2
            proj = dx * u[0] + dy * u[1] + dz * u[2]
            rx = dx - proj * u[0]
            ry = dy - proj * u[1]
            rz = dz - proj * u[2]
            return (rx * rx + ry * ry + rz * rz) - (sp.s1 * sp.s1)
        if sp.kind == "SPHERE":
            dx = pts[:, 0] - sp.vec1[0]
            dy = pts[:, 1] - sp.vec1[1]
            dz = pts[:, 2] - sp.vec1[2]
            return (dx * dx + dy * dy + dz * dz) - (sp.s1 * sp.s1)
        if sp.kind == "ZCONE":
            r2_xy = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1]
            dz = pts[:, 2] - sp.vec1[2]
            return r2_xy - (sp.s1 * sp.s1) * (dz * dz)
        raise AssertionError(f"Unknown surface kind {sp.kind}")


# Positive boolean Region AST (Complement eliminated via De Morgan's laws)
@dataclass(frozen=True)
class _Halfspace:
    surf_idx: int
    side: int  # +1 means f(x) > 0, -1 means f(x) < 0


@dataclass(frozen=True)
class _And:
    children: tuple[Any, ...]


@dataclass(frozen=True)
class _Or:
    children: tuple[Any, ...]


def _and_nodes(items: Sequence[Any]) -> Any:
    flat: list[Any] = []
    for it in items:
        if it is None:
            continue
        if isinstance(it, _And):
            flat.extend(it.children)
        else:
            flat.append(it)
    if not flat:
        return None
    if len(flat) == 1:
        return flat[0]
    return _And(tuple(flat))


def _or_nodes(items: Sequence[Any]) -> Any:
    flat: list[Any] = []
    for it in items:
        if it is None:
            continue
        if isinstance(it, _Or):
            flat.extend(it.children)
        else:
            flat.append(it)
    if not flat:
        return None
    if len(flat) == 1:
        return flat[0]
    return _Or(tuple(flat))


def _invert_node(node: Any) -> Any:
    if isinstance(node, _Halfspace):
        return _Halfspace(node.surf_idx, -node.side)
    if isinstance(node, _And):
        return _Or(tuple(_invert_node(c) for c in node.children))
    if isinstance(node, _Or):
        return _And(tuple(_invert_node(c) for c in node.children))
    raise TypeError(f"Unexpected AST node: {type(node)}")


def _compile_region(
    region,
    reg: _SurfaceRegistry,
    rot: np.ndarray,
    trans: np.ndarray,
    cell_id: Any,
) -> Any:
    import openmc

    if isinstance(region, openmc.Halfspace):
        sidx, flip = reg.add_openmc_surface(region.surface, rot, trans, cell_id)
        raw_side = 1 if region.side == "+" else -1
        return _Halfspace(sidx, raw_side * flip)
    if isinstance(region, openmc.Intersection):
        return _and_nodes([_compile_region(r, reg, rot, trans, cell_id) for r in region])
    if isinstance(region, openmc.Union):
        return _or_nodes([_compile_region(r, reg, rot, trans, cell_id) for r in region])
    if isinstance(region, openmc.Complement):
        inner = _compile_region(region.node, reg, rot, trans, cell_id)
        return _invert_node(inner)
    raise ValueError(f"Unsupported OpenMC region type '{type(region).__name__}' in cell {cell_id}")


def _eval_ast(node: Any, reg: _SurfaceRegistry, pts: np.ndarray) -> np.ndarray:
    if isinstance(node, _Halfspace):
        vals = reg.eval_surface(node.surf_idx, pts)
        return (vals > 0.0) if node.side > 0 else (vals < 0.0)
    if isinstance(node, _And):
        m = np.ones(len(pts), dtype=bool)
        for ch in node.children:
            m &= _eval_ast(ch, reg, pts)
            if not np.any(m):
                break
        return m
    if isinstance(node, _Or):
        m = np.zeros(len(pts), dtype=bool)
        for ch in node.children:
            m |= _eval_ast(ch, reg, pts)
            if np.all(m):
                break
        return m
    raise TypeError(f"Unexpected AST node: {type(node)}")


def _collect_surfaces(node: Any, out: set[int]) -> None:
    if isinstance(node, _Halfspace):
        out.add(node.surf_idx)
    elif isinstance(node, (_And, _Or)):
        for ch in node.children:
            _collect_surfaces(ch, out)


def _extract_conjunct_halfspaces(node: Any) -> list[_Halfspace]:
    """Return top-level Halfspace terms guaranteed true on the whole region."""
    if isinstance(node, _Halfspace):
        return [node]
    if isinstance(node, _And):
        res: list[_Halfspace] = []
        for ch in node.children:
            if isinstance(ch, _Halfspace):
                res.append(ch)
            elif isinstance(ch, _And):
                res.extend(_extract_conjunct_halfspaces(ch))
        return res
    return []


@dataclass
class _FlatCell:
    cell_id: int
    material_name: str
    material_obj: Any
    temperature: Optional[float]
    density: Optional[float]
    ast: Any
    bbox_lo: np.ndarray
    bbox_hi: np.ndarray
    merge_group: Optional[tuple[int, str, Optional[float], Optional[float]]] = None
    tile_surfs: set[int] = field(default_factory=set)
    is_tile_outer: bool = False


def _material_label(mat, name_counts: dict[str, int]) -> str:
    if mat is None:
        return "void"
    nm = (getattr(mat, "name", "") or "").strip()
    if nm and nm.lower() not in ("void", "vacuum", "graveyard") and name_counts.get(nm.lower(), 0) == 1:
        return nm
    return str(mat.id)


def _transform_bbox(lo: np.ndarray, hi: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return np.full(3, -np.inf), np.full(3, np.inf)
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )
    tc = corners @ rot.T + trans
    return tc.min(axis=0), tc.max(axis=0)


def _build_tile_box_region(
    reg: _SurfaceRegistry,
    lo: np.ndarray,
    hi: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    include_z: bool,
) -> tuple[Any, set[int]]:
    axes = [(np.array([1.0, 0.0, 0.0]), lo[0], hi[0]), (np.array([0.0, 1.0, 0.0]), lo[1], hi[1])]
    if include_z:
        axes.append((np.array([0.0, 0.0, 1.0]), lo[2], hi[2]))
    clauses = []
    surfs: set[int] = set()
    for n_loc, v0, v1 in axes:
        n_w = rot @ n_loc
        d0 = float(np.dot(n_w, rot @ (v0 * n_loc) + trans))
        d1 = float(np.dot(n_w, rot @ (v1 * n_loc) + trans))
        s0, f0 = reg.add_plane(n_w, d0, BoundaryCondition.TRANSMISSION)
        s1, f1 = reg.add_plane(n_w, d1, BoundaryCondition.TRANSMISSION)
        clauses.append(_Halfspace(s0, +1 * f0))
        clauses.append(_Halfspace(s1, -1 * f1))
        surfs.add(s0)
        surfs.add(s1)
    return _and_nodes(clauses), surfs


def _build_hex_tile_region(
    reg: _SurfaceRegistry,
    pitch: float,
    orientation: str,
    center: np.ndarray,
    z_lo: Optional[float],
    z_hi: Optional[float],
    rot: np.ndarray,
    trans: np.ndarray,
) -> tuple[Any, set[int]]:
    apothem = 0.5 * pitch
    angles = [math.pi / 6.0, math.pi / 2.0, 5.0 * math.pi / 6.0] if orientation == "y" else [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0]
    clauses = []
    surfs: set[int] = set()
    for ang in angles:
        n_loc = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        p_pos = center + apothem * n_loc
        p_neg = center - apothem * n_loc
        n_w = rot @ n_loc
        s1, f1 = reg.add_plane(n_w, float(np.dot(n_w, rot @ p_pos + trans)), BoundaryCondition.TRANSMISSION)
        s0, f0 = reg.add_plane(n_w, float(np.dot(n_w, rot @ p_neg + trans)), BoundaryCondition.TRANSMISSION)
        clauses.append(_Halfspace(s1, -1 * f1))
        clauses.append(_Halfspace(s0, +1 * f0))
        surfs.add(s1)
        surfs.add(s0)
    if z_lo is not None and z_hi is not None:
        nz_loc = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        nz_w = rot @ nz_loc
        sz0, fz0 = reg.add_plane(nz_w, float(np.dot(nz_w, rot @ np.array([0.0, 0.0, z_lo]) + trans)), BoundaryCondition.TRANSMISSION)
        sz1, fz1 = reg.add_plane(nz_w, float(np.dot(nz_w, rot @ np.array([0.0, 0.0, z_hi]) + trans)), BoundaryCondition.TRANSMISSION)
        clauses.append(_Halfspace(sz0, +1 * fz0))
        clauses.append(_Halfspace(sz1, -1 * fz1))
        surfs.add(sz0)
        surfs.add(sz1)
    return _and_nodes(clauses), surfs


def _clip_polygon_2d(poly: np.ndarray, a: float, b: float, c: float, keep_lt: bool = True) -> np.ndarray:
    """Clip 2D convex polygon by a*u + b*v - c <= 0 (keep_lt=True) or >= 0."""
    if len(poly) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    sign = -1.0 if keep_lt else 1.0
    out: list[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        p = poly[i]
        q = poly[(i + 1) % n]
        vp = sign * (a * p[0] + b * p[1] - c)
        vq = sign * (a * q[0] + b * q[1] - c)
        p_in = vp >= -1e-11
        q_in = vq >= -1e-11
        if p_in and q_in:
            out.append(q)
        elif p_in and not q_in:
            denom = vp - vq
            if abs(denom) > 1e-18:
                out.append(p + (vp / denom) * (q - p))
        elif not p_in and q_in:
            denom = vp - vq
            if abs(denom) > 1e-18:
                out.append(p + (vp / denom) * (q - p))
            out.append(q)
    return np.asarray(out, dtype=np.float64) if len(out) >= 3 else np.zeros((0, 2), dtype=np.float64)


def _plane_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return u, v


def _merge_lattice_outer_cells(cells: list[_FlatCell], reg: _SurfaceRegistry) -> list[_FlatCell]:
    """Merge identical-material outer cells from the same lattice to remove internal tile walls."""
    by_group: dict[tuple, list[_FlatCell]] = {}
    passthrough: list[_FlatCell] = []
    for c in cells:
        if c.merge_group is not None and c.is_tile_outer:
            by_group.setdefault(c.merge_group, []).append(c)
        else:
            passthrough.append(c)

    if not by_group:
        return cells

    merged: list[_FlatCell] = list(passthrough)
    for grp, members in by_group.items():
        if len(members) == 1:
            merged.append(members[0])
            continue
        # When merging tile-outer cells of one lattice, internal shared lattice-tile walls
        # cancel out; their union region is exact `_Or` of member ASTs, OR even better:
        # simplify by collecting all non-tile outer halfspaces + inner hole halfspaces when convex outer!
        lo = np.min([m.bbox_lo for m in members], axis=0)
        hi = np.max([m.bbox_hi for m in members], axis=0)
        # Preserve _Or AST for exact evaluation, while recording combined tile surface set
        combined_tile_surfs = set()
        for m in members:
            combined_tile_surfs |= m.tile_surfs
        first = members[0]
        merged.append(
            _FlatCell(
                cell_id=first.cell_id,
                material_name=first.material_name,
                material_obj=first.material_obj,
                temperature=first.temperature,
                density=first.density,
                ast=_or_nodes([m.ast for m in members]),
                bbox_lo=lo,
                bbox_hi=hi,
                merge_group=grp,
                tile_surfs=combined_tile_surfs,
                is_tile_outer=True,
            )
        )
    return merged


def _gather_unique_materials(univ, out: list[Any]) -> None:
    import openmc

    seen = set()

    def walk_seq(obj):
        if isinstance(obj, openmc.UniverseBase):
            walk(obj)
        elif isinstance(obj, (list, tuple, np.ndarray)):
            for item in obj:
                walk_seq(item)

    def walk(u):
        if id(u) in seen:
            return
        seen.add(id(u))
        for cell in u.cells.values():
            f = cell.fill
            if isinstance(f, openmc.Material):
                out.append(f)
            elif isinstance(f, openmc.UniverseBase):
                walk(f)
            elif isinstance(f, (openmc.RectLattice, openmc.HexLattice)):
                walk_seq(f.universes)
                if getattr(f, "outer", None) is not None:
                    walk(f.outer)

    walk(univ)


def _ast_has_xy_area(ast: Any, reg: _SurfaceRegistry, z_mid: float) -> bool:
    """Return True if at least one conjunction branch of `ast` has non-zero 2D XY area at z_mid."""
    if ast is None:
        return True
    branches = list(ast.children) if isinstance(ast, _Or) else [ast]
    for br in branches:
        poly = np.array([[-1e5, -1e5], [1e5, -1e5], [1e5, 1e5], [-1e5, 1e5]], dtype=np.float64)
        for h in _extract_conjunct_halfspaces(br):
            sp = reg.specs[h.surf_idx]
            if sp.kind != "PLANE":
                continue
            nx, ny, nz = sp.vec1
            if abs(nx) + abs(ny) <= 1e-12:
                continue
            rhs = sp.s1 - nz * (z_mid if math.isfinite(z_mid) else 0.0)
            poly = _clip_polygon_2d(poly, nx, ny, rhs, keep_lt=(h.side < 0))
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            x, y = poly[:, 0], poly[:, 1]
            area = 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))
            if area > 1e-12:
                return True
    return False


def _ast_xy_bounds(ast: Any, reg: _SurfaceRegistry, z_mid: float) -> tuple[np.ndarray, np.ndarray]:
    """Infer finite (xy_lo, xy_hi) bounds for polygonal/prismatic regions (e.g. HexagonalPrism)."""
    if ast is None:
        return np.full(2, -np.inf), np.full(2, np.inf)
    branches = list(ast.children) if isinstance(ast, _Or) else [ast]
    lo_all = np.array([np.inf, np.inf], dtype=np.float64)
    hi_all = np.array([-np.inf, -np.inf], dtype=np.float64)
    for br in branches:
        poly = np.array([[-1e5, -1e5], [1e5, -1e5], [1e5, 1e5], [-1e5, 1e5]], dtype=np.float64)
        for h in _extract_conjunct_halfspaces(br):
            sp = reg.specs[h.surf_idx]
            if sp.kind != "PLANE":
                continue
            nx, ny, nz = sp.vec1
            if abs(nx) + abs(ny) <= 1e-12:
                continue
            rhs = sp.s1 - nz * (z_mid if math.isfinite(z_mid) else 0.0)
            poly = _clip_polygon_2d(poly, nx, ny, rhs, keep_lt=(h.side < 0))
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            b_lo = poly.min(axis=0)
            b_hi = poly.max(axis=0)
            if np.all(np.abs(b_lo) < 9e4) and np.all(np.abs(b_hi) < 9e4):
                lo_all = np.minimum(lo_all, b_lo)
                hi_all = np.maximum(hi_all, b_hi)
    if np.all(np.isfinite(lo_all)) and np.all(np.isfinite(hi_all)):
        return lo_all, hi_all
    return np.full(2, -np.inf), np.full(2, np.inf)


def _flatten_universe(
    univ,
    reg: _SurfaceRegistry,
    name_counts: dict[str, int],
    parent_ast: Any,
    parent_lo: np.ndarray,
    parent_hi: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    lat_counter: list[int],
    out_cells: list[_FlatCell],
    bounds: Optional[tuple[Sequence[float], Sequence[float]]],
    is_tile_ctx: Optional[tuple[int, set[int], np.ndarray]] = None,
) -> None:
    import openmc

    for cell in univ.cells.values():
        c_rot = np.asarray(cell.rotation_matrix, dtype=np.float64) if cell.rotation is not None else np.eye(3, dtype=np.float64)
        c_trans = np.asarray(cell.translation, dtype=np.float64) if cell.translation is not None else np.zeros(3, dtype=np.float64)
        if cell.region is not None:
            c_ast_local = _compile_region(cell.region, reg, rot, trans, cell.id)
            c_ast = _and_nodes([parent_ast, c_ast_local])
            r_lo, r_hi = cell.region.bounding_box
            w_lo, w_hi = _transform_bbox(np.asarray(r_lo, dtype=np.float64), np.asarray(r_hi, dtype=np.float64), rot, trans)
            c_lo = np.maximum(parent_lo, w_lo)
            c_hi = np.minimum(parent_hi, w_hi)
        else:
            c_ast = parent_ast
            c_lo, c_hi = parent_lo.copy(), parent_hi.copy()

        fill = cell.fill
        if fill is None or isinstance(fill, openmc.Material):
            mname = _material_label(fill, name_counts)
            temp = getattr(cell, "temperature", None)
            if isinstance(temp, (list, tuple, np.ndarray)):
                temp = float(temp[0])
            dens = getattr(cell, "density", None)
            mgroup = None
            tsurfs: set[int] = set()
            is_outer = False
            if is_tile_ctx is not None:
                lid, tsurfs, face_probes = is_tile_ctx
                # Merge only cells that actually touch the tile perimeter (e.g., outer moderator),
                # leaving inner pins, clad rings, and guide-tube interiors as distinct volumes.
                if cell.region is None or (face_probes is not None and len(face_probes) > 0 and c_ast is not None and bool(np.any(_eval_ast(c_ast, reg, face_probes)))):
                    is_outer = True
                    mgroup = (lid, mname, temp, dens)
            out_cells.append(
                _FlatCell(
                    cell_id=int(cell.id),
                    material_name=mname,
                    material_obj=fill,
                    temperature=float(temp) if temp is not None else None,
                    density=float(dens) if dens is not None else None,
                    ast=c_ast,
                    bbox_lo=c_lo,
                    bbox_hi=c_hi,
                    merge_group=mgroup,
                    tile_surfs=tsurfs,
                    is_tile_outer=is_outer,
                )
            )
        elif isinstance(fill, openmc.UniverseBase):
            new_rot = rot @ c_rot
            new_trans = rot @ c_trans + trans
            _flatten_universe(
                fill, reg, name_counts, c_ast, c_lo, c_hi, new_rot, new_trans,
                lat_counter, out_cells, bounds, is_tile_ctx=is_tile_ctx,
            )
        elif isinstance(fill, openmc.RectLattice):
            lid = lat_counter[0]
            lat_counter[0] += 1
            base_rot = rot @ c_rot
            base_trans = rot @ c_trans + trans
            shape = fill.shape
            ndim = fill.ndim
            pitch = np.asarray(fill.pitch, dtype=np.float64)
            ll = np.asarray(fill.lower_left, dtype=np.float64)
            nz = shape[2] if ndim == 3 else 1
            for iz in range(nz):
                for iy in range(shape[1]):
                    for ix in range(shape[0]):
                        idx = (ix, iy, iz) if ndim == 3 else (ix, iy)
                        sub_u = fill.get_universe(idx)
                        tile_center = np.array(
                            [
                                ll[0] + (ix + 0.5) * pitch[0],
                                ll[1] + (iy + 0.5) * pitch[1],
                                (ll[2] + (iz + 0.5) * pitch[2]) if ndim == 3 else 0.0,
                            ],
                            dtype=np.float64,
                        )
                        t_lo_loc = np.array(
                            [-0.5 * pitch[0], -0.5 * pitch[1], (-0.5 * pitch[2]) if ndim == 3 else -np.inf],
                            dtype=np.float64,
                        )
                        t_hi_loc = np.array(
                            [0.5 * pitch[0], 0.5 * pitch[1], (0.5 * pitch[2]) if ndim == 3 else np.inf],
                            dtype=np.float64,
                        )
                        t_rot = base_rot
                        t_trans = base_rot @ tile_center + base_trans
                        t_ast_loc, tsurfs = _build_tile_box_region(reg, t_lo_loc, t_hi_loc, t_rot, t_trans, ndim == 3)
                        t_ast = _and_nodes([c_ast, t_ast_loc])
                        tw_lo, tw_hi = _transform_bbox(t_lo_loc, t_hi_loc, t_rot, t_trans)
                        merged_lo = np.maximum(c_lo, tw_lo)
                        merged_hi = np.minimum(c_hi, tw_hi)
                        if np.any(merged_lo >= merged_hi - 1e-12):
                            continue
                        ctr_w = 0.5 * (
                            np.where(np.isfinite(merged_lo), merged_lo, t_trans)
                            + np.where(np.isfinite(merged_hi), merged_hi, t_trans)
                        )
                        if not _ast_has_xy_area(t_ast, reg, float(ctr_w[2])):
                            continue
                        z_loc = float(np.dot(ctr_w - t_trans, t_rot[:, 2]))
                        eps_w = 1e-5 * min(float(pitch[0]), float(pitch[1]))
                        local_probes = np.array(
                            [
                                [0.5 * pitch[0] - eps_w, 0.0, z_loc],
                                [-0.5 * pitch[0] + eps_w, 0.0, z_loc],
                                [0.0, 0.5 * pitch[1] - eps_w, z_loc],
                                [0.0, -0.5 * pitch[1] + eps_w, z_loc],
                            ],
                            dtype=np.float64,
                        )
                        face_probes = local_probes @ t_rot.T + t_trans
                        _flatten_universe(
                            sub_u, reg, name_counts, t_ast, merged_lo, merged_hi,
                            t_rot, t_trans, lat_counter, out_cells, bounds,
                            is_tile_ctx=(lid, tsurfs, face_probes),
                        )
        elif isinstance(fill, openmc.HexLattice):
            lid = lat_counter[0]
            lat_counter[0] += 1
            base_rot = rot @ c_rot
            base_trans = rot @ c_trans + trans
            pitch = np.asarray(fill.pitch, dtype=np.float64)
            p_xy = float(pitch[0])
            has_axial = fill.num_axial is not None
            nz = int(fill.num_axial) if has_axial else 1
            n_rings = int(fill.num_rings)
            outer_u = getattr(fill, "outer", None)
            extra_rings = 0
            eff_lo = c_lo.copy()
            eff_hi = c_hi.copy()
            if not (np.all(np.isfinite(eff_lo[:2])) and np.all(np.isfinite(eff_hi[:2]))):
                z_m = 0.5 * (c_lo[2] + c_hi[2]) if (math.isfinite(c_lo[2]) and math.isfinite(c_hi[2])) else 0.0
                xy_lo, xy_hi = _ast_xy_bounds(c_ast, reg, z_m)
                eff_lo[:2] = np.where(np.isfinite(eff_lo[:2]), eff_lo[:2], xy_lo)
                eff_hi[:2] = np.where(np.isfinite(eff_hi[:2]), eff_hi[:2], xy_hi)
            if outer_u is not None and np.all(np.isfinite(eff_lo[:2])) and np.all(np.isfinite(eff_hi[:2])):
                corners_xy = np.array(
                    [[eff_lo[0], eff_lo[1], 0.0], [eff_hi[0], eff_lo[1], 0.0], [eff_lo[0], eff_hi[1], 0.0], [eff_hi[0], eff_hi[1], 0.0]],
                    dtype=np.float64,
                )
                rel_xy = (corners_xy - base_trans) @ base_rot
                max_r_xy = float(np.max(np.hypot(rel_xy[:, 0], rel_xy[:, 1])))
                needed_rings = int(math.ceil(max_r_xy / (0.8660254037844386 * p_xy))) + 1
                extra_rings = max(0, needed_rings - n_rings)
            tot_rings = n_rings + extra_rings
            z_lo = -0.5 * float(pitch[1]) if has_axial else None
            z_hi = 0.5 * float(pitch[1]) if has_axial else None
            r_hex = p_xy / math.sqrt(3.0)
            t_lo_loc = np.array([-r_hex, -r_hex, z_lo if z_lo is not None else -np.inf], dtype=np.float64)
            t_hi_loc = np.array([r_hex, r_hex, z_hi if z_hi is not None else np.inf], dtype=np.float64)
            eps_w = 1e-5 * p_xy
            ap = 0.5 * p_xy - eps_w
            h_angs = [math.pi / 6.0, math.pi / 2.0, 5.0 * math.pi / 6.0] if fill.orientation == "y" else [0.0, math.pi / 3.0, 2.0 * math.pi / 3.0]
            for iz in range(nz):
                for i1 in range(-(tot_rings - 1), tot_rings):
                    for i2 in range(-(tot_rings - 1), tot_rings):
                        ring_dist = max(abs(i1), abs(i2), abs(-i1 - i2))
                        if ring_dist >= tot_rings:
                            continue
                        idx = (i1, i2, iz) if has_axial else (i1, i2)
                        if ring_dist < n_rings:
                            sub_u = fill.get_universe(idx)
                        elif outer_u is not None:
                            sub_u = outer_u
                        else:
                            continue
                        lc = fill.get_local_coordinates((0.0, 0.0, 0.0), idx)
                        tile_center = np.array(
                            [-float(lc[0]), -float(lc[1]), -float(lc[2]) if has_axial else 0.0],
                            dtype=np.float64,
                        )
                        t_rot = base_rot
                        t_trans = base_rot @ tile_center + base_trans
                        t_ast_loc, tsurfs = _build_hex_tile_region(
                            reg, p_xy, fill.orientation, np.zeros(3), z_lo, z_hi, t_rot, t_trans
                        )
                        t_ast = _and_nodes([c_ast, t_ast_loc])
                        tw_lo, tw_hi = _transform_bbox(t_lo_loc, t_hi_loc, t_rot, t_trans)
                        merged_lo = np.maximum(eff_lo, tw_lo)
                        merged_hi = np.minimum(eff_hi, tw_hi)
                        if np.any(merged_lo >= merged_hi - 1e-12):
                            continue
                        ctr_w = 0.5 * (
                            np.where(np.isfinite(merged_lo), merged_lo, t_trans)
                            + np.where(np.isfinite(merged_hi), merged_hi, t_trans)
                        )
                        if not _ast_has_xy_area(t_ast, reg, float(ctr_w[2])):
                            continue
                        z_loc = float(np.dot(ctr_w - t_trans, t_rot[:, 2]))
                        local_probes = np.array(
                            [[s * ap * math.cos(a), s * ap * math.sin(a), z_loc] for a in h_angs for s in (1.0, -1.0)],
                            dtype=np.float64,
                        )
                        face_probes = local_probes @ t_rot.T + t_trans
                        _flatten_universe(
                            sub_u, reg, name_counts, t_ast, merged_lo, merged_hi,
                            t_rot, t_trans, lat_counter, out_cells, bounds,
                            is_tile_ctx=(lid, tsurfs, face_probes),
                        )
        else:
            raise ValueError(f"Unsupported fill type '{type(fill).__name__}' in CSG cell {cell.id}")


def compile_csg_to_mesh_input(
    geometry_or_universe,
    *,
    bounds: Optional[tuple[Sequence[float], Sequence[float]]] = None,
    merge_lattice_cells: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[VolumeInfo], list[SurfaceInfo], list[AnalyticPatch], list[_FlatCell]]:
    """Compile an OpenMC Geometry or Universe into AetherMC arrays + AnalyticPatches."""
    import openmc

    if isinstance(geometry_or_universe, openmc.Geometry):
        root_univ = geometry_or_universe.root_universe
    elif isinstance(geometry_or_universe, openmc.UniverseBase):
        root_univ = geometry_or_universe
    else:
        raise TypeError("Expected openmc.Geometry or openmc.UniverseBase")

    mats: list[Any] = []
    _gather_unique_materials(root_univ, mats)
    uniq_mats = {m.id: m for m in mats}
    name_counts: dict[str, int] = {}
    for m in uniq_mats.values():
        nm = (getattr(m, "name", "") or "").strip().lower()
        if nm:
            name_counts[nm] = name_counts.get(nm, 0) + 1

    if bounds is not None:
        init_lo = np.asarray(bounds[0], dtype=np.float64)
        init_hi = np.asarray(bounds[1], dtype=np.float64)
    else:
        try:
            bb = root_univ.bounding_box
            init_lo = np.asarray(bb[0], dtype=np.float64)
            init_hi = np.asarray(bb[1], dtype=np.float64)
        except Exception:
            init_lo = np.full(3, -np.inf)
            init_hi = np.full(3, np.inf)

    reg = _SurfaceRegistry()
    flat_cells: list[_FlatCell] = []
    _flatten_universe(
        root_univ,
        reg,
        name_counts,
        None,
        init_lo,
        init_hi,
        np.eye(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        [0],
        flat_cells,
        bounds,
    )
    if not flat_cells:
        raise ValueError("No CSG cells found to compile")

    if merge_lattice_cells:
        flat_cells = _merge_lattice_outer_cells(flat_cells, reg)

    # Determine finite domain bounding box from cell bounding boxes or finite planes/cyls/spheres
    fin_lo = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    fin_hi = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    for c in flat_cells:
        for a in range(3):
            if np.isfinite(c.bbox_lo[a]):
                fin_lo[a] = min(fin_lo[a], c.bbox_lo[a])
            if np.isfinite(c.bbox_hi[a]):
                fin_hi[a] = max(fin_hi[a], c.bbox_hi[a])
    for sp in reg.specs:
        if sp.kind == "SPHERE":
            c = np.array(sp.vec1)
            fin_lo = np.minimum(fin_lo, c - sp.s1)
            fin_hi = np.maximum(fin_hi, c + sp.s1)
        elif sp.kind == "CYL":
            # Axis-aligned / general cylinder radial bounds
            u = np.array(sp.vec2)
            for a in range(3):
                if abs(u[a]) < 1e-10:
                    fin_lo[a] = min(fin_lo[a], sp.vec1[a] - sp.s1)
                    fin_hi[a] = max(fin_hi[a], sp.vec1[a] + sp.s1)
        elif sp.kind == "PLANE":
            n = sp.vec1
            for a in range(3):
                if abs(abs(n[a]) - 1.0) < 1e-12:
                    coord = sp.s1 / n[a]
                    fin_lo[a] = min(fin_lo[a], coord)
                    fin_hi[a] = max(fin_hi[a], coord)
    if np.isfinite(fin_lo[2]) and np.isfinite(fin_hi[2]):
        for sp in reg.specs:
            if sp.kind == "ZCONE":
                z0_apex = sp.vec1[2]
                rmax = sp.s1 * max(abs(fin_lo[2] - z0_apex), abs(fin_hi[2] - z0_apex))
                fin_lo[0] = min(fin_lo[0], -rmax)
                fin_lo[1] = min(fin_lo[1], -rmax)
                fin_hi[0] = max(fin_hi[0], rmax)
                fin_hi[1] = max(fin_hi[1], rmax)
    if not (np.all(np.isfinite(fin_lo)) and np.all(np.isfinite(fin_hi))):
        raise ValueError("CSG geometry has unbounded extent; specify finite outer surfaces or `bounds=(lo, hi)`.")
    dom_lo = fin_lo.copy()
    dom_hi = fin_hi.copy()
    diag = float(np.linalg.norm(dom_hi - dom_lo))
    dom_pad = max(0.05 * diag, 1.0)

    n_mat_vols = len(flat_cells)
    ic_vol_idx = n_mat_vols

    def locate_points(pts: np.ndarray) -> np.ndarray:
        out = np.full(len(pts), ic_vol_idx, dtype=np.int32)
        for vi, cell in enumerate(flat_cells):
            if cell.ast is None:
                continue
            m = (out == ic_vol_idx) & _eval_ast(cell.ast, reg, pts)
            out[m] = vi
        return out

    # Gather which volumes touch each canonical surface
    surf_to_vols: list[set[int]] = [set() for _ in reg.specs]
    for vi, c in enumerate(flat_cells):
        s_set: set[int] = set()
        if c.ast is not None:
            _collect_surfaces(c.ast, s_set)
        for sidx in s_set:
            surf_to_vols[sidx].add(vi)

    # Identify planar vs curved boundaries per volume
    verts_list: list[tuple[float, float, float]] = []
    vert_map: dict[tuple[int, int, int], int] = {}
    tris_list: list[tuple[int, int, int]] = []
    tri_surf_list: list[int] = []
    out_surfs: list[SurfaceInfo] = []
    out_patches: list[AnalyticPatch] = []
    next_gid = 1

    def add_vert(pt: np.ndarray) -> int:
        k = (int(round(pt[0] * 1e11)), int(round(pt[1] * 1e11)), int(round(pt[2] * 1e11)))
        idx = vert_map.get(k)
        if idx is None:
            idx = len(verts_list)
            verts_list.append((float(pt[0]), float(pt[1]), float(pt[2])))
            vert_map[k] = idx
        return idx

    def emit_surface(fwd_v: int, bwd_v: int, bc: BoundaryCondition) -> int:
        nonlocal next_gid
        sidx = len(out_surfs)
        out_surfs.append(SurfaceInfo(sidx, next_gid, fwd_v, bwd_v, bc))
        next_gid += 1
        return sidx

    # Helper: extract all conjunct planes & radial curve constraints for each cell (per Or branch if merged)
    def cell_branches(cell: _FlatCell) -> list[Any]:
        if isinstance(cell.ast, _Or):
            return list(cell.ast.children)
        return [cell.ast]

    # Collect global z/axial cuts on every CYL and ZCONE surface
    plane_specs = [sp for sp in reg.specs if sp.kind == "PLANE"]

    # Track which (cell_idx, branch_idx) uses which DISK caps on a plane so box moderator
    # outer quads don't skip or duplicate pins.
    def try_emit_analytic_cap_on_plane(
        vi: int,
        branch_ast: Any,
        sp_plane: _SurfaceSpec,
        plane_side: int,  # -1 if cell is on - side of plane (normal points +n), +1 if + side (normal points -n)
    ) -> bool:
        """If branch is a circular/annular cylinder or Z-cone capped at plane sp_plane, emit DISK patch."""
        hs_list = _extract_conjunct_halfspaces(branch_ast)
        cyl_hs = [h for h in hs_list if reg.specs[h.surf_idx].kind == "CYL"]
        cone_hs = [h for h in hs_list if reg.specs[h.surf_idx].kind == "ZCONE"]
        # Pure pin/annulus/cone has no horizontal bounding planes cutting across the circle
        other_planes = [
            h for h in hs_list
            if reg.specs[h.surf_idx].kind == "PLANE" and h.surf_idx != sp_plane.idx
        ]
        n_pl = np.array(sp_plane.vec1, dtype=np.float64)
        p_on_plane = sp_plane.s1 * n_pl

        if cyl_hs and not cone_hs:
            ax = np.array(reg.specs[cyl_hs[0].surf_idx].vec2, dtype=np.float64)
            if abs(abs(float(np.dot(n_pl, ax))) - 1.0) > 1e-9:
                return False

            r_in = 0.0
            r_out = None
            c_ref = None
            for hc in cyl_hs:
                csp = reg.specs[hc.surf_idx]
                c_ref = np.array(csp.vec1, dtype=np.float64)
                if hc.side < 0:
                    r_out = min(r_out, csp.s1) if r_out is not None else csp.s1
                else:
                    r_in = max(r_in, csp.s1)
            if r_out is None or r_out <= r_in + 1e-12 or c_ref is None:
                return False

            # Disk center = projection of cylinder center onto plane
            p0 = c_ref + (sp_plane.s1 - float(np.dot(c_ref, n_pl))) * n_pl

            # Verify no other planar constraint clips or cuts across the [r_in, r_out] disk
            # (enclosing lattice tile planes and outer domain box planes satisfy this!)
            for hp in other_planes:
                hsp = reg.specs[hp.surf_idx]
                on = np.array(hsp.vec1, dtype=np.float64)
                if abs(abs(float(np.dot(on, ax))) - 1.0) < 1e-9:
                    continue
                on_perp = on - float(np.dot(on, ax)) * ax
                perp_norm = float(np.linalg.norm(on_perp))
                val_c = float(np.dot(on, p0)) - hsp.s1
                if hp.side < 0:
                    if val_c > -r_out * perp_norm + 1e-9:
                        return False
                else:
                    if val_c < r_out * perp_norm - 1e-9:
                        return False
            out_n = (-plane_side) * n_pl  # points out of vi across sp_plane
            eps = max(1e-6, 1e-5 * (r_out - r_in))
            r_mid = 0.5 * (r_in + r_out)
            u_p, _ = _plane_basis(out_n)
            probe_bwd = (p0 + r_mid * u_p + eps * out_n).reshape(1, 3)
            bwd_v = int(locate_points(probe_bwd)[0])
            if bwd_v == vi:
                return False
            sidx = emit_surface(vi, bwd_v, sp_plane.bc)
            out_patches.append(
                AnalyticPatch(
                    surf_idx=sidx,
                    kind=AnalyticKind.DISK,
                    sign_fwd=1.0,
                    p0=(float(p0[0]), float(p0[1]), float(p0[2])),
                    ax=(float(out_n[0]), float(out_n[1]), float(out_n[2])),
                    r=float(r_out),
                    r_in=float(r_in),
                )
            )
            return True

        if cone_hs and not cyl_hs:
            if abs(abs(float(n_pl[2])) - 1.0) > 1e-9:
                return False
            z_pl = float(sp_plane.s1 / n_pl[2])
            r_in = 0.0
            r_out = None
            for hc in cone_hs:
                ksp = reg.specs[hc.surf_idx]
                rk = ksp.s1 * abs(z_pl - ksp.vec1[2])
                if hc.side < 0:
                    r_out = min(r_out, rk) if r_out is not None else rk
                else:
                    r_in = max(r_in, rk)
            if r_out is None or r_out <= r_in + 1e-12:
                return True  # Point apex on plane: zero area, handled smoothly
            p0 = np.array([0.0, 0.0, z_pl], dtype=np.float64)
            z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            for hp in other_planes:
                hsp = reg.specs[hp.surf_idx]
                on = np.array(hsp.vec1, dtype=np.float64)
                if abs(abs(float(on[2])) - 1.0) < 1e-9:
                    continue
                perp_norm = float(np.linalg.norm(on - float(on[2]) * z_ax))
                val_c = float(np.dot(on, p0)) - hsp.s1
                if hp.side < 0:
                    if val_c > -r_out * perp_norm + 1e-9:
                        return False
                else:
                    if val_c < r_out * perp_norm - 1e-9:
                        return False
            out_n = (-plane_side) * n_pl
            eps = max(1e-6, 1e-5 * (r_out - r_in))
            r_mid = 0.5 * (r_in + r_out)
            probe_bwd = (p0 + np.array([r_mid, 0.0, 0.0]) + eps * out_n).reshape(1, 3)
            bwd_v = int(locate_points(probe_bwd)[0])
            if bwd_v == vi:
                return False
            sidx = emit_surface(vi, bwd_v, sp_plane.bc)
            out_patches.append(
                AnalyticPatch(
                    surf_idx=sidx,
                    kind=AnalyticKind.DISK,
                    sign_fwd=1.0,
                    p0=(0.0, 0.0, float(z_pl)),
                    ax=(float(out_n[0]), float(out_n[1]), float(out_n[2])),
                    r=float(r_out),
                    r_in=float(r_in),
                )
            )
            return True

        return False

    # 1) Emit all PLANAR faces (with exact DISK cap fastpath & planar clipping!)
    # Notice: for merged lattice outer cells, if the outer box has simple overall planar faces,
    # iterate over all non-internal surfaces; and for non-merged cells iterate over all referenced planes.
    emitted_disk_keys: set[tuple] = set()
    for sp in plane_specs:
        n_w = np.array(sp.vec1, dtype=np.float64)
        u_ax, v_ax = _plane_basis(n_w)
        p_ref = sp.s1 * n_w
        big = dom_pad + diag + 10.0
        base_poly_2d = np.array(
            [[-big, -big], [big, -big], [big, big], [-big, big]],
            dtype=np.float64,
        )

        # Clip base quad against overall domain bbox planes so even unbounded cells get bounded neatly
        # only when clipped on that plane; actually cell conjunct planes bound it cleanly!
        # Map neighbor cells on + side vs - side of sp
        pos_cells: list[tuple[int, Any]] = []
        neg_cells: list[tuple[int, Any]] = []

        for vi in sorted(surf_to_vols[sp.idx]):
            cell = flat_cells[vi]
            for br in cell_branches(cell):
                hs_list = _extract_conjunct_halfspaces(br)
                sides = [h.side for h in hs_list if h.surf_idx == sp.idx]
                if not sides:
                    continue
                if -1 in sides:
                    neg_cells.append((vi, br))
                if +1 in sides:
                    pos_cells.append((vi, br))

        # Keep track of planar regions already emitted on this plane by (fwd_v, bwd_v, clipped poly)
        def clip_branch_poly(poly: np.ndarray, br: Any) -> np.ndarray:
            p2 = poly
            for h in _extract_conjunct_halfspaces(br):
                if h.surf_idx == sp.idx:
                    continue
                osp = reg.specs[h.surf_idx]
                if osp.kind != "PLANE":
                    continue
                on = np.array(osp.vec1, dtype=np.float64)
                # (p_ref + u*u_ax + v*v_ax) . on - osp.s1 = a*u + b*v - c
                a = float(np.dot(u_ax, on))
                b = float(np.dot(v_ax, on))
                c = osp.s1 - float(np.dot(p_ref, on))
                if abs(a) + abs(b) < 1e-12:
                    # Parallel plane: check feasibility at p_ref
                    val = float(np.dot(p_ref, on)) - osp.s1
                    ok = (val > -1e-9) if h.side > 0 else (val < 1e-9)
                    if not ok:
                        return np.zeros((0, 2), dtype=np.float64)
                    continue
                p2 = _clip_polygon_2d(p2, a, b, c, keep_lt=(h.side < 0))
                if len(p2) < 3:
                    return np.zeros((0, 2), dtype=np.float64)
            return p2

        def poly_area_2d(p2: np.ndarray) -> float:
            if len(p2) < 3:
                return 0.0
            x, y = p2[:, 0], p2[:, 1]
            return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))

        def sample_face_points(p2: np.ndarray) -> np.ndarray:
            ctr = p2.mean(axis=0)
            pts2 = [ctr]
            n_v = len(p2)
            for idx_v in range(n_v):
                v0 = p2[idx_v]
                v1 = p2[(idx_v + 1) % n_v]
                for w in (0.35, 0.70, 0.92):
                    pts2.append((1.0 - w) * ctr + w * v0)
                    pts2.append((1.0 - w) * ctr + w * (0.5 * (v0 + v1)))
            arr2 = np.asarray(pts2, dtype=np.float64)
            return p_ref + arr2[:, 0:1] * u_ax + arr2[:, 1:2] * v_ax

        # Emit planar face on side sgn (-1 -> outward normal +n_w; +1 -> outward normal -n_w)
        # Emit all (-1) faces, and emit (+1) faces ONLY where the opposite (-1) side is IC.
        for vi, br in neg_cells:
            if try_emit_analytic_cap_on_plane(vi, br, sp, -1):
                continue
            p_neg = clip_branch_poly(base_poly_2d, br)
            if poly_area_2d(p_neg) <= 1e-12:
                continue

            eps = max(1e-6, 1e-6 * diag)
            emitted_any_sub = False
            for vj, br_j in pos_cells:
                if vj == vi:
                    continue
                p_sub = clip_branch_poly(p_neg, br_j)
                if poly_area_2d(p_sub) <= 1e-12:
                    continue
                spts = sample_face_points(p_sub)
                v_minus = locate_points(spts - eps * n_w)
                v_plus = locate_points(spts + eps * n_w)
                if not np.any((v_minus == vi) & (v_plus == vj)):
                    continue
                sidx = emit_surface(vi, vj, sp.bc)
                vids = [add_vert(p_ref + q[0] * u_ax + q[1] * v_ax) for q in p_sub]
                for k in range(1, len(vids) - 1):
                    tris_list.append((vids[0], vids[k], vids[k + 1]))
                    tri_surf_list.append(sidx)
                emitted_any_sub = True

            # Skip internal same-volume lattice seams cleanly
            if not emitted_any_sub:
                spts = sample_face_points(p_neg)
                v_minus = locate_points(spts - eps * n_w)
                v_plus = locate_points(spts + eps * n_w)
                if np.any((v_minus == vi) & (v_plus == ic_vol_idx)):
                    sidx = emit_surface(vi, ic_vol_idx, sp.bc)
                    vids = [add_vert(p_ref + q[0] * u_ax + q[1] * v_ax) for q in p_neg]
                    for k in range(1, len(vids) - 1):
                        tris_list.append((vids[0], vids[k], vids[k + 1]))
                        tri_surf_list.append(sidx)

        for vi, br in pos_cells:
            if try_emit_analytic_cap_on_plane(vi, br, sp, +1):
                continue
            p_pos = clip_branch_poly(base_poly_2d, br)
            if poly_area_2d(p_pos) <= 1e-12:
                continue
            eps = max(1e-6, 1e-6 * diag)
            spts = sample_face_points(p_pos)
            v_minus = locate_points(spts - eps * n_w)
            v_plus = locate_points(spts + eps * n_w)
            if np.any((v_plus == vi) & (v_minus == ic_vol_idx)):
                # Outward normal points from vi (+) into IC (-) -> -n_w
                sidx = emit_surface(vi, ic_vol_idx, sp.bc)
                vids = [add_vert(p_ref + q[0] * u_ax + q[1] * v_ax) for q in p_pos[::-1]]
                for k in range(1, len(vids) - 1):
                    tris_list.append((vids[0], vids[k], vids[k + 1]))
                    tri_surf_list.append(sidx)

    del emitted_disk_keys

    # 2) Emit all CYLINDER surfaces (AnalyticKind.GCYL)
    for sp in reg.specs:
        if sp.kind != "CYL":
            continue
        p_perp = np.array(sp.vec1, dtype=np.float64)
        u_ax = np.array(sp.vec2, dtype=np.float64)
        r = sp.s1
        e1_ax, e2_ax = _plane_basis(u_ax)

        # Collect axial z planes (orthogonal to u_ax) and sector planes (containing axis line)
        z_cuts: list[float] = []
        sector_angles: list[float] = []
        for vi in surf_to_vols[sp.idx]:
            for br in cell_branches(flat_cells[vi]):
                hs_br = _extract_conjunct_halfspaces(br)
                if not any(h.surf_idx == sp.idx for h in hs_br):
                    continue
                for h in hs_br:
                    osp = reg.specs[h.surf_idx]
                    if osp.kind != "PLANE":
                        continue
                    on = np.array(osp.vec1, dtype=np.float64)
                    dot_au = float(np.dot(on, u_ax))
                    if abs(abs(dot_au) - 1.0) < 1e-9:
                        z_cuts.append(float((osp.s1 - np.dot(p_perp, on)) / dot_au))
                    elif abs(dot_au) < 1e-9 and abs(float(np.dot(p_perp, on)) - osp.s1) < 1e-9:
                        ang = math.atan2(float(np.dot(on, e2_ax)), float(np.dot(on, e1_ax)))
                        # Plane normal points perpendicular to ray; tangent angles along cylinder rim are ang +/- pi/2
                        for ta in (ang + 0.5 * math.pi, ang - 0.5 * math.pi):
                            sector_angles.append(ta % (2.0 * math.pi))

        if len(z_cuts) < 2:
            # Project finite domain bounding box onto u_ax as fallback bounds
            corners = np.array(
                [[x, y, z] for x in (dom_lo[0], dom_hi[0]) for y in (dom_lo[1], dom_hi[1]) for z in (dom_lo[2], dom_hi[2])],
                dtype=np.float64,
            )
            zs = (corners - p_perp) @ u_ax
            z_cuts.extend([float(zs.min()), float(zs.max())])

        z_cuts_sorted = sorted(set(round(z, 10) for z in z_cuts))
        if len(z_cuts_sorted) < 2:
            raise ValueError(f"Cylinder (r={r}) lacks distinct axial bounds")

        # Unique sorted sector intervals (in [0, 2*pi)) if sector planes exist
        if sector_angles:
            angs = sorted(set(round(a % (2.0 * math.pi), 10) for a in sector_angles))
            intervals = []
            for k in range(len(angs)):
                a0 = angs[k]
                a1 = angs[(k + 1) % len(angs)]
                if a1 <= a0:
                    a1 += 2.0 * math.pi
                if a1 - a0 > math.pi + 1e-6:
                    amid = 0.5 * (a0 + a1)
                    intervals.append((a0, amid))
                    intervals.append((amid, a1))
                elif a1 - a0 > 1e-8:
                    intervals.append((a0, a1))
        else:
            intervals = [(0.0, 2.0 * math.pi)]

        eps_r = max(1e-6, 1e-4 * r)
        for zi in range(len(z_cuts_sorted) - 1):
            z0, z1 = z_cuts_sorted[zi], z_cuts_sorted[zi + 1]
            if z1 - z0 <= 1e-10:
                continue
            z_mid = 0.5 * (z0 + z1)
            for phi0, phi1 in intervals:
                phi_mid = 0.5 * (phi0 + phi1)
                radial = math.cos(phi_mid) * e1_ax + math.sin(phi_mid) * e2_ax
                base_pt = p_perp + z_mid * u_ax
                p_in = (base_pt + max(1e-9, r - eps_r) * radial).reshape(1, 3)
                p_out = (base_pt + (r + eps_r) * radial).reshape(1, 3)
                v_in = int(locate_points(p_in)[0])
                v_out = int(locate_points(p_out)[0])
                if v_in == v_out:
                    continue
                sidx = emit_surface(v_in, v_out, sp.bc)
                p0_seg = p_perp + z0 * u_ax
                has_sec = (phi1 - phi0) < (2.0 * math.pi - 1e-6)
                sn0 = (-math.sin(phi0) * e1_ax + math.cos(phi0) * e2_ax) if has_sec else np.zeros(3)
                sn1 = (math.sin(phi1) * e1_ax - math.cos(phi1) * e2_ax) if has_sec else np.zeros(3)
                out_patches.append(
                    AnalyticPatch(
                        surf_idx=sidx,
                        kind=AnalyticKind.GCYL,
                        sign_fwd=1.0,
                        p0=(float(p0_seg[0]), float(p0_seg[1]), float(p0_seg[2])),
                        ax=(float(u_ax[0]), float(u_ax[1]), float(u_ax[2])),
                        r=float(r),
                        len=float(z1 - z0),
                        has_caps=False,
                        has_sector=has_sec,
                        sec_n0=(float(sn0[0]), float(sn0[1]), float(sn0[2])),
                        sec_n1=(float(sn1[0]), float(sn1[1]), float(sn1[2])),
                    )
                )

    # 3) Emit all SPHERE surfaces (AnalyticKind.SPHERE)
    for sp in reg.specs:
        if sp.kind != "SPHERE":
            continue
        c = np.array(sp.vec1, dtype=np.float64)
        r = sp.s1
        eps_r = max(1e-6, 1e-4 * r)
        card = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
        pts_in = c + max(1e-9, r - eps_r) * card
        pts_out = c + (r + eps_r) * card
        vins = locate_points(pts_in)
        vouts = locate_points(pts_out)
        if len(set(vins.tolist())) != 1 or len(set(vouts.tolist())) != 1:
            raise ValueError(
                "Sliced spheres (truncated by planes or intersecting bodies) cannot be represented "
                "as an uncut SpherePatch; keep sliced sphere cells in native OpenMC CSG."
            )
        v_in, v_out = int(vins[0]), int(vouts[0])
        if v_in != v_out:
            sidx = emit_surface(v_in, v_out, sp.bc)
            out_patches.append(
                AnalyticPatch(
                    surf_idx=sidx,
                    kind=AnalyticKind.SPHERE,
                    sign_fwd=1.0,
                    p0=(float(c[0]), float(c[1]), float(c[2])),
                    r=float(r),
                )
            )

    # 4) Emit all ZCONE surfaces (AnalyticKind.REVOLUTION_Z)
    for sp in reg.specs:
        if sp.kind != "ZCONE":
            continue
        z0_apex = sp.vec1[2]
        slope = sp.s1
        z_cuts = []
        for vi in surf_to_vols[sp.idx]:
            for br in cell_branches(flat_cells[vi]):
                hs_br = _extract_conjunct_halfspaces(br)
                if not any(h.surf_idx == sp.idx for h in hs_br):
                    continue
                for h in hs_br:
                    osp = reg.specs[h.surf_idx]
                    if osp.kind == "PLANE" and abs(abs(osp.vec1[2]) - 1.0) < 1e-9:
                        z_cuts.append(float(osp.s1 / osp.vec1[2]))
        if len(z_cuts) < 2:
            z_cuts.extend([float(dom_lo[2]), float(dom_hi[2])])
        z_cuts_sorted = sorted(set(round(z, 10) for z in z_cuts))
        if any(z_cuts_sorted[0] < z0_apex - 1e-9 and z_cuts_sorted[-1] > z0_apex + 1e-9 for _ in [0]):
            z_cuts_sorted = sorted(set(z_cuts_sorted + [round(z0_apex, 10)]))

        for zi in range(len(z_cuts_sorted) - 1):
            za, zb = z_cuts_sorted[zi], z_cuts_sorted[zi + 1]
            if zb - za <= 1e-10:
                continue
            ra = slope * abs(za - z0_apex)
            rb = slope * abs(zb - z0_apex)
            zm = 0.5 * (za + zb)
            rm = 0.5 * (ra + rb)
            eps_r = max(1e-6, 1e-4 * max(rm, 1.0))
            v_in = int(locate_points(np.array([[max(0.0, rm - eps_r), 0.0, zm]]))[0])
            v_out = int(locate_points(np.array([[rm + eps_r, 0.0, zm]]))[0])
            if v_in == v_out:
                continue
            sidx = emit_surface(v_in, v_out, sp.bc)
            out_patches.append(
                AnalyticPatch(
                    surf_idx=sidx,
                    kind=AnalyticKind.REVOLUTION_Z,
                    sign_fwd=1.0,
                    ax=(float(ra), float(za), float(rb)),
                    len=float(zb),
                )
            )

    if not out_surfs:
        raise ValueError("CSG compilation produced 0 boundary surfaces")

    volumes: list[VolumeInfo] = []
    for vi, c in enumerate(flat_cells):
        volumes.append(VolumeInfo(vi, vi + 1, c.material_name, is_implicit_complement=False, is_graveyard=False))
    volumes.append(VolumeInfo(ic_vol_idx, ic_vol_idx + 1, "void", is_implicit_complement=True, is_graveyard=False))

    verts_arr = np.asarray(verts_list, dtype=np.float64) if verts_list else np.zeros((0, 3), dtype=np.float64)
    tris_arr = np.asarray(tris_list, dtype=np.int32) if tris_list else np.zeros((0, 3), dtype=np.int32)
    tsurf_arr = np.asarray(tri_surf_list, dtype=np.int32) if tri_surf_list else np.zeros((0,), dtype=np.int32)

    return verts_arr, tris_arr, tsurf_arr, volumes, out_surfs, out_patches, flat_cells


def from_csg(
    geometry_or_universe,
    *,
    output: Optional[Union[str, Path]] = None,
    config: Optional[Config] = None,
    bounds: Optional[tuple[Sequence[float], Sequence[float]]] = None,
    merge_lattice_cells: bool = True,
) -> Engine:
    """Compile an OpenMC Geometry or Universe directly into an AetherMC Engine (zero STL/MOAB).

    Supports planar boundaries, concentric/submerged spheres, cylinders (arbitrary axis & sectors),
    Z-cones, nested transformed universes, and RectLattice / HexLattice assemblies. Unsupported
    surfaces (torus, general quadrics, truncated spheres) raise a clear ``ValueError`` so those
    cells can remain in native OpenMC CSG via hybrid nesting.
    """
    verts, tris, tsurf, vols, surfs, patches, _ = compile_csg_to_mesh_input(
        geometry_or_universe, bounds=bounds, merge_lattice_cells=merge_lattice_cells
    )
    if output is not None:
        save_amc(output, verts, tris, tsurf, vols, surfs, analytic_patches=patches)
    return Engine.from_arrays(verts, tris, tsurf, vols, surfs, config=config, analytic_patches=patches)
