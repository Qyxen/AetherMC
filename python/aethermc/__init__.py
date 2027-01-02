"""AetherMC: Watertight Wide-BVH & Conservative Signed-Distance CAD Engine."""

from pathlib import Path
from typing import Optional, Union

from .csg import compile_csg_to_mesh_input, from_csg
from .engine import (
    AnalyticKind,
    AnalyticPatch,
    BoundaryCondition,
    BuildStats,
    Config,
    Engine,
    RayHit,
    SurfaceInfo,
    VolumeInfo,
)
from .io_amc import from_amc, load_amc_arrays, load_amc_data, save_amc
from .io_h5m import from_h5m, load_h5m_arrays
from .io_stl import from_stl, load_stl_arrays, read_stl_triangles, write_stl_binary
from .tetmesh import TetMesh, TetMeshStats

__version__ = "0.1.0"


def load(
    filename: Union[str, Path],
    *,
    config: Optional[Config] = None,
    length_multiplier: float = 1.0,
    **kwargs,
) -> Engine:
    """Auto-detect file format (.amc, .h5m, or .stl) and build an AetherMC Engine."""
    p = Path(filename)
    ext = p.suffix.lower()
    if ext == ".amc":
        return from_amc(p, config=config, length_multiplier=length_multiplier)
    if ext == ".h5m":
        return from_h5m(p, config=config, length_multiplier=length_multiplier)
    if ext == ".stl":
        return from_stl(p, config=config, length_multiplier=length_multiplier, **kwargs)
    raise ValueError(f"Unsupported geometry format '{ext}' (supported: .amc, .h5m, .stl)")


__all__ = [
    "__version__",
    "AnalyticKind",
    "AnalyticPatch",
    "BoundaryCondition",
    "BuildStats",
    "Config",
    "Engine",
    "RayHit",
    "SurfaceInfo",
    "TetMesh",
    "TetMeshStats",
    "VolumeInfo",
    "compile_csg_to_mesh_input",
    "from_amc",
    "from_csg",
    "from_h5m",
    "from_stl",
    "load",
    "load_amc_arrays",
    "load_amc_data",
    "load_h5m_arrays",
    "load_stl_arrays",
    "read_stl_triangles",
    "save_amc",
    "write_stl_binary",
]
