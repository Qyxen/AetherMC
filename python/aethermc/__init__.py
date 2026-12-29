"""AetherMC: Watertight Wide-BVH & Conservative Signed-Distance CAD Engine."""

from .engine import (
    BoundaryCondition,
    BuildStats,
    Config,
    Engine,
    RayHit,
    SurfaceInfo,
    VolumeInfo,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BoundaryCondition",
    "BuildStats",
    "Config",
    "Engine",
    "RayHit",
    "SurfaceInfo",
    "VolumeInfo",
]
