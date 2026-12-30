import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class AetherMCBuildExt(build_ext):
    """Builds the standalone zero-dependency libaethermc shared library."""

    def build_extension(self, ext):
        root = Path(__file__).resolve().parent
        ext_fullpath = Path(self.get_ext_fullpath(ext.name)).resolve()
        ext_fullpath.parent.mkdir(parents=True, exist_ok=True)

        system = platform.system()
        cxx = os.environ.get("CXX")
        if not cxx:
            for cand in ("/usr/bin/g++", "g++", "clang++", "c++"):
                found = shutil.which(cand)
                if found:
                    cxx = found
                    break
        if not cxx:
            raise RuntimeError("No C++17 compiler found (set CXX environment variable).")

        sources = [
            str(root / "src" / "aethermc.cpp"),
            str(root / "src" / "aethermc_asd.cpp"),
            str(root / "src" / "aethermc_c.cpp"),
            str(root / "src" / "aethermc_io.cpp"),
            str(root / "src" / "aethermc_tetmesh.cpp"),
            str(root / "src" / "aethermc_tetmesh_c.cpp"),
        ]
        include_dir = str(root / "include")

        if system == "Windows" and "cl" in Path(cxx).name.lower():
            cmd = [cxx, "/O2", "/std:c++17", "/LD", f"/I{include_dir}", *sources, f"/Fe:{ext_fullpath}"]
        else:
            cmd = [
                cxx,
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                f"-I{include_dir}",
            ]
            if os.environ.get("AETHERMC_PORTABLE", "0") != "1":
                cmd.append("-march=native")
            if system != "Darwin":
                cmd.append("-fopenmp")
            cmd.extend(sources)
            cmd.extend(["-o", str(ext_fullpath)])

        print(f"[AetherMC] Building native library: {' '.join(cmd)}")
        subprocess.check_call(cmd)


setup(
    ext_modules=[Extension("aethermc._libaethermc", sources=[])],
    cmdclass={"build_ext": AetherMCBuildExt},
)
