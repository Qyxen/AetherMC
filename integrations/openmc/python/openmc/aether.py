from numbers import Integral, Real
from pathlib import Path
import struct

import h5py
import lxml.etree as ET
import numpy as np

import openmc
import openmc.checkvalue as cv
from ._xml import get_text
from .checkvalue import check_type, check_value
from .surface import _BOUNDARY_TYPES
from .utility_funcs import input_path


def _read_amc_metadata(filename: Path, length_multiplier: float = 1.0):
    """Read bounding box and material names from an AetherMC .amc file."""
    with open(filename, 'rb') as f:
        data = f.read(28)
        if len(data) < 28 or data[:8] != b'AETHERMC':
            raise ValueError(f"Not a valid .amc file: {filename}")
        version, n_verts, n_tris, n_vols, n_surfs = struct.unpack('<I4i', data[8:28])
        if version != 1:
            raise ValueError(f"Unsupported .amc version {version}")
        if n_verts <= 0 or n_tris <= 0 or n_vols <= 0 or n_surfs <= 0:
            raise ValueError(f"Corrupt .amc header counts in {filename}")

        file_size = f.seek(0, 2)
        min_bytes = 28 + n_verts * 24 + n_tris * 16 + n_vols * 10 + n_surfs * 13
        if file_size < min_bytes:
            raise ValueError(
                f"Truncated .amc file {filename}: expected at least {min_bytes} bytes, got {file_size}"
            )
        rem_mat_bytes = file_size - min_bytes

        f.seek(28, 0)
        vert_buf = f.read(n_verts * 24)
        if len(vert_buf) != n_verts * 24:
            raise ValueError(f"Truncated vertex data in .amc file: {filename}")
        verts = np.frombuffer(vert_buf, dtype='<f8').reshape(n_verts, 3) * length_multiplier
        bbox = openmc.BoundingBox(verts.min(axis=0), verts.max(axis=0))

        # Skip triangles (3*int32) and tri_surf_idx (int32)
        f.seek(n_tris * 16, 1)

        materials = []
        for _ in range(n_vols):
            hdr = f.read(10)
            if len(hdr) != 10:
                raise ValueError(f"Truncated volume header in .amc file: {filename}")
            _gid, _is_ic, _is_gy, mat_len = struct.unpack('<iBBI', hdr)
            if mat_len > rem_mat_bytes:
                raise ValueError(f"Corrupt material length ({mat_len}) in .amc file: {filename}")
            rem_mat_bytes -= mat_len
            mat_raw = f.read(mat_len)
            if len(mat_raw) != mat_len:
                raise ValueError(f"Truncated material string in .amc file: {filename}")
            mat_name = mat_raw.decode('utf-8', errors='replace').strip()
            if mat_name and mat_name.lower() not in ('void', 'vacuum', 'graveyard'):
                materials.append(mat_name)

    return bbox, sorted(set(materials)), n_vols, n_surfs


class AetherMCUniverse(openmc.UniverseBase):
    """A CAD geometry universe accelerated by AetherMC (.h5m or .amc).

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the ``.h5m`` (MOAB HDF5) or ``.amc`` (AetherMC container) file.
    universe_id : int, optional
        Unique identifier of the universe.
    name : str, optional
        Name of the universe.
    auto_geom_ids : bool
        Set cell and surface IDs automatically on initialization (True) or
        preserve geometry IDs from the file (False).
    length_multiplier : float
        Coordinate scaling factor applied when loading the geometry.
    """

    def __init__(
        self,
        filename: cv.PathLike,
        universe_id=None,
        name: str = '',
        auto_geom_ids: bool = False,
        length_multiplier: float = 1.0,
    ):
        super().__init__(universe_id, name)
        self.filename = filename
        self.auto_geom_ids = auto_geom_ids
        self.length_multiplier = length_multiplier

    def __repr__(self):
        string = super().__repr__()
        string += '{: <16}=\t{}\n'.format('\tGeom', 'AetherMC')
        string += '{: <16}=\t{}\n'.format('\tFile', self.filename)
        if self.length_multiplier != 1.0:
            string += '{: <16}=\t{}\n'.format(
                '\tLength multiplier', self.length_multiplier
            )
        return string

    @property
    def filename(self):
        return self._filename

    @filename.setter
    def filename(self, val: cv.PathLike):
        cv.check_type('AetherMC filename', val, cv.PathLike)
        self._filename = input_path(val)

    @property
    def auto_geom_ids(self):
        return self._auto_geom_ids

    @auto_geom_ids.setter
    def auto_geom_ids(self, val):
        cv.check_type('AetherMC automatic geometry ids', val, bool)
        self._auto_geom_ids = val

    @property
    def length_multiplier(self):
        return self._length_multiplier

    @length_multiplier.setter
    def length_multiplier(self, val):
        cv.check_type('AetherMC length multiplier', val, Real)
        cv.check_greater_than('AetherMC length multiplier', val, 0.0)
        self._length_multiplier = float(val)

    @property
    def bounding_box(self):
        p = Path(self.filename)
        if p.suffix.lower() == '.amc':
            bbox, _, _, _ = _read_amc_metadata(p, self.length_multiplier)
            return bbox
        with h5py.File(p, 'r') as f:
            coords = f['tstt']['nodes']['coordinates'][()] * self.length_multiplier
            return openmc.BoundingBox(coords.min(axis=0), coords.max(axis=0))

    @property
    def material_names(self):
        p = Path(self.filename)
        if p.suffix.lower() == '.amc':
            _, mats, _, _ = _read_amc_metadata(p, self.length_multiplier)
            return mats
        mats = []
        with h5py.File(p, 'r') as f:
            tags = f['/tstt/tags']
            if 'NAME' in tags and 'values' in tags['NAME']:
                for tag in tags['NAME']['values']:
                    s = tag.tobytes().split(b'\x00', 1)[0].decode('utf-8', errors='ignore')
                    if s.lower().startswith('mat:'):
                        m = s[4:].split('/', 1)[0].strip()
                        if m.lower().endswith('_comp'):
                            m = m[:-5]
                        if m and m.lower() not in ('void', 'vacuum', 'graveyard'):
                            mats.append(m)
        return sorted(set(mats))

    def create_xml_subelement(self, xml_element, memo=None):
        if memo is None:
            memo = set()
        if self in memo:
            return
        memo.add(self)

        elem = ET.Element('aether_universe')
        elem.set('id', str(self.id))
        if self.name:
            elem.set('name', self.name)
        if self.auto_geom_ids:
            elem.set('auto_geom_ids', 'true')
        if self.length_multiplier != 1.0:
            elem.set('length_multiplier', str(self.length_multiplier))
        elem.set('filename', str(self.filename))
        if self.cells:
            for cell in self.cells.values():
                cell_elem = cell.create_xml_subelement(xml_element, memo)
                elem.append(cell_elem)
        xml_element.append(elem)

    def bounding_region(
        self,
        bounded_type: str = 'box',
        boundary_type: str = 'vacuum',
        starting_id: int = 10000,
        padding_distance: float = 0.0,
    ):
        check_type('boundary type', boundary_type, str)
        check_value('boundary type', boundary_type, _BOUNDARY_TYPES)
        check_type('starting surface id', starting_id, Integral)
        check_type('bounded type', bounded_type, str)
        check_value('bounded type', bounded_type, ('box', 'sphere'))

        bbox = self.bounding_box.expand(padding_distance, True)
        if bounded_type == 'sphere':
            radius = float(np.linalg.norm(bbox.upper_right - bbox.center))
            surf = openmc.Sphere(
                surface_id=starting_id,
                x0=bbox.center[0],
                y0=bbox.center[1],
                z0=bbox.center[2],
                r=radius,
                boundary_type=boundary_type,
            )
            return -surf

        lower_x = openmc.XPlane(bbox[0][0], surface_id=starting_id, boundary_type=boundary_type)
        upper_x = openmc.XPlane(bbox[1][0], surface_id=starting_id + 1, boundary_type=boundary_type)
        lower_y = openmc.YPlane(bbox[0][1], surface_id=starting_id + 2, boundary_type=boundary_type)
        upper_y = openmc.YPlane(bbox[1][1], surface_id=starting_id + 3, boundary_type=boundary_type)
        lower_z = openmc.ZPlane(bbox[0][2], surface_id=starting_id + 4, boundary_type=boundary_type)
        upper_z = openmc.ZPlane(bbox[1][2], surface_id=starting_id + 5, boundary_type=boundary_type)
        return +lower_x & -upper_x & +lower_y & -upper_y & +lower_z & -upper_z

    def bounded_universe(self, bounding_cell_id: int = 10000, **kwargs):
        bounding_cell = openmc.Cell(
            fill=self,
            cell_id=bounding_cell_id,
            region=self.bounding_region(**kwargs),
        )
        return openmc.Universe(cells=[bounding_cell])

    @classmethod
    def from_hdf5(cls, group):
        uid = int(group.name.split('/')[-1].lstrip('universe '))
        fname = group['filename'][()].decode() if 'filename' in group else ''
        name = group['name'][()].decode() if 'name' in group else ''
        length_multiplier = float(group.attrs.get('length_multiplier', 1.0))
        out = cls(fname, universe_id=uid, name=name, length_multiplier=length_multiplier)
        out.auto_geom_ids = bool(group.attrs.get('auto_geom_ids', False))
        return out

    @classmethod
    def from_xml_element(cls, elem, mats=None):
        uid = int(get_text(elem, 'id'))
        fname = get_text(elem, 'filename')
        length_multiplier = float(get_text(elem, 'length_multiplier', 1.0))
        out = cls(fname, universe_id=uid, length_multiplier=length_multiplier)
        name = get_text(elem, 'name')
        if name is not None:
            out.name = name
        auto_geom = get_text(elem, 'auto_geom_ids')
        out.auto_geom_ids = str(auto_geom).lower() in ('true', '1') if auto_geom is not None else False
        return out

    def _partial_deepcopy(self):
        clone = AetherMCUniverse(
            self.filename,
            name=self.name,
            auto_geom_ids=self.auto_geom_ids,
            length_multiplier=self.length_multiplier,
        )
        clone.volume = self.volume
        return clone

    def add_cell(self, cell):
        """Add a cell override to the AetherMC universe."""
        if not isinstance(cell, openmc.Cell):
            raise TypeError(
                f'Unable to add cell to AetherMCUniverse ID="{self._id}" '
                f'since "{cell}" is not a Cell'
            )
        if cell.id not in self._cells:
            self._cells[cell.id] = cell

    def remove_cell(self, cell):
        """Remove a cell override from the AetherMC universe."""
        if isinstance(cell, openmc.Cell):
            self._cells.pop(cell.id, None)
        else:
            self._cells.pop(cell, None)

