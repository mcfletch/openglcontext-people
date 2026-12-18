"""Garments and hair from the MakeHuman asset pack, fitted to any shaped body.

A ``.mhclo`` file binds each vertex of a garment mesh to three vertices of the
base mesh with weights, plus an offset. Fitting a garment to a body is a gather
and a weighted sum over that body's positions, so a tunic follows every slider
with no work of its own. The offset is scaled per axis by how far two named
base-mesh vertices are apart on this body, against the distance the garment
was authored for (the ``x_scale``, ``y_scale`` and ``z_scale`` lines).
``delete_verts`` lists the body vertices a garment hides.

The files are CC0 (their headers say so). Units are MakeHuman's decimetres in
the files and metres in the results.
"""

from __future__ import annotations

import io
import logging
import posixpath
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .bodyshape import METRES_PER_UNIT, BaseMesh, GroupMesh
from .paths import cache_directory

__all__ = ['LicenceError', 'licence_of', 'AssetPack', 'Garment', 'SLOTS', 'catalogue', 'default_pack']


#: Slot name -> (pack folder prefix, the names it offers). The names are folders of the pack.
SLOTS: dict[str, tuple[str, list[str]]] = {
    'hair': (
        'hair',
        [
            'afro01',
            'bob01',
            'bob02',
            'braid01',
            'long01',
            'ponytail01',
            'short01',
            'short02',
            'short03',
            'short04',
        ],
    ),
    'top': (
        'clothes',
        [
            'punkduck_lace_up_blouse',
            'elvs_ruffle_sleeve_peasant_blouse_1',
            'rehmanpolanski_viking_tunic',
            'toigo_fisherman_sweater',
        ],
    ),
    'bottom': (
        'clothes',
        [
            'elvs_male_trouser',
            'mindfront_male_trousers_1',
            'rehmanpolanski_viking_pants',
            'toigo_wool_pants',
            'toigo_harem_pants',
            'toigo_long_full_skirt',
            'toigo_tiered_skirt',
            'toigo_skirt_with_lace_ruffle',
        ],
    ),
    'outfit': (
        'clothes',
        [
            'punkduck_medieval_dress',
            'donitz_monk_robe',
            'toigo_shift_dress',
            'toigo_camisole_dress_with_full_skirt',
            'toigo_bodice_dress_with_lace_ruffle_skirt',
            'toigo_keyhole_neck_dress',
            'female_casualsuit01',
            'female_casualsuit02',
            'female_elegantsuit01',
            'female_sportsuit01',
            'male_casualsuit01',
            'male_casualsuit02',
            'male_casualsuit03',
            'male_casualsuit04',
            'male_casualsuit05',
            'male_casualsuit06',
            'male_elegantsuit01',
            'male_worksuit01',
        ],
    ),
    'over': ('clothes', ['punkduck_winter_coat']),
    'shoes': (
        'clothes',
        [
            'rehmanpolanski_viking_boots',
            'shoes01',
            'shoes02',
            'shoes03',
            'shoes04',
            'shoes05',
            'shoes06',
            'culturalibre_hero_boots_1',
            'culturalibre_hero_boots_2',
            'culturalibre_hero_boots_3',
            'culturalibre_hero_boots_4',
            'culturalibre_hero_boots_5',
            'culturalibre_heroine_boots_1',
            'culturalibre_heroine_boots_2',
            'culturalibre_heroine_boots_3',
            'culturalibre_heroine_boots_4',
            'culturalibre_male_boots',
            'punkduck_medieval_boots',
            'punkduck_riding_boots',
            'madmanny_tight_leather_boots',
            'punkduck_female_knee_boots',
            'punkduck_female_half-boots',
            'cortu_floppy_overknee_shoes',
            'toigo_ankle_boots_female',
            'toigo_ankle_boots_male',
            'toigo_stiletto_booties',
        ],
    ),
    'hat': (
        'clothes',
        [
            'elvs_dirty_lil_maid_bonnet',
            'elvs_slouchy_beanie1',
            'elvs_charity_veil1',
            'mindfront_knitted_hat_01',
            'donitz_monk_robe_hood',
            'donitz_monk_robe_hood_down',
            'donitz_monk_robe_hood_off',
            'aethelraed_unraed_cloche_hat',
            'fedora01',
            'fedora_cocked',
        ],
    ),
}


PACK_NAME = 'makehuman_system_assets_cc0.zip'
#: Folders of the pack for slots that are not in ``SLOTS``: the eyes, whose names are their iris colours.
FOLDERS = {'eyes': 'eyes'}
#: The iris colours the pack has materials for.
EYE_COLOURS = ('blue', 'bluegreen', 'brown', 'brownlight', 'deepblue', 'green', 'grey', 'ice', 'lightblue')
#: How far hair is lifted off the scalp, in metres.
HAIR_LIFT = 0.003


def default_pack() -> Path:
    """The MakeHuman system-assets archive: in the user's cache directory, else in a workspace checkout.

    A development checkout keeps its archives in ``blender-asset-packs/`` beside the project.
    The path is returned whether or not it exists; ``AssetPack.available`` says.
    """
    cached = cache_directory() / PACK_NAME
    workspace = Path(__file__).resolve().parents[3] / 'blender-asset-packs' / PACK_NAME
    return cached if cached.exists() or not workspace.exists() else workspace


#: Further archives of the MakeHuman asset packs the catalogue draws on, read after the system assets.
EXTRA_PACKS = (
    'shoes01_cc0.zip',
    'shoes03_ccby.zip',
    'suits02_cc0.zip',
    'dress01_cc0.zip',
    'skirts01_cc0.zip',
    'pants01_cc0.zip',
    'shirts02_ccby.zip',
    'hats02_cc0.zip',
    'hats04_cc-by.zip',
    'shirts01_cc0.zip',
    'hats01_cc0.zip',
    'shirts03_ccby.zip',
    'dress02_cc-by.zip',
    'dress03_cc-by.zip',
    'hats03_cc-by.zip',
    'pants02_ccby.zip',
)


def default_extras() -> list[Path]:
    """The archives of ``EXTRA_PACKS`` that exist, in the user's cache directory or the workspace."""
    found = []
    for name in EXTRA_PACKS:
        for folder in (cache_directory(), Path(__file__).resolve().parents[3] / 'blender-asset-packs'):
            if (folder / name).exists():
                found.append(folder / name)
                break
    return found


def catalogue(pack: AssetPack | None = None) -> dict[str, list[str]]:
    """Slot -> option values, ``none`` first, of the garments the archives hold."""
    pack = pack or AssetPack()
    return {
        slot: ['none'] + [name for name in names if pack.has('%s/%s/%s.mhclo' % (prefix, name, name))]
        for slot, (prefix, names) in SLOTS.items()
    }


class AssetPack:
    """Reads members of the system-assets archive and of any further asset-pack archives."""

    def __init__(self, path: Path | None = None, extras: list[Path] | None = None) -> None:
        self.path = Path(path) if path else default_pack()
        self.extras = list(extras) if extras is not None else (default_extras() if path is None else [])
        self._archives: dict[Path, zipfile.ZipFile] = {}
        self._where: dict[str, Path] | None = None

    @property
    def available(self) -> bool:
        return self.path.exists()

    def _locate(self, member: str) -> Path:
        """The archive that holds ``member``; the first of the archives that has it."""
        if self._where is None:
            self._where = {}
            for path in [self.path, *self.extras]:
                if not path.exists():
                    continue
                archive = self._archives.setdefault(path, zipfile.ZipFile(path))
                for name in archive.namelist():
                    self._where.setdefault(name, path)
        try:
            return self._where[member]
        except KeyError:
            raise KeyError('There is no item named %r in the asset archives' % member) from None

    def has(self, member: str) -> bool:
        """Whether any archive holds ``member``."""
        try:
            self._locate(member)
        except KeyError:
            return False
        return True

    def read(self, member: str) -> bytes:
        return self._archives[self._locate(member)].read(member)

    def image(self, member: str, size: int | None = None) -> Image.Image:
        picture: Image.Image = Image.open(io.BytesIO(self.read(member)))
        picture = picture.convert('RGBA')
        if size and max(picture.size) > size:
            picture = picture.resize((size, size), Image.Resampling.LANCZOS)
        return picture


def _ranges(lines: list[str]) -> np.ndarray:
    """A ``delete_verts`` section: numbers and ``a - b`` ranges, as a sorted array of vertex numbers."""
    out: list[int] = []
    for line in lines:
        tokens = line.split()
        i = 0
        while i < len(tokens):
            if i + 2 < len(tokens) and tokens[i + 1] == '-':
                out.extend(range(int(tokens[i]), int(tokens[i + 2]) + 1))
                i += 3
            else:
                out.append(int(tokens[i]))
                i += 1
    return np.asarray(sorted(set(out)), dtype=np.int64)


log = logging.getLogger(__name__)


class LicenceError(ValueError):
    """A garment's own header names a licence this package does not accept."""


_LICENCE = re.compile(
    r'\b(CC[-_ ]?0|CC[-_ ]?BY(?:[-_ ]?SA)?|AGPL ?3?|LGPL ?3?|GPL ?3?)(?![A-Za-z0-9])', re.IGNORECASE
)

#: What a garment may be licensed under: public domain, or credit to the author.
ACCEPTED = ('cc0', 'cc-by')


def _canonical(name: str) -> str:
    """A licence name as ``cc0``, ``cc-by``, ``agpl3``: lower case, no stray spaces, ``CC-0`` as ``cc0``."""
    name = name.lower()
    if name.startswith('cc'):
        name = name.replace(' ', '-').replace('_', '-')
        name = re.sub(r'^cc-?by', 'cc-by', name).replace('by-sa', 'by-sa').replace('bysa', 'by-sa')
        return 'cc0' if name in ('cc0', 'cc-0') else name
    return name.replace(' ', '')


def licence_of(lines: list[str]) -> str:
    """The licence a ``.mhclo`` file declares (``cc0``, ``cc-by``, ``agpl3``), or ``unknown``.

    A ``license`` line says it, as a keyword or in the header comments; failing that, the first
    licence named in the header comments. The version of a Creative Commons licence is not part of
    the answer.
    """
    for line in lines:
        words = line.lstrip('# ').split(None, 1)
        found = _LICENCE.search(words[1]) if len(words) == 2 and words[0] == 'license' else None
        if found:
            return _canonical(found.group(1))
    for line in lines:
        found = _LICENCE.search(line) if line.startswith('#') else None
        if found:
            return _canonical(found.group(1))
    return 'unknown'


@dataclass
class Garment:
    """One piece of clothing or hair: its binding to the base mesh, its faces and its picture."""

    name: str
    slot: str
    #: (G, 3) base-mesh vertices each garment vertex is bound to, and their weights.
    anchors: np.ndarray
    weights: np.ndarray
    #: (G, 3) offsets in decimetres.
    offsets: np.ndarray
    #: Per axis, the two base vertices and the reference distance in decimetres.
    #: A garment without a scale line for an axis is not scaled along it: ``None``.
    scales: list[tuple[int, int, float] | None]
    deleted: np.ndarray
    mesh: GroupMesh
    texture: Image.Image | None = None
    transparent: bool = False
    shininess: float = 0.4
    author: str = ''
    #: The base colour when there is no picture: the material's ``diffuseColor``.
    colour: tuple[float, float, float] = (1.0, 1.0, 1.0)
    #: ``cc0`` or ``cc-by``; ``load`` refuses any other.
    licence: str = 'unknown'
    #: The pack garment this one is, or was made from; what a credit line names.
    source: str = ''
    #: A height on the neutral body above which no body triangle is hidden: the lowest point of a
    #: cut garment's rim, so that the skin shows right up to it.
    ceiling: float | None = None
    #: Drawn with the skin picture rather than one of its own: the body and the eyes.
    skin: bool = False
    #: False for made geometry (laces) that a level of detail keeps or drops but does not decimate.
    reducible: bool = True
    #: Metres the garment is moved out along the body's normal, so a surface laid on the skin (hair) does not
    #: fight it for the pixels.
    lift: float = 0.0
    #: The key of ``materials.FABRICS`` this garment's picture is woven as, or empty for the pack's own picture.
    fabric: str = ''
    #: Drawn from both sides: a panel of cloth (an apron) that has one surface and is seen from behind.
    double_sided: bool = False
    #: The tangent-space normal picture drawn with ``texture``, or ``None``: relief a surface is too coarse to hold.
    normal: Image.Image | None = None

    # -- reading -------------------------------------------------------------
    @classmethod
    def load(
        cls,
        pack: AssetPack,
        slot: str,
        name: str,
        texture_size: int = 1024,
        allowed: tuple[str, ...] = ACCEPTED,
        material_file: str | None = None,
    ) -> Garment:
        """Read a garment, refusing one whose own header names a licence not in ``allowed``.

        The licence is read from the file, not from the pack's page: a pack listed as CC0 or CC-BY
        can hold files that say AGPL3, and those are refused with ``LicenceError``. ``material_file`` names
        another material in the archive than the garment's own: the eyes take one per iris colour.
        """
        folder = '%s/%s' % (SLOTS[slot][0] if slot in SLOTS else FOLDERS[slot], name)
        lines = pack.read('%s/%s.mhclo' % (folder, name)).decode('utf-8').splitlines()
        licence = licence_of(lines)
        if licence not in allowed:
            raise LicenceError(
                '%s declares licence %r; this load allows %s' % (name, licence, ', '.join(allowed))
            )
        author = next(
            (
                line.lstrip('# ')[len('author ') :]
                for line in lines
                if line.lstrip('# ').startswith('author ')
            ),
            '',
        )
        scales: dict[str, tuple[int, int, float]] = {}
        obj_file = ''
        material = ''
        binding: list[list[float]] = []
        deleted: list[str] = []
        section = ''
        for line in lines:
            tokens = line.split()
            if not tokens or line.startswith('#'):
                continue
            key = tokens[0]
            if key.lstrip('-').isdigit():
                # A row of the current section: a binding, or vertex numbers to delete.
                if section == 'verts':
                    binding.append([float(token) for token in tokens])
                elif section == 'delete':
                    deleted.append(line)
            elif key in ('x_scale', 'y_scale', 'z_scale'):
                scales[key[0]] = (int(tokens[1]), int(tokens[2]), float(tokens[3]))
            elif key == 'obj_file':
                obj_file = tokens[1]
            elif key == 'material':
                material = tokens[1]
            elif key == 'verts':
                section = 'verts'
            elif key == 'delete_verts':
                section = 'delete'
        # A row binds a vertex to three base vertices with weights and an offset, or to one vertex alone.
        anchors = np.asarray(
            [[int(row[0])] * 3 if len(row) == 1 else row[0:3] for row in binding], dtype=np.int64
        )
        weights = np.asarray(
            [[1.0, 0.0, 0.0] if len(row) == 1 else row[3:6] for row in binding], dtype=np.float64
        )
        offsets = np.asarray([[0.0] * 3 if len(row) == 1 else row[6:9] for row in binding], dtype=np.float64)
        obj = pack.read('%s/%s' % (folder, obj_file)).decode('utf-8').splitlines()
        uvs = np.asarray(
            [[float(v) for v in line.split()[1:3]] for line in obj if line.startswith('vt ')],
            dtype=np.float32,
        )
        polygons = []
        for line in obj:
            if line.startswith('f '):
                polygons.append(
                    [
                        (int(token.split('/')[0]) - 1, int(token.split('/')[1]) - 1)
                        for token in line.split()[1:]
                    ]
                )
        mesh = BaseMesh._group(name, polygons, uvs)
        texture = None
        transparent = False
        shininess = 0.4
        colour = (1.0, 1.0, 1.0)
        if material_file or material:
            material_path = material_file or posixpath.normpath(posixpath.join(folder, material))
            for line in pack.read(material_path).decode('utf-8').splitlines():
                tokens = line.split()
                if len(tokens) >= 2 and tokens[0] == 'diffuseTexture':
                    member = posixpath.join(posixpath.dirname(material_path), tokens[1])
                    if pack.has(member):
                        try:
                            texture = pack.image(member, texture_size)
                        except OSError:
                            log.warning('%s: the texture %s cannot be read', name, tokens[1])
                    else:
                        log.warning(
                            '%s names the texture %s, which its archive does not hold', name, tokens[1]
                        )
                elif len(tokens) >= 4 and tokens[0] == 'diffuseColor':
                    colour = (float(tokens[1]), float(tokens[2]), float(tokens[3]))
                elif len(tokens) >= 2 and tokens[0] == 'transparent':
                    transparent = tokens[1].lower() == 'true'
                elif len(tokens) >= 2 and tokens[0] == 'shininess':
                    shininess = float(tokens[1])
        return cls(
            name,
            slot,
            anchors,
            weights,
            offsets,
            [scales.get('x'), scales.get('y'), scales.get('z')],
            _ranges(deleted),
            mesh,
            texture,
            transparent,
            shininess,
            author,
            colour if texture is None else (1.0, 1.0, 1.0),
            licence,
            name,
            lift=HAIR_LIFT if slot == 'hair' else 0.0,
        )

    @property
    def credit(self) -> str:
        """The credit line this garment's licence asks for, or an empty string when it asks for none."""
        if self.licence != 'cc-by':
            return ''
        return '%s by %s (CC BY)' % (self.source or self.name, self.author or 'an unnamed author')

    # -- fitting -------------------------------------------------------------
    def scale_factors(self, positions: np.ndarray) -> np.ndarray:
        """Per axis, how far apart the garment's two reference vertices are on this body against the
        distance it was authored for."""
        factor = np.empty(3)
        for axis, spec in enumerate(self.scales):
            if spec is None:
                factor[axis] = 1.0
                continue
            a, b, reference = spec
            factor[axis] = abs(positions[a, axis] - positions[b, axis]) / (reference * METRES_PER_UNIT)
        return factor

    def fit(self, positions: np.ndarray) -> np.ndarray:
        """The garment's vertices, in metres, on a body whose base-mesh positions (metres) are given."""
        bound = (positions[self.anchors] * self.weights[:, :, None]).sum(axis=1)
        return bound + self.offsets * METRES_PER_UNIT * self.scale_factors(positions)

    def hidden_body_triangles(self, body: GroupMesh, neutral: np.ndarray | None = None) -> np.ndarray:
        """A mask over the body's triangles: True where a deleted vertex is a corner.

        With a ``ceiling`` and the neutral body's positions, a triangle that reaches above the
        ceiling stays, so no gap is left over the rim of a garment.
        """
        gone = np.zeros(int(body.base_triangles.max()) + 1, dtype=bool)
        gone[self.deleted[self.deleted < len(gone)]] = True
        hidden = gone[body.base_triangles].any(axis=1)
        if self.ceiling is not None and neutral is not None:
            hidden &= neutral[body.base_triangles][:, :, 1].max(axis=1) <= self.ceiling
        return hidden

    def influences(self, base_weights: np.ndarray, count: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Skin weights for the garment's vertices, the bound base vertices' weights blended.

        ``base_weights`` is (base vertices, bones). Returns (bone indices, weights), each
        (G, count), the strongest influences renormalised.
        """
        blended = (base_weights[self.anchors] * self.weights[:, :, None]).sum(axis=1)
        order = np.argsort(-blended, axis=1)[:, :count]
        strongest = np.take_along_axis(blended, order, axis=1)
        strongest /= np.maximum(strongest.sum(axis=1, keepdims=True), 1e-9)
        return order.astype(np.int64), strongest.astype(np.float32)
