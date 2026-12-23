"""Custom skies: ready-made ones, and ones made from a player's own picture.

A sky is six square pictures. Roblox shows its own six files in games that do
not set a sky. Most games do set one, from uploaded images, so the pictures also
stand in for the sky images of games Fleasion knows (``game_skies.json``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..utils import log_buffer
from ..utils.paths import CONFIG_DIR

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from PIL import Image

FACES = ('bk', 'dn', 'ft', 'lf', 'rt', 'up')
FACE_SIZE = 1024
# Setting values: a preset's name, or a folder made from the player's picture
OWN_PREFIX = 'own-'

# Faces of the chosen skies, at a path that stays the same between runs
_SKIES_DIR = CONFIG_DIR / 'skies'
_JPEG_QUALITY = 92
# Faces for games that show one image on all four sides
_ONE_SIDE_FOLDER = 'one-side-1'
_ONE_SIDE_FACES = ('ft', 'up', 'dn')
# Part of the side, from its left edge, that blends into what follows its right edge
_BLEND = 0.4
# A panorama is twice as wide as it is high; allow for slightly cropped ones
_PANORAMA_RATIO = (1.8, 2.2)

# Skies that come with Fleasion, in the order they are shown
PRESETS = (
    'purple_galaxy',
    'blue_nebula',
    'red_nebula',
    'starry_night',
    'aurora',
    'vaporwave',
    'pink_clouds',
    'purple_sunset',
    'pastel_dusk',
    'golden_sunset',
    'moonlight',
    'blue_sky',
    'storm',
    'black',
)


def _bundled_dir() -> Path:
    frozen_root = getattr(sys, '_MEIPASS', None)
    if getattr(sys, 'frozen', False) and frozen_root:
        return Path(frozen_root) / 'fleasion' / 'modifications' / 'bundled' / 'skies'
    return Path(__file__).parent / 'bundled' / 'skies'


def preset_thumbnail(name: str) -> Path:
    """Return the picture that shows a preset in the list."""
    return _bundled_dir() / name / 'ft.jpg'


def face_directions(face: str, size: int) -> NDArray[np.float32]:
    """Return the direction each pixel of a face is seen in, as Roblox draws it.

    Measured in Roblox with labelled pictures: the top and bottom faces are
    turned a quarter, with their right edge towards the front.
    """
    steps = (np.arange(size, dtype=np.float32) + 0.5) / size * 2 - 1
    right, down = np.meshgrid(steps, steps)
    up = -down
    one = np.ones_like(right)
    axes = {
        'ft': (right, up, -one),
        'lf': (one, up, right),
        'bk': (-right, up, one),
        'rt': (-one, up, -right),
        'up': (up, one, -right),
        'dn': (-up, -one, -right),
    }[face]
    direction = np.stack(axes, axis=-1)
    return direction / np.linalg.norm(direction, axis=-1, keepdims=True)


def panorama_face(panorama: Image.Image, face: str, size: int = FACE_SIZE) -> Image.Image:
    """Cut one face out of a 360 degree picture, whose middle is the front."""
    from PIL import Image

    pixels = np.asarray(panorama.convert('RGB'), dtype=np.float32)
    height, width = pixels.shape[:2]
    direction = face_directions(face, size)
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    column = (np.arctan2(x, -z) / (2 * np.pi) + 0.5) * width - 0.5
    row = np.clip(np.arccos(np.clip(y, -1, 1)) / np.pi * height - 0.5, 0, height - 1)
    left, top = np.floor(column).astype(int), np.floor(row).astype(int)
    across, along = (column - left)[..., None], (row - top)[..., None]
    below = np.minimum(top + 1, height - 1)
    # Left and right edge of a panorama meet
    left, beside = left % width, (left + 1) % width
    upper = pixels[top, left] * (1 - across) + pixels[top, beside] * across
    lower = pixels[below, left] * (1 - across) + pixels[below, beside] * across
    mixed = upper * (1 - along) + lower * along
    return Image.fromarray(np.clip(mixed + 0.5, 0, 255).astype(np.uint8))


def is_panorama(size: tuple[int, int]) -> bool:
    """Return whether a picture of this size goes all the way round."""
    low, high = _PANORAMA_RATIO
    return low <= size[0] / max(size[1], 1) <= high


def import_picture(path: Path) -> str:
    """Make a sky from a picture and return its setting value.

    A 2:1 picture is wrapped around the player. Any other one is cropped to a
    square and shown on every side.

    Raises
    ------
    OSError
        The file is not a picture or cannot be read.
    """
    from PIL import Image, ImageOps

    data = path.read_bytes()
    name = OWN_PREFIX + hashlib.sha256(data).hexdigest()[:16]
    folder = _SKIES_DIR / name
    if _complete(folder):
        return name
    try:
        with Image.open(path) as opened:
            picture = opened.convert('RGB')
    except Image.DecompressionBombError as exc:
        raise OSError(str(exc)) from exc
    folder.mkdir(parents=True, exist_ok=True)
    wraps = is_panorama(picture.size)
    square = None if wraps else ImageOps.fit(picture, (FACE_SIZE, FACE_SIZE))
    for face in FACES:
        image = square if square is not None else panorama_face(picture, face)
        image.save(folder / f'{face}.jpg', quality=_JPEG_QUALITY, subsampling=0)
    return name


def own_skies() -> dict[str, Path]:
    """Return the skies made from the player's pictures, with one side of each."""
    folders = sorted(_SKIES_DIR.glob(f'{OWN_PREFIX}*'))
    return {folder.name: folder / 'ft.jpg' for folder in folders if _complete(folder)}


def is_sky_file(path: str) -> bool:
    """Return whether a file belongs to a sky chosen in the picker."""
    return bool(path) and Path(path).is_relative_to(_SKIES_DIR)


def _complete(folder: Path) -> bool:
    return all((folder / f'{face}.jpg').is_file() for face in FACES)


def sky_faces(name: str) -> dict[str, Path]:
    """Return the picture of each face of a sky, empty when it is gone or off."""
    if not name:
        return {}
    folder = _SKIES_DIR / name
    if name in PRESETS:
        source = _bundled_dir() / name
        try:
            folder.mkdir(parents=True, exist_ok=True)
            for face in FACES:
                bundled, copy = source / f'{face}.jpg', folder / f'{face}.jpg'
                # Copied out, as the unpacked app has a different path every run
                if not copy.is_file() or copy.stat().st_size != bundled.stat().st_size:
                    shutil.copyfile(bundled, copy)
        except OSError as exc:
            log_buffer.log('Modifications', f'Could not unpack the sky {name}: {exc}')
            return {}
    elif not name.startswith(OWN_PREFIX) or not _complete(folder):
        return {}
    return {face: folder / f'{face}.jpg' for face in FACES}


def _look_up(
    faces: dict[str, NDArray[np.float32]], direction: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Return the colours of a sky in the given directions."""
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    upright = (ay > ax) & (ay > az)
    along_x = ~upright & (ax > az)
    along_z = ~upright & ~along_x
    # Inverse of face_directions: where on the face, right and up in -1..1
    places = {
        'ft': (along_z & (z < 0), x, y, az),
        'bk': (along_z & (z >= 0), -x, y, az),
        'lf': (along_x & (x >= 0), z, y, ax),
        'rt': (along_x & (x < 0), -z, y, ax),
        'up': (upright & (y >= 0), -z, x, ay),
        'dn': (upright & (y < 0), -z, -x, ay),
    }
    colours = np.zeros(direction.shape, np.float32)
    for face, (chosen, right, up, depth) in places.items():
        if not chosen.any():
            continue
        pixels = faces[face]
        size = pixels.shape[0]
        column = np.clip((right[chosen] / depth[chosen] + 1) / 2 * size - 0.5, 0, size - 1)
        row = np.clip((1 - up[chosen] / depth[chosen]) / 2 * size - 0.5, 0, size - 1)
        left, top = column.astype(int), row.astype(int)
        beside, below = np.minimum(left + 1, size - 1), np.minimum(top + 1, size - 1)
        across, down = (column - left)[:, None], (row - top)[:, None]
        upper = pixels[top, left] * (1 - across) + pixels[top, beside] * across
        lower = pixels[below, left] * (1 - across) + pixels[below, beside] * across
        colours[chosen] = upper * (1 - down) + lower * down
    return colours


def _smooth(value: NDArray[np.floating]) -> NDArray[np.floating]:
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def _one_side_face(faces: dict[str, NDArray[np.float32]], face: str) -> Image.Image:
    """Draw a face of a sky whose four sides are all the same picture.

    Each side is the front, with its left edge blended into what follows the
    right one, so it joins up with itself. The top and bottom join those sides
    at their edges and are the normal ones further in.
    """
    from PIL import Image

    direction = face_directions(face, FACE_SIZE)
    x, y, z = direction[..., 0], direction[..., 1], direction[..., 2]
    # Turned by quarters to between -45 and 45 degrees from the front
    turn = np.arctan2(x, -z)
    turn = (turn + np.pi / 4) % (np.pi / 2) - np.pi / 4
    level = np.hypot(x, z)

    def seen(angle: NDArray[np.floating]) -> NDArray[np.float32]:
        turned = np.stack([np.sin(angle) * level, y, -np.cos(angle) * level], axis=-1)
        return _look_up(faces, turned.astype(np.float32))

    own = _smooth((turn + np.pi / 4) / (np.pi / 2 * _BLEND))[..., None]
    colours = seen(turn) * own + seen(turn + np.pi / 2) * (1 - own)
    if face != 'ft':
        edge = np.maximum(np.abs(x), np.abs(z)) / np.abs(y)
        near = _smooth((edge - 0.45) / 0.5)[..., None]
        colours = colours * near + _look_up(faces, direction) * (1 - near)
    return Image.fromarray(np.clip(colours + 0.5, 0, 255).astype(np.uint8))


def one_side_faces(name: str) -> dict[str, Path]:
    """Return the faces of a sky for games that show one image on all four sides."""
    from PIL import Image

    faces = sky_faces(name)
    if not faces or faces['ft'].read_bytes() == faces['bk'].read_bytes():
        # The sides are already the same
        return faces
    folder = _SKIES_DIR / name / _ONE_SIDE_FOLDER
    drawn = {face: folder / f'{face}.jpg' for face in _ONE_SIDE_FACES}
    if all(path.is_file() for path in drawn.values()):
        return faces | drawn
    try:
        pixels: dict[str, NDArray[np.float32]] = {}
        for face, path in faces.items():
            with Image.open(path) as picture:
                pixels[face] = np.asarray(picture.convert('RGB'), dtype=np.float32)
        folder.mkdir(parents=True, exist_ok=True)
        for face, path in drawn.items():
            handle, unfinished = tempfile.mkstemp(suffix='.tmp', dir=folder)
            with os.fdopen(handle, 'wb') as file:
                _one_side_face(pixels, face).save(
                    file, 'JPEG', quality=_JPEG_QUALITY, subsampling=0
                )
            Path(unfinished).replace(path)
    except OSError as exc:
        log_buffer.log('Modifications', f'Could not draw the sides of the sky {name}: {exc}')
        return faces
    return faces | drawn


@cache
def _game_skies() -> dict[str, Any]:
    try:
        text = (_bundled_dir() / 'game_skies.json').read_text(encoding='utf-8')
        return cast('dict[str, Any]', json.loads(text))
    except (OSError, ValueError) as exc:
        log_buffer.log('Modifications', f'Could not read the list of game skies: {exc}')
        return {'faces': {}, 'one_side': []}


def game_sky_images() -> dict[int, str]:
    """Return the sky images of known games, with the face each one is shown on."""
    return {asset: face for face, assets in _game_skies()['faces'].items() for asset in assets}


def game_sky_replacements(name: str) -> dict[int, str]:
    """Return which file replaces each known game's sky image for a chosen sky."""
    faces = sky_faces(name)
    if not faces:
        return {}
    one_side = one_side_faces(name)
    repeated = set(_game_skies()['one_side'])
    return {
        asset: str((one_side if asset in repeated else faces)[face])
        for asset, face in game_sky_images().items()
    }
