"""Custom skies: ready-made ones, and ones made from a player's own picture.

A sky is six square pictures. Roblox shows its own six files in games that do
not set a sky. Most games do set one, from uploaded images, so the pictures also
stand in for the sky images of games Fleasion knows (``game_skies.json``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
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


@cache
def game_sky_images() -> dict[int, str]:
    """Return the sky images of known games, with the face each one is shown on."""
    try:
        text = (_bundled_dir() / 'game_skies.json').read_text(encoding='utf-8')
        loaded = cast('dict[str, Any]', json.loads(text))
        return {int(asset): face for face in FACES for asset in loaded['faces'][face]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log_buffer.log('Modifications', f'Could not read the list of game skies: {exc}')
        return {}


def game_sky_replacements(name: str) -> dict[int, str]:
    """Return which file replaces each known game's sky image for a chosen sky."""
    faces = sky_faces(name)
    return {asset: str(faces[face]) for asset, face in game_sky_images().items()} if faces else {}
