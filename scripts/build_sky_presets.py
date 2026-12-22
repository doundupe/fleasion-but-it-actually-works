"""Build the ready-made skies in ``modifications/bundled/skies``.

The photo skies are CC0 panoramas from https://polyhaven.com, passed as
``<folder>/<asset name>.png``. The others are drawn here. Run with
``uv run python scripts/build_sky_presets.py <folder>``.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from fleasion.modifications.sky import FACE_SIZE, FACES, face_directions, panorama_face

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    Array = NDArray[np.float32]

OUTPUT = Path(__file__).parents[1] / 'src/fleasion/modifications/bundled/skies'
PHOTOS = {
    'blue_sky': 'kloofendal_48d_partly_cloudy_puresky',
    'purple_sunset': 'belfast_sunset_puresky',
    'pastel_dusk': 'qwantani_dusk_2_puresky',
    'golden_sunset': 'industrial_sunset_puresky',
    'moonlight': 'qwantani_moonrise_puresky',
    'storm': 'overcast_soil_puresky',
}


def _lattice(cells: NDArray[np.int64], seed: int) -> Array:
    x, y, z = (cells[..., axis].astype(np.uint64) for axis in range(3))
    mixed = x * 73856093 ^ y * 19349663 ^ z * 83492791 ^ np.uint64(seed * 2654435761)
    mixed = (mixed ^ (mixed >> np.uint64(13))) * np.uint64(1274126177)
    return ((mixed ^ (mixed >> np.uint64(16))) & np.uint64(0xFFFF)).astype(np.float32) / 0xFFFF


_TABLE = 4096
_ORDER = np.random.default_rng(7).permutation(_TABLE).astype(np.int32)
_VALUES = np.random.default_rng(8).random(_TABLE, np.float32)


def noise(points: Array, seed: int) -> Array:
    """Smooth 3D noise in 0..1; it has no seams between the faces."""
    points = points.astype(np.float32) + 512
    cells = np.floor(points).astype(np.int32)
    part = points - cells
    part = part * part * part * (part * (part * 6 - 15) + 10)
    wrap = _TABLE - 1
    planes = []
    for x in range(2):
        first = _ORDER[(cells[..., 0] + x + seed * 131) & wrap]
        rows = []
        for y in range(2):
            second = _ORDER[(first + cells[..., 1] + y) & wrap] + cells[..., 2]
            near, far = _VALUES[_ORDER[second & wrap]], _VALUES[_ORDER[(second + 1) & wrap]]
            rows.append(near + (far - near) * part[..., 2])
        planes.append(rows[0] + (rows[1] - rows[0]) * part[..., 1])
    return planes[0] + (planes[1] - planes[0]) * part[..., 0]


def clouds(points: Array, seed: int, octaves: int = 7) -> Array:
    total = np.zeros(points.shape[:-1], np.float32)
    size = 0.0
    for octave in range(octaves):
        total += noise(points * 2**octave, seed + octave) * 0.55**octave
        size += 0.55**octave
    return total / size


def ramp(value: Array, low: float, high: float) -> Array:
    part = np.clip((value - low) / (high - low), 0, 1)
    return part * part * (3 - 2 * part)


def mix(value: Array, *stops: tuple[float, tuple[int, int, int]]) -> Array:
    at = [stop for stop, _ in stops]
    return np.stack(
        [np.interp(value, at, [colour[i] for _, colour in stops]) for i in range(3)], axis=-1
    ).astype(np.float32)


def stars(points: Array, seed: int, amount: float) -> Array:
    """Round stars of different sizes and slightly different colours."""
    total = np.zeros((*points.shape[:-1], 3), np.float32)
    for layer, (scale, share, radius, light) in enumerate(
        ((150, 0.06, 0.24, 170), (90, 0.035, 0.19, 300), (45, 0.022, 0.13, 520))
    ):
        spot = points * scale + 512
        cells = np.floor(spot).astype(np.int64)
        chosen = _lattice(cells, seed + 40 + layer) < share * amount
        middle = np.stack([_lattice(cells, seed + 50 + layer * 5 + i) for i in range(3)], axis=-1)
        distance = np.linalg.norm(spot - cells - (0.3 + 0.4 * middle), axis=-1)
        glow = np.exp(-((distance / radius) ** 2)) * chosen * light
        warmth = _lattice(cells, seed + 70 + layer)
        total += (
            glow[..., None]
            * mix(warmth, (0, (1, 1, 1)), (1, (1, 1, 1)))
            * np.stack(
                [0.8 + 0.2 * warmth, np.full_like(warmth, 0.88), 1.0 - 0.25 * warmth], axis=-1
            )
        )
    return total


def nebula(
    seed: int, deep: tuple[int, int, int], gas: tuple[int, int, int], core: tuple[int, int, int]
) -> Callable[[Array], Array]:
    def draw(points: Array) -> Array:
        bend = np.stack([clouds(points * 1.5, seed + 100 + i * 10, 4) for i in range(3)], axis=-1)
        warped = points * 1.7 + (bend - 0.5) * 2.6
        density = clouds(warped, seed)
        tilt = np.array([0.45, 0.75, 0.48], np.float32)
        band = np.exp(-((((points @ tilt) + (bend[..., 0] - 0.5) * 0.9) / 0.42) ** 2))
        gas_light = ramp(density, 0.34, 0.80) * (0.34 + 0.72 * band)
        dust = ramp(clouds(warped * 2.1, seed + 30), 0.45, 0.68) * band
        light = np.clip(gas_light * (1 - 0.62 * dust), 0, 1)
        colour = mix(light, (0, deep), (0.5, gas), (1.05, core))
        return colour + stars(points, seed, 1.0) * (1 - 0.55 * dust)[..., None]

    return draw


def starry_night(points: Array) -> Array:
    height = points[..., 1]
    sky = mix(height, (-0.1, (24, 34, 62)), (0.12, (16, 24, 50)), (0.7, (5, 8, 22)))
    tilt = np.array([0.62, 0.35, 0.70], np.float32)
    band = np.exp(-((((points @ tilt) + clouds(points * 2, 5, 4) * 0.4 - 0.2) / 0.22) ** 2))
    dust = ramp(clouds(points * 5, 9), 0.42, 0.66)
    milky = (band * (1 - 0.75 * dust))[..., None] * np.array([88, 84, 110], np.float32)
    return sky + milky + stars(points, 3, 1.5)


def aurora(points: Array) -> Array:
    height = points[..., 1]
    sky = mix(height, (-0.1, (10, 30, 44)), (0.3, (7, 16, 36)), (0.9, (4, 6, 20)))
    around = (
        points[..., [0, 2]]
        / np.maximum(np.linalg.norm(points[..., [0, 2]], axis=-1), 0.02)[..., None]
    )
    light = sky + stars(points, 21, 0.9)
    for layer, (base, tall, colour) in enumerate(
        ((0.10, 0.42, (40, 235, 140)), (0.24, 0.5, (50, 190, 200)), (0.4, 0.45, (150, 70, 220)))
    ):
        flat = np.stack([around[..., 0], np.zeros_like(height), around[..., 1]], axis=-1)
        low = base + (clouds(flat * 1.6, 60 + layer * 9, 4) - 0.5) * 0.7
        rays = 0.45 + 0.75 * clouds(flat * 11, 80 + layer * 9, 3)
        shown = ramp(clouds(flat * 1.3, 95 + layer * 9, 3), 0.36, 0.62)
        over = height - low
        curtain = np.where(over < 0, np.exp(-((over / 0.035) ** 2)), np.exp(-over / tall * 3.2))
        fade = ramp(1 - height, 0.02, 0.35)
        strength = curtain * rays * shown * fade * 0.85
        light = light + strength[..., None] * np.array(colour, np.float32)
    return light


def vaporwave(points: Array) -> Array:
    height = points[..., 1]
    sky = mix(
        height,
        (-0.5, (42, 10, 74)),
        (-0.02, (255, 120, 150)),
        (0.10, (255, 106, 176)),
        (0.32, (176, 60, 200)),
        (0.62, (72, 34, 150)),
        (1.0, (24, 14, 80)),
    )
    sky = sky + stars(points, 33, 0.8) * ramp(height, 0.25, 0.7)[..., None]
    middle = np.array([0, 0.22, -1], np.float32)
    middle /= np.linalg.norm(middle)
    angle = np.arccos(np.clip(points @ middle, -1, 1))
    rows = (height - 0.05) / 0.34
    cut = (np.sin(rows * 42) > 0.25 + 1.3 * rows) & (rows < 0.55)
    sun = (1 - ramp(angle, 0.262, 0.266)) * ~cut
    colour = mix(rows, (0, (255, 60, 150)), (0.5, (255, 130, 110)), (1, (255, 225, 110)))
    glow = np.exp(-((angle / 0.5) ** 2))[..., None] * np.array([70, 26, 40], np.float32)
    return (sky + glow) * (1 - sun)[..., None] + colour * sun[..., None]


def pink_clouds(points: Array) -> Array:
    height = points[..., 1]
    sky = mix(
        height, (-0.3, (255, 190, 200)), (0.05, (255, 176, 204)), (0.45, (214, 140, 214)),
        (1.0, (140, 122, 216)),
    )  # fmt: skip
    # Flattened towards the horizon, like a real layer of clouds
    plane = points / np.maximum(np.abs(height), 0.0)[..., None].clip(0.2)
    spot = np.stack([plane[..., 0], height * 1.5, plane[..., 2]], axis=-1) * 1.1
    puffs = clouds(spot + 7, 44, 8)
    cover = ramp(puffs, 0.46, 0.66)
    lit = ramp(clouds(spot * 1.0 + np.array([0.12, 0.2, -0.1], np.float32) + 7, 44, 8), 0.4, 0.72)
    colour = mix(lit, (0, (255, 244, 240)), (0.5, (255, 206, 218)), (1, (222, 146, 196)))
    near = ramp(height, 0.1, 0.32)
    cover = (cover * near)[..., None] * 0.92
    return sky * (1 - cover) + colour * cover


def black(points: Array) -> Array:
    return np.zeros((*points.shape[:-1], 3), np.float32)


DRAWN = {
    'purple_galaxy': nebula(11, (10, 5, 26), (112, 38, 168), (255, 186, 236)),
    'blue_nebula': nebula(27, (3, 8, 26), (22, 86, 176), (170, 236, 255)),
    'red_nebula': nebula(39, (18, 3, 8), (158, 24, 34), (255, 188, 130)),
    'starry_night': starry_night,
    'aurora': aurora,
    'vaporwave': vaporwave,
    'pink_clouds': pink_clouds,
    'black': black,
}


def build_face(folder: Path, name: str, face: str) -> None:
    if name in PHOTOS:
        with Image.open(folder / f'{PHOTOS[name]}.png') as photo:
            image = panorama_face(photo, face)
    else:
        drawn = DRAWN[name](face_directions(face, FACE_SIZE))
        if name != 'black':
            # Hides the steps a slow gradient has in 8 bits
            drawn = drawn + np.random.default_rng(FACES.index(face)).random(drawn.shape) - 0.5
        image = Image.fromarray(np.clip(drawn + 0.5, 0, 255).astype(np.uint8))
    (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT / name / f'{face}.jpg', quality=88, optimize=True)


def main() -> None:
    folder = Path(sys.argv[1])
    names = sys.argv[2:] or [*DRAWN, *PHOTOS]
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(build_face, folder, name, face) for name in names for face in FACES]
        for job in jobs:
            job.result()


if __name__ == '__main__':
    main()
