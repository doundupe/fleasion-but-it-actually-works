"""Custom skies: the pictures, the picker, and the skies games set themselves."""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

from fleasion.cache.cache_applier import CacheApplier
from fleasion.cache.cache_service import CacheReplacementService
from fleasion.gui.modifications_tab import SKYBOX_FACES, ModificationsTab
from fleasion.gui.sky_picker import preset_labels
from fleasion.modifications import sky

if TYPE_CHECKING:
    from pathlib import Path

SIZE = 64
GAME_SKY_BACK = 151165214


class _Config:
    def __init__(self) -> None:
        self.custom_sky = ''
        self.custom_sky_in_games = True
        self.proxy_features_enabled = True
        self.uses_cache_injection = True
        self.rules: tuple = ({}, set(), {}, {})

    def get_all_replacements(self):
        return self.rules


class _Manager(QObject):
    entry_status_changed = pyqtSignal(str, str, str)
    apply_finished = pyqtSignal(str)
    restore_finished = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[dict] = []
        self.roblox_dirs: list = []
        self.fast_flags_enabled = False
        self.fast_flags: dict = {}
        self.framerate_cap = 0
        self.pending_modifications_queue = None

    def add_entry(self, entry: dict) -> str:
        entry = {**entry, 'id': entry['target_path']}
        self.entries = [e for e in self.entries if e['id'] != entry['id']] + [entry]
        return entry['id']

    def update_entry(self, entry_id: str, **changes) -> bool:
        next(e for e in self.entries if e['id'] == entry_id).update(changes)
        return True

    def clear_entry(self, entry_id: str) -> bool:
        self.entries = [e for e in self.entries if e['id'] != entry_id]
        return True

    def sources(self) -> dict[str, str]:
        return {e['target_path'][-6:-4]: e['source_value'] for e in self.entries}


@pytest.fixture(autouse=True)
def _own_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sky, '_SKIES_DIR', tmp_path / 'skies')


def _jobs(config: _Config) -> list[tuple]:
    applier = CacheApplier.__new__(CacheApplier)
    applier.config_manager = config  # type: ignore[assignment]
    result = applier._concrete_jobs()
    return result[0] if isinstance(result, tuple) else result


@pytest.mark.parametrize('preset', sky.PRESETS)
def test_every_preset_is_complete(preset: str) -> None:
    faces = sky.sky_faces(preset)

    assert set(faces) == set(sky.FACES)
    assert preset_labels()[preset]
    for path in faces.values():
        with Image.open(path) as image:
            assert image.size == (sky.FACE_SIZE, sky.FACE_SIZE)


def test_presets_have_no_visible_seams() -> None:
    # Right edge of each side meets the left edge of the next one
    for preset in sky.PRESETS:
        faces = sky.sky_faces(preset)
        pixels = {f: np.asarray(Image.open(p), dtype=float) for f, p in faces.items()}
        for left, right in (('ft', 'lf'), ('lf', 'bk'), ('bk', 'rt'), ('rt', 'ft')):
            gap = np.abs(pixels[left][:, -1] - pixels[right][:, 0]).mean()
            assert gap < 12, (preset, left, right)
        # Top of the front meets the right edge of the upper face
        gap = np.abs(pixels['ft'][0] - pixels['up'][:, -1]).mean()
        assert min(gap, np.abs(pixels['ft'][0] - pixels['up'][::-1, -1]).mean()) < 12, preset


def test_panorama_faces_look_the_right_way() -> None:
    # Red shows where a pixel is left to right, green where it is top to bottom
    across, down = np.meshgrid(np.linspace(0, 255, 512), np.linspace(0, 255, 256))
    picture = Image.fromarray(np.stack([across, down, across * 0], -1).astype(np.uint8))

    def middle(face: str) -> tuple[int, int]:
        red, green, _ = sky.panorama_face(picture, face, SIZE).getpixel((SIZE // 2, SIZE // 2))
        return red, green

    assert middle('ft') == pytest.approx((128, 128), abs=4)
    assert middle('lf') == pytest.approx((191, 128), abs=4)
    assert middle('rt') == pytest.approx((64, 128), abs=4)
    assert middle('up')[1] < 6
    assert middle('dn')[1] > 249


def test_own_square_picture_is_on_every_side(tmp_path: Path) -> None:
    source = tmp_path / 'mine.png'
    Image.new('RGBA', (300, 400), (200, 20, 20, 255)).save(source)

    name = sky.import_picture(source)

    assert name in sky.own_skies()
    for path in sky.sky_faces(name).values():
        with Image.open(path) as image:
            assert image.getpixel((5, 5)) == pytest.approx((200, 20, 20), abs=3)


def test_file_that_is_no_picture_is_refused(tmp_path: Path) -> None:
    source = tmp_path / 'mine.png'
    source.write_bytes(b'not a picture')

    with pytest.raises(OSError):
        sky.import_picture(source)
    assert sky.own_skies() == {}


@pytest.mark.parametrize('name', ['', 'gone', 'own-gone', '../black', 'own-../../x'])
def test_unknown_sky_changes_nothing(name: str) -> None:
    assert sky.sky_faces(name) == {}
    assert sky.game_sky_replacements(name) == {}


def test_game_skies_get_the_matching_side() -> None:
    config = _Config()
    config.custom_sky = 'aurora'

    jobs = {asset: (mode, value) for asset, mode, value in _jobs(config)}

    assert len(jobs) == len(sky.game_sky_images()) == 78
    assert jobs[GAME_SKY_BACK] == ('sky', str(sky.sky_faces('aurora')['bk']))


@pytest.mark.parametrize('name', ['aurora', 'vaporwave', 'blue_sky', 'red_nebula'])
def test_one_picture_on_all_sides_joins_up(name: str) -> None:
    faces = sky.one_side_faces(name)
    front, up, down = (
        np.asarray(Image.open(faces[face]), dtype=float) for face in ('ft', 'up', 'dn')
    )

    # Each edge of the top and bottom, in the order the side runs
    joins = {
        'side': (front[:, -1], front[:, 0]),
        'up front': (front[0], up[::-1, -1]),
        'up left': (front[0], up[0, ::-1]),
        'up back': (front[0], up[:, 0]),
        'up right': (front[0], up[-1]),
        'down front': (front[-1], down[:, -1]),
        'down left': (front[-1], down[-1, ::-1]),
        'down back': (front[-1], down[::-1, 0]),
        'down right': (front[-1], down[0]),
    }
    for place, (one, other) in joins.items():
        assert np.abs(one - other).mean() < 8, place


def test_games_with_one_side_image_get_the_joined_one() -> None:
    replacements = sky.game_sky_replacements('aurora')
    joined, normal = sky.one_side_faces('aurora'), sky.sky_faces('aurora')

    assert joined['ft'] != normal['ft']
    assert replacements[159005370] == str(joined['ft'])
    assert replacements[159006363] == str(joined['up'])
    assert replacements[858422412] == str(joined['dn'])
    assert replacements[151165224] == str(normal['ft'])


def test_chosen_sky_wins_over_a_config() -> None:
    config = _Config()
    config.rules = ({}, {GAME_SKY_BACK}, {}, {123456789: 'C:/sound.ogg'})
    assert [job for job in _jobs(config) if job[1] == 'sky'] == []

    config.custom_sky = 'black'
    jobs = _jobs(config)

    assert [mode for asset, mode, _ in jobs if asset == GAME_SKY_BACK] == ['sky']
    assert any(asset == 123456789 for asset, _, _ in jobs)


def test_game_skies_stay_when_not_wanted() -> None:
    config = _Config()
    config.custom_sky = 'black'
    config.custom_sky_in_games = False
    assert _jobs(config) == []

    config.custom_sky_in_games = True
    config.proxy_features_enabled = False
    assert _jobs(config) == []


def test_service_notices_a_new_sky() -> None:
    config = _Config()
    service = CacheReplacementService(config)  # type: ignore[arg-type]
    before = service._rules_signature()
    config.custom_sky = 'storm'
    chosen = service._rules_signature()
    config.custom_sky_in_games = False

    assert len({before, chosen, service._rules_signature()}) == 3


@pytest.fixture
def tab(monkeypatch: pytest.MonkeyPatch):
    app = QApplication.instance() or QApplication([])
    config, manager = _Config(), _Manager()
    widget = ModificationsTab(manager, config_manager=config)
    yield widget, config, manager, app
    widget.deleteLater()


def _click(tab: ModificationsTab, name: str) -> None:
    picker = tab._sky_picker
    picker._select(name)
    picker._on_item(picker._list.currentItem())


def test_picking_a_sky_and_going_back(tab) -> None:
    widget, config, manager, _ = tab

    _click(widget, 'vaporwave')
    assert config.custom_sky == 'vaporwave'
    assert manager.sources() == {f: str(p) for f, p in sky.sky_faces('vaporwave').items()}

    _click(widget, 'black')
    assert manager.sources() == {f: str(p) for f, p in sky.sky_faces('black').items()}

    _click(widget, '')
    assert config.custom_sky == ''
    assert manager.sources() == {}


def test_going_back_keeps_files_set_by_hand(tab, tmp_path: Path) -> None:
    widget, _, manager, _ = tab
    _click(widget, 'black')
    mine = tmp_path / 'mine.png'
    mine.write_bytes(b'x')
    widget._row_widgets[SKYBOX_FACES[0][1]].apply_source_external('local_file', str(mine))

    _click(widget, '')

    assert manager.sources() == {'bk': str(mine)}


def test_own_picture_through_the_picker(tab, tmp_path: Path) -> None:
    widget, config, manager, app = tab
    source = tmp_path / 'mine.png'
    Image.new('RGB', (64, 64), 'red').save(source)

    widget._sky_picker._import(source)
    deadline = time.monotonic() + 20
    while not config.custom_sky and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert config.custom_sky.startswith(sky.OWN_PREFIX)
    assert len(manager.sources()) == 6
