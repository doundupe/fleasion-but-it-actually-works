"""Baking a volume change into cached sounds."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from fleasion.cache import audio_volume
from fleasion.cache.audio_volume import change_volume, clamp_volume, looks_like_audio
from fleasion.cache.cache_applier import _rule_key

RATE = 44100


def _tone(amplitude: float, fmt: str = 'OGG', subtype: str = 'VORBIS') -> bytes:
    t = np.arange(RATE // 2) / RATE
    samples = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    out = io.BytesIO()
    sf.write(out, np.column_stack([samples, samples]), RATE, format=fmt, subtype=subtype)
    return out.getvalue()


def _decode(data: bytes) -> np.ndarray:
    samples, rate = sf.read(io.BytesIO(data), dtype='float32', always_2d=True)
    assert rate == RATE
    return samples


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples))))


@pytest.fixture(autouse=True)
def _fresh_memo():
    audio_volume._memo.clear()


@pytest.mark.parametrize(
    ('fmt', 'subtype'), [('OGG', 'VORBIS'), ('MP3', 'MPEG_LAYER_III'), ('WAV', 'PCM_16')]
)
def test_quieter_sound_scales_every_format(fmt: str, subtype: str) -> None:
    original = _tone(0.5, fmt, subtype)
    assert looks_like_audio(original)

    quieter = change_volume(original, 50)

    assert quieter is not None and quieter.startswith(b'OggS')
    ratio = _rms(_decode(quieter)) / _rms(_decode(original))
    assert ratio == pytest.approx(0.5, abs=0.05)


def test_boost_is_limited_instead_of_clipping() -> None:
    louder = change_volume(_tone(0.5), 400)

    assert louder is not None
    samples = _decode(louder)
    assert float(np.max(np.abs(samples))) <= 1.0
    assert _rms(samples) > _rms(_decode(_tone(0.5))) * 1.5


def test_default_volume_and_non_audio() -> None:
    original = _tone(0.5)

    assert change_volume(original, 100) is original
    assert change_volume(b'\x89PNG\r\n\x1a\n' + bytes(64), 50) is None
    assert change_volume(b'OggS not really a sound', 50) is None


def test_same_sound_and_volume_give_identical_bytes() -> None:
    original = _tone(0.3)

    assert change_volume(original, 150) == change_volume(original, 150)


@pytest.mark.parametrize(
    ('raw', 'expected'),
    [(None, 100), ('abc', 100), (True, 100), (-5, 0), (55.6, 56), ('120', 120), (1e9, 400)],
)
def test_clamp_volume(raw: object, expected: int) -> None:
    assert clamp_volume(raw) == expected


def test_volume_is_part_of_the_ledger_rule() -> None:
    assert _rule_key(5, 'id', 6) == '5|id|6'
    assert _rule_key(5, 'id', 6, 100) == '5|id|6'
    assert _rule_key(5, 'id', 6, 40) == '5|id|6|volume=40'


class _Entry:
    def __init__(self, body: bytes) -> None:
        self.body = body


class _FakeStore:
    """One cache entry holding the original sound."""

    def __init__(self, tmp_path, body: bytes) -> None:
        self.db_path = tmp_path / 'rbx-storage.db'
        self.bodies = {'aa11': body}

    def read_blob(self, entry_id: str) -> bytes:
        return self.bodies[entry_id]

    def replace_entry_body(self, entry_id: str, body: bytes) -> bool:
        self.bodies[entry_id] = body
        return True

    def find_entry_for_body(self, body: bytes) -> str | None:
        return next((key for key, value in self.bodies.items() if value == body), None)


class _Config:
    proxy_features_enabled = True

    def __init__(self, volumes: dict[int, int]) -> None:
        self._volumes = volumes

    def get_all_replacements(self):
        return {}, set(), {}, {}

    def get_replacement_volumes(self) -> dict[int, int]:
        return self._volumes


def _applier(tmp_path, monkeypatch, volumes: dict[int, int], original: bytes, replacement: bytes):
    from fleasion.cache import cache_applier

    monkeypatch.setattr(cache_applier, 'parse_rbxh', _Entry)
    monkeypatch.setattr(cache_applier, '_LEDGER_DIR', tmp_path / 'applied')
    monkeypatch.setattr(cache_applier, '_ASSET_ROWS', tmp_path / 'asset_rows.json')
    applier = cache_applier.CacheApplier(_Config(volumes))
    applier._concrete_jobs()
    monkeypatch.setattr(applier, '_original_candidate_bodies', lambda _asset_id: [original])
    monkeypatch.setattr(applier, '_replacement_bytes', lambda _mode, _value: replacement)
    monkeypatch.setattr(applier, '_locate', lambda store, _candidates: list(store.bodies))
    return applier


def test_applier_writes_the_sound_at_the_rule_volume(tmp_path, monkeypatch) -> None:
    from fleasion.cache.cache_applier import ApplyReport

    original, replacement = _tone(0.2), _tone(0.6)
    applier = _applier(tmp_path, monkeypatch, {5000: 50}, original, replacement)
    store = _FakeStore(tmp_path, original)
    report = ApplyReport()

    applier._apply_one(5000, 'id', 6000, [store], report)

    assert report.applied == [5000]
    written = store.bodies['aa11']
    assert written == change_volume(replacement, 50)
    ratio = _rms(_decode(written)) / _rms(_decode(replacement))
    assert ratio == pytest.approx(0.5, abs=0.05)
    assert applier._job_rule(5000, 'id', 6000) == '5000|id|6000|volume=50'


def test_applier_refuses_volume_on_non_sounds(tmp_path, monkeypatch) -> None:
    from fleasion.cache.cache_applier import ApplyReport

    image = b'\x89PNG\r\n\x1a\n' + bytes(64)
    applier = _applier(tmp_path, monkeypatch, {5000: 50}, image, image)
    store = _FakeStore(tmp_path, image)
    report = ApplyReport()

    applier._apply_one(5000, 'id', 6000, [store], report)

    assert report.failed == [(5000, 'volume only applies to sounds')]
    assert store.bodies['aa11'] == image
