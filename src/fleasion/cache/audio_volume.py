"""Make a sound louder or quieter before it goes into Roblox's cache.

Roblox plays the cached sound file as it is, so a volume change has to be
baked into the audio: decode it, scale the samples, and encode it again as Ogg
Vorbis, which Roblox plays whatever format the original was.
"""

from __future__ import annotations

import hashlib
import io
import logging
from collections import OrderedDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

# numpy and soundfile load on first use: the config manager imports this
# module for the volume constants at startup

log = logging.getLogger(__name__)

DEFAULT_VOLUME = 100
MIN_VOLUME = 0
MAX_VOLUME = 400

# Samples above the knee are squeezed toward the ceiling instead of clipped,
# so a boost gets louder without crackling. The ceiling leaves room for the
# few percent Vorbis encoding overshoots by
_LIMIT_KNEE = 0.8
_LIMIT_CEILING = 0.95
# libsndfile's Vorbis setting: 0 is the best quality, 1 the smallest file
_VORBIS_COMPRESSION = 0.2
_MEMO_SIZE = 64

_memo: OrderedDict[tuple[str, int], bytes | None] = OrderedDict()


def clamp_volume(value: object) -> int:
    """A volume percentage in range, or the default for anything unusable."""
    if isinstance(value, bool):
        return DEFAULT_VOLUME
    try:
        volume = round(float(value))  # type: ignore[arg-type]
    except TypeError, ValueError, OverflowError:
        return DEFAULT_VOLUME
    return max(MIN_VOLUME, min(MAX_VOLUME, volume))


def looks_like_audio(data: bytes) -> bool:
    """Whether *data* is a sound file Roblox could play (Ogg, MP3, WAV or FLAC)."""
    head = data[:12]
    if head.startswith((b'OggS', b'ID3', b'fLaC')):
        return True
    if head.startswith(b'RIFF') and head[8:12] == b'WAVE':
        return True
    # A bare MP3 frame header: 11 sync bits
    return len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0


def _limit(samples: np.ndarray) -> np.ndarray:
    """Soft-limit samples above the knee so none passes the ceiling."""
    import numpy as np

    magnitude = np.abs(samples)
    over = magnitude > _LIMIT_KNEE
    if not over.any():
        return samples
    headroom = _LIMIT_CEILING - _LIMIT_KNEE
    squeezed = _LIMIT_KNEE + headroom * np.tanh((magnitude[over] - _LIMIT_KNEE) / headroom)
    limited = samples.copy()
    limited[over] = np.sign(samples[over]) * squeezed
    return limited


def _encode(data: bytes, volume: int) -> bytes | None:
    import numpy as np
    import soundfile as sf

    try:
        samples, rate = sf.read(io.BytesIO(data), dtype='float32', always_2d=True)
    except (sf.LibsndfileError, RuntimeError, TypeError, ValueError) as exc:
        log.warning('Cannot decode sound for a volume change: %s', exc)
        return None
    if samples.size == 0:
        return None
    scaled = _limit(samples * np.float32(volume / 100.0)).astype(np.float32)
    out = io.BytesIO()
    try:
        sf.write(
            out,
            scaled,
            rate,
            format='OGG',
            subtype='VORBIS',
            compression_level=_VORBIS_COMPRESSION,
        )
    except (sf.LibsndfileError, RuntimeError, TypeError, ValueError) as exc:
        log.warning('Cannot encode sound after a volume change: %s', exc)
        return None
    return out.getvalue()


def change_volume(data: bytes, volume: int) -> bytes | None:
    """Return *data* at *volume* percent, or None if it is not a usable sound.

    The default volume returns *data* unchanged. Results are remembered, so
    the same sound and volume always give the same bytes.
    """
    volume = clamp_volume(volume)
    if volume == DEFAULT_VOLUME:
        return data
    if not looks_like_audio(data):
        return None
    key = (hashlib.md5(data, usedforsecurity=False).hexdigest(), volume)
    if key in _memo:
        _memo.move_to_end(key)
        return _memo[key]
    result = _encode(data, volume)
    _memo[key] = result
    if len(_memo) > _MEMO_SIZE:
        _memo.popitem(last=False)
    return result
