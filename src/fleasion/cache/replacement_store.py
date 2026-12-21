"""Downloaded replacement assets, kept on disk between Fleasion runs.

Closing Fleasion puts Roblox's cache back, so every start has to write all
replacements again. Reading them from disk makes that quick enough to finish
before a game starts loading, and lets it work while a download fails.
"""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING

from ..utils import log_buffer

if TYPE_CHECKING:
    from pathlib import Path

# Older copies are downloaded again, in case the author changed the file
_FRESH_SECONDS = 24 * 60 * 60
# Copies that were not downloaded again for this long belong to rules that are gone
_KEEP_SECONDS = 30 * 24 * 60 * 60


class ReplacementStore:
    """Bodies of downloaded replacements, by the rule value they came from.

    Parameters
    ----------
    root:
        Folder holding one file per download.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self._pruned = False

    def _path(self, key: str) -> Path:
        return self._root / f'{hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]}.bin'

    def load(self, key: str, *, any_age: bool = False) -> bytes | None:
        """Return a recent copy, or with ``any_age`` whatever copy there is."""
        path = self._path(key)
        try:
            age = time.time() - path.stat().st_mtime
            if not any_age and not 0 <= age < _FRESH_SECONDS:
                return None
            return path.read_bytes() or None
        except OSError:
            return None

    def save(self, key: str, body: bytes) -> None:
        """Keep a downloaded body for the next start."""
        path = self._path(key)
        partial = path.with_suffix('.tmp')
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            # Swapped in whole, so a crash never leaves half an asset
            partial.write_bytes(body)
            partial.replace(path)
        except OSError as exc:
            log_buffer.log('Cache', f'Could not keep a downloaded replacement: {exc}')
            return
        self._prune()

    def _prune(self) -> None:
        """Drop copies nothing uses any more, once per run."""
        if self._pruned:
            return
        self._pruned = True
        oldest = time.time() - _KEEP_SECONDS
        for path in self._root.glob('*.bin'):
            try:
                if path.stat().st_mtime < oldest:
                    path.unlink()
            except OSError:
                continue
