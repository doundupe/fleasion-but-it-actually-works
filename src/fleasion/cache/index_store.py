"""What each Roblox cache entry holds, remembered between Fleasion runs.

Finding assets by content needs a description of every cached body. Reading a
cache of a few GB for that takes most of a minute, so what was read is kept and
the next start only reads entries that are new or changed.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from ..utils import log_buffer

if TYPE_CHECKING:
    from pathlib import Path

# Raised when the description of an entry changes, so old files are ignored
_FORMAT = 1
# Fewer new entries than this are not worth writing the file again
_WORTH_SAVING = 200
_STAMP_FIELDS = 2
_INFO_FIELDS = 4


class IndexStore:
    """Metadata of :meth:`RbxStorage.build_index`, one file per database.

    Parameters
    ----------
    root:
        Folder holding the files.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        self._saved: dict[str, dict[str, Any]] = {}

    def _path(self, store_key: str) -> Path:
        return self._root / f'{store_key}.json'

    def load(self, store_key: str) -> dict[str, Any]:
        """Return the metadata saved for one database, empty when there is none."""
        try:
            loaded: Any = json.loads(self._path(store_key).read_text(encoding='utf-8'))
        except OSError, ValueError:
            return {}
        saved = cast('dict[str, Any]', loaded) if isinstance(loaded, dict) else {}
        if saved.get('format') != _FORMAT:
            return {}
        meta: dict[str, Any] = {}
        for entry_id, raw in cast('dict[str, Any]', saved.get('entries') or {}).items():
            try:
                stamp, info = raw
                if len(stamp) != _STAMP_FIELDS or (info and len(info) != _INFO_FIELDS):
                    continue
                meta[entry_id] = (tuple(stamp), tuple(info) if info else None)
            except TypeError, ValueError:
                continue
        self._saved[store_key] = meta
        return meta

    def save(self, store_key: str, meta: dict[str, Any], *, force: bool = False) -> None:
        """Keep the metadata of one database if enough of it is new."""
        saved = self._saved.get(store_key, {})
        new = sum(saved.get(entry_id) != entry for entry_id, entry in meta.items())
        if not new or (new < _WORTH_SAVING and not force):
            return
        path = self._path(store_key)
        partial = path.with_suffix('.tmp')
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            # Swapped in whole, so a crash never leaves a half-written file
            partial.write_text(
                json.dumps({'format': _FORMAT, 'entries': meta}, separators=(',', ':')),
                encoding='utf-8',
            )
            partial.replace(path)
        except OSError as exc:
            log_buffer.log('Cache', f'Could not keep the cache index: {exc}')
            return
        self._saved[store_key] = dict(meta)
