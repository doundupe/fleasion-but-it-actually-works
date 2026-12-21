"""Find the cache rows an asset will be loaded from, before Roblox loads it.

Asset-delivery answers a request for an asset id with a redirect to a CDN hash,
and the row id follows from that hash (see ``rbx_cache_key``). Roblox does not
always ask for the plain asset: textures come in up to four KTX2 mip packs and
meshes in a rebuilt LOD form, each with a hash and a row of its own. All of them
are looked up here, and remembered on disk so they are known at once next time,
even when the asset cannot be asked for from the current place.
"""

from __future__ import annotations

import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

from ..utils import log_buffer
from .rbx_cache_key import content_entry_id
from .rbx_storage import KTX2_MAGIC

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

_IMAGE_TYPE_ID = 1
_MESH_TYPE_ID = 4
_LOOKUP_WORKERS = 12

# Texture versions Roblox asks for, newest first; the last fidelity byte is the
# mip pack. A texture with fewer packs answers with its plain image instead
_TEXTURE_VERSIONS = ('8', '7rdo')
_TEXTURE_FIDELITIES = tuple(b'\xff\xff\xff\xfc' + bytes([pack]) for pack in (1, 2, 3, 4))

# Mesh form to ask for when Roblox's settings cannot be read
_DEFAULT_MESH_FORM = ('fmd', '1.0.1')
_CLIENT_SETTINGS_URL = (
    'https://clientsettingscdn.roblox.com/v2/settings/application/PCDesktopClient'
)
_MESH_FORMAT_SETTING = 'DFStringMeshLODTranscodeDefaultFormat'
_MESH_VERSION_SETTING = 'DFStringMeshLODTranscodeMajorVersion'

# Kinds of body a row can hold: the uploaded file as it is, or a form Roblox made
RAW = 'raw'
KTX2 = 'ktx2'
MESH = 'mesh'
# How a body of the known kinds starts
KIND_HEADS = {KTX2: KTX2_MAGIC, MESH: b'version '}


def _priority_list(*forms: tuple[str, str, str]) -> str:
    """Encode (format, version, fidelity) wishes the way asset-delivery reads them."""
    wishes = [
        {'format': name, 'majorVersion': version, 'fidelity': fidelity}
        for name, version, fidelity in forms
    ]
    text = json.dumps(wishes, separators=(',', ':'))
    return quote(base64.b64encode(text.encode('ascii')).decode('ascii'), safe='')


class AssetRowFinder:
    """Map asset ids to the cache rows Roblox loads them from.

    Parameters
    ----------
    path:
        JSON file remembering the rows found so far.
    redirect:
        Given an asset id and an encoded priority list (or an empty string),
        returns the CDN hash and asset type it redirects to, or None.
    download:
        Fetches a public URL.
    """

    def __init__(
        self,
        path: Path,
        redirect: Callable[[int, str], tuple[str, int] | None],
        download: Callable[[str], bytes | None],
    ) -> None:
        self._path = path
        self._redirect = redirect
        self._download = download
        self._rows = self._load()
        # Assets asked for successfully since Fleasion started
        self._current: set[int] = set()
        self._mesh_form: tuple[str, str] | None = None
        self._mesh_form_lock = threading.Lock()

    # -- persistence ------------------------------------------------------ #

    def _load(self) -> dict[int, dict[str, str]]:
        try:
            loaded: Any = json.loads(self._path.read_text(encoding='utf-8'))
        except OSError, ValueError:
            return {}
        rows: dict[int, dict[str, str]] = {}
        if isinstance(loaded, dict):
            for asset_id, kinds in cast('dict[str, Any]', loaded).items():
                if asset_id.isdecimal() and isinstance(kinds, dict):
                    entries = cast('dict[str, Any]', kinds)
                    rows[int(asset_id)] = {row: str(kind) for row, kind in entries.items()}
        return rows

    def _save(self) -> None:
        data = {str(asset_id): rows for asset_id, rows in self._rows.items()}
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            partial = self._path.with_suffix('.tmp')
            partial.write_text(json.dumps(data, indent=0, sort_keys=True), encoding='utf-8')
            partial.replace(self._path)
        except OSError as exc:
            log_buffer.log('Cache', f'Could not save the known asset rows: {exc}')

    # -- queries ---------------------------------------------------------- #

    def rows(self, asset_id: int) -> dict[str, str]:
        """Return the known row ids of an asset, with the kind of body each holds."""
        return self._rows.get(asset_id, {})

    def is_current(self, asset_id: int) -> bool:
        """Return whether Roblox confirmed the rows of an asset since Fleasion started."""
        return asset_id in self._current

    # -- lookups ---------------------------------------------------------- #

    def look_up(self, asset_ids: Iterable[int], should_stop: Callable[[], bool]) -> set[int]:
        """Ask Roblox for the rows of assets not confirmed yet; return the changed ones."""
        wanted = [asset_id for asset_id in asset_ids if asset_id not in self._current]
        if not wanted:
            return set()

        def find(asset_id: int) -> dict[str, str] | None:
            return None if should_stop() else self._find_rows(asset_id)

        changed: set[int] = set()
        with ThreadPoolExecutor(_LOOKUP_WORKERS) as pool:
            for asset_id, found in zip(wanted, pool.map(find, wanted), strict=True):
                if found is None:
                    continue
                self._current.add(asset_id)
                # Rows of an older upload stay: another place may still use them
                merged = {**self.rows(asset_id), **found}
                if merged != self.rows(asset_id):
                    self._rows[asset_id] = merged
                    changed.add(asset_id)
        if changed:
            self._save()
        return changed

    def _find_rows(self, asset_id: int) -> dict[str, str] | None:
        """Return the rows of every form of an asset, or None when it cannot be asked for."""
        plain = self._redirect(asset_id, '')
        if plain is None:
            return None
        plain_hash, type_id = plain
        plain_row = content_entry_id(plain_hash, type_id)
        if plain_row is None:
            return {}
        rows = {plain_row: MESH if type_id == _MESH_TYPE_ID else RAW}
        forms: list[str] = []
        kind = RAW
        if type_id == _IMAGE_TYPE_ID:
            kind = KTX2
            for fidelity in _TEXTURE_FIDELITIES:
                code = base64.b64encode(fidelity).decode('ascii')
                forms.append(
                    _priority_list(*(('ktx2', version, code) for version in _TEXTURE_VERSIONS))
                )
        elif type_id == _MESH_TYPE_ID:
            kind = MESH
            forms.append(_priority_list((*self._current_mesh_form(), 'ALL')))
        for form in forms:
            answer = self._redirect(asset_id, form)
            if answer is None:
                # Half an asset would show up as a mix of old and new
                return None
            if answer[0] == plain_hash:
                # There is no such form, and none after it
                break
            row = content_entry_id(answer[0], type_id)
            if row is not None:
                rows[row] = kind
        return rows

    def _current_mesh_form(self) -> tuple[str, str]:
        """Return the (format, version) the player asks for meshes in right now."""
        with self._mesh_form_lock:
            if self._mesh_form is None:
                self._mesh_form = self._read_mesh_form()
            return self._mesh_form

    def _read_mesh_form(self) -> tuple[str, str]:
        try:
            data = self._download(_CLIENT_SETTINGS_URL)
            settings = json.loads(data or b'{}').get('applicationSettings', {})
            name = settings.get(_MESH_FORMAT_SETTING)
            version = settings.get(_MESH_VERSION_SETTING)
        except (AttributeError, ValueError) as exc:
            log_buffer.log('Cache', f'Could not read the mesh settings of Roblox: {exc}')
            return _DEFAULT_MESH_FORM
        return (str(name), str(version)) if name and version else _DEFAULT_MESH_FORM
