"""Apply Fleasion asset replacements by editing Roblox's on-disk cache.

This is the client-untouched replacement path for Roblox builds (0.751+) whose
TLS trust is a binary-embedded CA bundle, where the MITM proxy can no longer
intercept asset traffic. Instead of rewriting a live HTTP response, it finds the
entry Roblox already cached for a target asset and swaps in the replacement
bytes, with the RBXH checksum recomputed (see ``rbx_storage``). Roblox serves
the replacement the next time the asset loads (rejoin / respawn).

Content entries on these builds carry no URL and no headers, and the cache key
is an opaque hash, so a target is located from its content. The original asset
is downloaded from asset-delivery (with the user's login and the current
place's ``Roblox-Place-Id``, which private game assets require) and matched
against the cache in three ways, strongest first:

1. exact bytes (MD5 + length): raw images, audio, rbxm models;
2. texture ``contentHash``: transcoded KTX2 textures are split into several
   mip-pack entries that all share Roblox's ``contentHash`` metadata key;
3. mesh near-match: the client patches a few header bytes of v7 meshes (LOD
   type, recomputed bounds) before caching, so the cached copy is the download
   with 1-3 bytes changed and the same length.

The original must already be cached, i.e. the game loaded it at least once.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..utils import log_buffer
from ..utils.paths import APP_CACHE_DIR, STORAGE_DB, STORAGE_DB_GDK
from ..utils.roblox_auth import is_roblox_url
from .applied_ledger import AppliedLedger
from .audio_volume import DEFAULT_VOLUME, change_volume, looks_like_audio
from .rbx_storage import KTX2_MAGIC, RbxStorage, fingerprint, ktx2_kvd, parse_rbxh

if TYPE_CHECKING:
    from collections.abc import Callable

_ASSET_URL = 'https://assetdelivery.roblox.com/v1/asset/?id={id}'

# Base64 contentRepresentationPriorityList asking asset-delivery for an image's
# transcoded KTX2 form. The response is the texture's first mip pack (packIndex
# 0); it carries the same ``contentHash`` as every other pack Roblox cached for
# that texture, which is what we match on. Decodes to:
#   [{"format":"ktx2","majorVersion":"8","fidelity":"/////AE="},
#    {"format":"ktx2","majorVersion":"7rdo","fidelity":"/////AE="}]
_KTX2_PRIORITY_LIST = (
    'W3siZm9ybWF0Ijoia3R4MiIsIm1ham9yVmVyc2lvbiI6IjgiLCJmaWRlbGl0eSI6Ii8vLy8v'
    'QUU9In0seyJmb3JtYXQiOiJrdHgyIiwibWFqb3JWZXJzaW9uIjoiN3JkbyIsImZpZGVsaXR5'
    'IjoiLy8vLy9BRT0ifV0%3D'
)

_IMAGE_MAGICS = (
    (b'\x89PNG\r\n\x1a\n', 'png'),
    (b'\xff\xd8\xff', 'jpeg'),
    (b'GIF87a', 'gif'),
    (b'GIF89a', 'gif'),
    (b'RIFF', 'webp'),  # followed by WEBP; good enough as a sniff
    (b'\xabKTX 20\xbb\r\n\x1a\n', 'ktx2'),
    (b'\xabKTX 11\xbb\r\n\x1a\n', 'ktx'),
)

# Roblox reserves low numbers for asset-type selectors; bare ids below this are
# type/slot wildcards in Fleasion configs, not concrete assets.
_RESERVED_ASSET_TYPE_ID_MAX = 1000
_TEXTUREPACK_TYPE_ID = 63
_TEXTUREPACK_KEYS = {_TEXTUREPACK_TYPE_ID, str(_TEXTUREPACK_TYPE_ID), 'TexturePack'}

# Body written over TexturePack slot textures; anything that is not an image
# makes the load fail, as dropping the request from the batch used to
_REMOVED_TEXTURE = b'FLEASION: TexturePack removed\x00'
_PACK_HASH_MAP = APP_CACHE_DIR / 'texturepack_hashes.json'
# Overwritten entries and their original bodies, for undoing disabled rules
_LEDGER_DIR = APP_CACHE_DIR / 'applied'
_TEXTUREPACK_RULE = 'texturepack:remove'

# Bundled bodies that removal rules write over an asset
_BLANK_ASSETS = ('empty.mesh', 'empty.ogg', 'empty.mp3', 'empty.tex')
_RGBA_PIXEL_BYTES = 4
# TexturePack links read at once; a map has hundreds of them
_PACK_LINK_WORKERS = 8
_EXPIRED_LINK_STATUSES = frozenset({401, 403, 404, 410})

_JOIN_RE = re.compile(rb"Joining game '[^']*' place (\d+)")


# --------------------------------------------------------------------------- #
# Current place detection.                                                     #
# --------------------------------------------------------------------------- #


def detect_current_place_id() -> int | None:
    """Return the place the Roblox player most recently joined, from its logs.

    Private game assets (weapon sounds, meshes) only download with the
    ``Roblox-Place-Id`` of a place that uses them.
    """
    logs: list[Path] = []
    for db in (STORAGE_DB, STORAGE_DB_GDK):
        log_dir = Path(db).parent / 'logs'
        try:
            logs.extend(log_dir.glob('*Player*.log'))
        except OSError:
            continue
    try:
        logs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return None
    for path in logs[:4]:
        try:
            with path.open('rb') as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - 8 * 1024 * 1024))
                tail = handle.read()
        except OSError:
            continue
        matches = _JOIN_RE.findall(tail)
        if matches:
            return int(matches[-1])
    return None


# --------------------------------------------------------------------------- #
# Blank / converted payloads.                                                  #
# --------------------------------------------------------------------------- #


def _bundled_empty(name: str) -> bytes | None:
    """Read one of Fleasion's bundled silent/empty assets (frozen-build aware)."""
    if getattr(sys, 'frozen', False) and getattr(sys, '_MEIPASS', None):
        base = Path(sys._MEIPASS) / 'fleasion' / 'modifications' / 'bundled'
    else:
        base = Path(__file__).resolve().parent.parent / 'modifications' / 'bundled'
    try:
        return (base / name).read_bytes()
    except OSError:
        return None


_BLANK_CACHE: dict[object, bytes | None] = {}


def _solid_ktx2(rgba: bytes) -> bytes | None:
    """A 1x1 uncompressed RGBA8 KTX2 of one colour (built once per colour)."""
    key = ('ktx2', rgba)
    if key in _BLANK_CACHE:
        return _BLANK_CACHE[key]
    data: bytes | None = None
    try:
        from .tools.rgba_ktx2 import write_rgba8_ktx2

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'solid.ktx2'
            write_rgba8_ktx2(rgba, 1, 1, out)
            data = out.read_bytes()
    except Exception as exc:
        log_buffer.log('Cache', f'Could not build a 1x1 KTX2: {type(exc).__name__}: {exc}')
    _BLANK_CACHE[key] = data
    return data


def _blank_for_body(body: bytes) -> tuple[bytes | None, str]:
    """Pick an empty payload of the same kind as a cached body.

    Returns (payload, kind); payload is None when the kind cannot be blanked
    safely (the entry is then left alone rather than corrupted).
    """
    head = body[:16]
    if head.startswith(b'version '):
        kind, name = 'mesh', 'empty.mesh'
    elif head.startswith(b'OggS'):
        kind, name = 'ogg', 'empty.ogg'
    elif head[:3] == b'ID3' or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        kind, name = 'mp3', 'empty.mp3'
    elif head.startswith(b'\x89PNG'):
        kind, name = 'png', 'empty.tex'  # bundled 1x1 PNG
    elif head.startswith(KTX2_MAGIC):
        return _solid_ktx2(b'\x00\x00\x00\x00'), 'ktx2'
    else:
        return None, f'unsupported type {head[:4].hex()}'
    if name not in _BLANK_CACHE:
        _BLANK_CACHE[name] = _bundled_empty(name)
    return _BLANK_CACHE[name], kind


def _image_to_ktx2(data: bytes) -> bytes | None:
    """Convert a PNG/JPEG/WebP image to an uncompressed RGBA8 KTX2 with mips."""
    if data[:12] == KTX2_MAGIC:
        return data
    try:
        from PIL import Image

        from .tools.rgba_ktx2 import write_rgba8_ktx2

        with Image.open(io.BytesIO(data)) as img:
            rgba = img.convert('RGBA')
            width, height = rgba.size
            raw = rgba.tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'replacement.ktx2'
            write_rgba8_ktx2(raw, width, height, out)
            return out.read_bytes()
    except Exception as exc:
        log_buffer.log('Cache', f'Could not convert replacement to KTX2: {type(exc).__name__}: {exc}')
        return None


def _looks_like_image(data: bytes) -> bool:
    head = data[:16]
    for magic, _kind in _IMAGE_MAGICS:
        if head.startswith(magic):
            return True
    return False


def _decompress_cdn_body(data: bytes) -> bytes:
    """Undo the zstd or gzip transfer encoding of a contentdelivery body."""
    try:
        if data[:4] == b'\x28\xb5\x2f\xfd':
            from compression import zstd

            return zstd.decompress(data)
        if data[:2] == b'\x1f\x8b':
            import gzip

            return gzip.decompress(data)
    except Exception:
        return b''
    return data


def _rule_key(orig_id: int, mode: str, value: object, volume: int = DEFAULT_VOLUME) -> str:
    """Identify one rule's effect on one asset, for the applied-entries ledger.

    The volume is part of it, so changing a rule's volume undoes the old write
    and applies the new one.
    """
    key = f'{orig_id}|{mode}|{value}'
    return key if volume == DEFAULT_VOLUME else f'{key}|volume={volume}'


# --------------------------------------------------------------------------- #
# Report.                                                                      #
# --------------------------------------------------------------------------- #


@dataclass
class ApplyReport:
    applied: list[int] = field(default_factory=list)
    unmatched: list[int] = field(default_factory=list)  # original not in cache
    failed: list[tuple[int, str]] = field(default_factory=list)
    skipped: list[tuple[object, str]] = field(default_factory=list)  # wildcards etc.
    entries_written: int = 0
    texturepack_maps_stripped: int = 0
    restored: int = 0  # entries put back because their rule was turned off
    restore_failed: int = 0  # entries still waiting to be put back
    interrupted: bool = False  # the rules changed or Fleasion closed mid-pass
    place_id: int | None = None

    @property
    def total_applied(self) -> int:
        return len(self.applied)

    def summary(self) -> str:
        text = (
            f'{len(self.applied)} applied, {len(self.unmatched)} not-yet-cached, '
            f'{len(self.failed)} failed, {len(self.skipped)} skipped'
        )
        if self.texturepack_maps_stripped:
            text += f', {self.texturepack_maps_stripped} TexturePack maps stripped'
        if self.restored:
            text += f', {self.restored} restored'
        if self.restore_failed:
            text += f', {self.restore_failed} could not be restored yet'
        if self.interrupted:
            text += ', interrupted'
        if self.place_id:
            text += f' (place {self.place_id})'
        return text


# --------------------------------------------------------------------------- #
# Applier.                                                                     #
# --------------------------------------------------------------------------- #


class CacheApplier:
    """Resolve Fleasion replacement rules and write them into Roblox's cache.

    Parameters
    ----------
    config_manager:
        Provides ``get_all_replacements()`` (the enabled configs' rules).
    cookie_provider:
        Callable returning the ``.ROBLOSECURITY`` value, or None. Downloads of
        private/experience assets need it.
    place_id:
        Fixed ``Roblox-Place-Id`` to send; by default the place the player last
        joined is read from Roblox's logs on every pass.
    """

    def __init__(self, config_manager, cookie_provider=None, *, place_id=None):
        self.config_manager = config_manager
        self._cookie_provider = cookie_provider
        self._place_override = place_id
        self._active_place: int | None = None
        # Successful downloads, keyed by (asset id, ktx2, place).
        self._orig_cache: dict[tuple[int, bool, int | None], bytes] = {}
        # Downloads that failed during the current pass (retried next pass, since
        # the place or login may have changed by then).
        self._failed_this_pass: set[tuple[int, bool, int | None]] = set()
        self._repl_cache: dict[str, bytes | None] = {}
        self._ktx2_conversions: dict[str, bytes | None] = {}
        # Per-store index metadata carried between passes (incremental rebuild).
        self._index_meta: dict[str, dict] = {}
        self._ledger = AppliedLedger(_LEDGER_DIR)
        # Last logged diagnostics, so each pass only logs what changed
        self._strip_note = ''
        self._failure_note = ''
        self._pack_fetch_problems: dict[str, int] = {}
        # TexturePack links that cannot work; Roblox signs a new one when it reloads
        self._pack_bad_links: dict[str, str] = {}
        self._volumes: dict[int, int] = {}
        # Rules of the last pass that undid everything it had to
        self._settled_rules: set[str] | None = None
        self._should_stop: Callable[[], bool] = lambda: False

    # -- cache store discovery ------------------------------------------- #

    @staticmethod
    def storage_targets() -> list[Path]:
        """Return existing rbx-storage DBs (standard and Microsoft-Store/GDK)."""
        targets: list[Path] = []
        for path in (STORAGE_DB, STORAGE_DB_GDK):
            try:
                if Path(path).is_file():
                    targets.append(Path(path))
            except OSError:
                continue
        return targets

    # -- networking ------------------------------------------------------ #

    def _cookie(self) -> str | None:
        if self._cookie_provider is None:
            return None
        try:
            return self._cookie_provider()
        except Exception:
            return None

    @property
    def place_id(self) -> int | None:
        return self._place_override or self._active_place

    def _http_get(
        self, url: str, *, with_place: bool = True, with_login: bool = True
    ) -> tuple[bytes | None, int]:
        import requests

        headers = {'User-Agent': 'Roblox/WinInet'}
        # Configs can point at any site, so the login only ever goes to Roblox
        cookie = self._cookie() if with_login and is_roblox_url(url) else None
        if cookie:
            headers['Cookie'] = f'.ROBLOSECURITY={cookie}'
        if with_place and self.place_id:
            headers['Roblox-Place-Id'] = str(self.place_id)
        try:
            sess = requests.Session()
            sess.trust_env = False  # never route this through the dead proxy
            sess.proxies = {}
            resp = sess.get(url, headers=headers, timeout=30, allow_redirects=True)
            if resp.status_code == 200:
                return resp.content, 200
            return None, resp.status_code
        except Exception as exc:
            log_buffer.log('Cache', f'Asset fetch error for {url}: {type(exc).__name__}: {exc}')
            return None, -1

    def _fetch_asset(self, asset_id: int, *, ktx2: bool) -> bytes | None:
        key = (asset_id, ktx2, self.place_id)
        cached = self._orig_cache.get(key)
        if cached is not None:
            return cached
        if key in self._failed_this_pass:
            return None
        url = _ASSET_URL.format(id=asset_id)
        if ktx2:
            url += '&contentRepresentationPriorityList=' + _KTX2_PRIORITY_LIST
        data, _status = self._http_get(url)
        if data is None:
            self._failed_this_pass.add(key)
            return None
        self._orig_cache[key] = data
        return data

    def _original_candidate_bodies(self, asset_id: int) -> list[bytes]:
        """Return every representation of the asset Roblox might have cached.

        Images are cached either as the raw file (PNG/WebP) or as transcoded
        KTX2 mip packs, so both forms are fetched; the KTX2 one is used through
        its ``contentHash`` rather than its bytes.
        """
        bodies: list[bytes] = []
        seen: set[tuple[str, int]] = set()

        def _add(data: bytes | None) -> None:
            if not data:
                return
            fp = fingerprint(data)
            if fp not in seen:
                seen.add(fp)
                bodies.append(data)

        plain = self._fetch_asset(asset_id, ktx2=False)
        _add(plain)
        if plain is not None and _looks_like_image(plain):
            _add(self._fetch_asset(asset_id, ktx2=True))
        return bodies

    def _replacement_bytes(self, mode: str, value) -> bytes | None:
        if mode == 'id':
            data = self._fetch_asset(int(value), ktx2=False)
            if data is None:
                data = self._predownloaded(int(value))
            return data
        cache_key = f'{mode}:{value}'
        if cache_key in self._repl_cache:
            return self._repl_cache[cache_key]
        data: bytes | None = None
        if mode == 'cdn':
            data, _ = self._http_get(str(value), with_place=False)
        elif mode == 'local':
            try:
                data = Path(value).read_bytes()
            except OSError as exc:
                log_buffer.log('Cache', f'Local replacement unreadable {value}: {exc}')
                data = None
        # Cache even a failure so an unreadable local path or a dead CDN url is
        # fetched and logged once, not once per asset id that shares it.
        self._repl_cache[cache_key] = data
        return data

    @staticmethod
    def _predownloaded(asset_id: int) -> bytes | None:
        """A private replacement asset Fleasion's proxy pre-downloaded earlier.

        Replacement uploads are often private to their author's game, so they
        cannot be fetched from another place; the old proxy path cached them.
        """
        for suffix in ('.dat', '.bin'):
            path = APP_CACHE_DIR / 'predownloaded' / f'{asset_id}{suffix}'
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if data:
                return data
        return None

    def _body_for_target(self, target_body: bytes, mode: str, replacement: bytes | None):
        """Return (new body, problem) for one matched cache entry."""
        if mode == 'remove':
            body, kind = _blank_for_body(target_body)
            return body, (None if body is not None else f'cannot blank this asset ({kind})')
        assert replacement is not None
        if target_body[:12] == KTX2_MAGIC and _looks_like_image(replacement):
            key = fingerprint(replacement)[0]
            if key not in self._ktx2_conversions:
                self._ktx2_conversions[key] = _image_to_ktx2(replacement)
            converted = self._ktx2_conversions[key]
            if converted is None:
                return None, 'replacement image could not be converted to KTX2'
            return converted, None
        return replacement, None

    # -- rule gathering -------------------------------------------------- #

    def _concrete_jobs(self):
        """Flatten enabled rules into jobs.

        Returns ``(jobs, skipped, strip_texture_packs)``: jobs are
        (original_id, mode, value) for real asset ids, skipped are (key, reason)
        for selectors this path cannot resolve, and the flag says whether an
        enabled rule removes every TexturePack.
        """
        jobs: list[tuple[int, str, object]] = []
        if not getattr(self.config_manager, 'proxy_features_enabled', True):
            # Proxy features off: no rule applies, so every replacement is undone
            return jobs, [], False
        replacements, removals, cdn, local = self.config_manager.get_all_replacements()
        get_volumes = getattr(self.config_manager, 'get_replacement_volumes', None)
        self._volumes = get_volumes() if callable(get_volumes) else {}
        skipped: list[tuple[object, str]] = []
        strip_texture_packs = False

        def _is_concrete(key) -> bool:
            return isinstance(key, int) and key > _RESERVED_ASSET_TYPE_ID_MAX

        for key, target in replacements.items():
            if _is_concrete(key):
                jobs.append((key, 'id', int(target)))
            else:
                skipped.append((key, 'type/slot selector'))
        for key, url in cdn.items():
            if _is_concrete(key):
                jobs.append((key, 'cdn', url))
            else:
                skipped.append((key, 'type/slot selector'))
        for key, path in local.items():
            if _is_concrete(key):
                jobs.append((key, 'local', path))
            else:
                skipped.append((key, 'type/slot selector'))
        for key in removals:
            if _is_concrete(key):
                jobs.append((key, 'remove', None))
            elif key in _TEXTUREPACK_KEYS:
                strip_texture_packs = True
            else:
                skipped.append((key, 'type/slot selector removal'))
        return jobs, skipped, strip_texture_packs

    # -- apply ------------------------------------------------------------ #

    def apply(self, should_stop: Callable[[], bool] | None = None) -> ApplyReport:
        """Apply all enabled rules to every available cache store.

        ``should_stop`` is polled during the slow parts; once it returns True
        the pass ends early with everything written so far recorded.
        """
        self._should_stop = should_stop or (lambda: False)
        report = ApplyReport()
        jobs, skipped, strip_texture_packs = self._concrete_jobs()
        report.skipped.extend(skipped)
        active_rules = {self._job_rule(orig, mode, value) for orig, mode, value in jobs}
        if strip_texture_packs:
            active_rules.add(_TEXTUREPACK_RULE)
        idle = not active_rules
        if idle and self._ledger.is_empty() and self._settled_rules == active_rules:
            return report

        targets = self.storage_targets()
        if not targets:
            for orig, _mode, _value in jobs:
                report.failed.append((orig, 'no rbx-storage cache found'))
            return report

        stores: list[RbxStorage] = []
        for path in targets:
            store = RbxStorage(path)
            store.open()
            if not store.has_files_table():
                # Roblox has not created its cache yet (fresh launch)
                store.close()
                continue
            stores.append(store)
        if not stores:
            for orig, _mode, _value in jobs:
                report.unmatched.append(orig)
            return report
        try:
            # Undo first, so a rule that now targets the same entry rewrites it
            # and before indexing, which reads the whole cache and can take minutes
            self._undo_disabled(stores, active_rules, report)
            if idle:
                return report

            self._active_place = detect_current_place_id()
            self._failed_this_pass = set()
            report.place_id = self.place_id
            for store in stores:
                key = str(store.db_path)
                self._index_meta[key] = store.build_index(
                    self._index_meta.get(key), self._should_stop
                )
            # The packs come first: the assets below can take minutes to download,
            # and a rejoin before the packs are stripped shows them all again
            if strip_texture_packs:
                for store in stores:
                    if self._should_stop():
                        report.interrupted = True
                        return report
                    try:
                        report.texturepack_maps_stripped += self._strip_texture_packs(store)
                    except Exception as exc:
                        report.failed.append(
                            (_TEXTUREPACK_TYPE_ID, f'TexturePack strip: {type(exc).__name__}: {exc}')
                        )
            for orig_id, mode, value in jobs:
                if self._should_stop():
                    report.interrupted = True
                    return report
                try:
                    self._apply_one(orig_id, mode, value, stores, report)
                except Exception as exc:
                    report.failed.append((orig_id, f'{type(exc).__name__}: {exc}'))
        finally:
            for store in stores:
                store.close()
            self._ledger.save()
            self._log_pass(report, idle=idle)
        return report

    def _log_pass(self, report: ApplyReport, *, idle: bool) -> None:
        """Log what a pass did; with no rules enabled, only when it undid something."""
        if idle:
            if report.restored:
                log_buffer.log(
                    'Cache',
                    f'Replacements off: put {report.restored} assets back; '
                    'rejoin the game to see the originals',
                )
            if report.restore_failed:
                log_buffer.log(
                    'Cache', f'{report.restore_failed} assets could not be put back yet, retrying'
                )
            return
        log_buffer.log('Cache', f'Cache apply: {report.summary()}')
        self._log_failure_reasons(report)

    def _log_failure_reasons(self, report: ApplyReport) -> None:
        """Log why assets failed, grouped by reason, when the reasons change."""
        reasons: dict[str, int] = {}
        for _asset, reason in report.failed:
            reasons[reason] = reasons.get(reason, 0) + 1
        ranked = sorted(reasons.items(), key=lambda kv: -kv[1])
        note = '; '.join(f'{count} x {reason}' for reason, count in ranked)
        if note and note != self._failure_note:
            log_buffer.log('Cache', f'Failed: {note}')
        self._failure_note = note

    def _locate(self, store: RbxStorage, candidates: list[bytes]) -> list[str]:
        """Find the cache entries holding an asset, strongest method first."""
        for candidate in candidates:
            entry_id = store.find_entry_for_body(candidate)
            if entry_id is not None:
                return [entry_id]
        for candidate in candidates:
            if candidate[:12] == KTX2_MAGIC:
                content_hash = ktx2_kvd(candidate).get('contentHash')
                if content_hash:
                    ids = store.find_ktx2_by_content_hash(content_hash)
                    if ids:
                        return ids
        for candidate in candidates:
            entry_id = store.find_similar_mesh(candidate)
            if entry_id is not None:
                return [entry_id]
        for candidate in candidates:
            # Re-processed meshes (rebuilt LODs) only share their vertices
            ids = store.find_meshes_by_geometry(candidate)
            if ids:
                return ids
        return []

    def _job_volume(self, orig_id: int, mode: str) -> int:
        return DEFAULT_VOLUME if mode == 'remove' else self._volumes.get(orig_id, DEFAULT_VOLUME)

    def _job_rule(self, orig_id: int, mode: str, value: object) -> str:
        return _rule_key(orig_id, mode, value, self._job_volume(orig_id, mode))

    def _apply_one(
        self, orig_id: int, mode: str, value: object, stores: list[RbxStorage], report: ApplyReport
    ) -> None:
        candidates = self._original_candidate_bodies(orig_id)
        if not candidates:
            report.failed.append((orig_id, 'could not download original (private to another place?)'))
            return
        replacement: bytes | None = None
        if mode != 'remove':
            replacement = self._replacement_bytes(mode, value)
            if replacement is None:
                report.failed.append((orig_id, f'could not resolve replacement ({mode})'))
                return
            volume = self._job_volume(orig_id, mode)
            if volume != DEFAULT_VOLUME:
                if not looks_like_audio(replacement):
                    report.failed.append((orig_id, 'volume only applies to sounds'))
                    return
                scaled = change_volume(replacement, volume)
                if scaled is None:
                    report.failed.append((orig_id, f'could not change sound volume to {volume}%'))
                    return
                replacement = scaled
        rule = self._job_rule(orig_id, mode, value)

        written = 0
        for store in stores:
            for entry_id in self._locate(store, candidates):
                blob = store.read_blob(entry_id)
                entry = parse_rbxh(blob) if blob else None
                if entry is None:
                    continue
                body, problem = self._body_for_target(entry.body, mode, replacement)
                if body is None:
                    report.failed.append((orig_id, problem or 'no body'))
                    return
                if store.replace_entry_body(entry_id, body):
                    self._record_write(store, entry_id, rule, entry.body, body)
                    written += 1
        if written:
            report.applied.append(orig_id)
            report.entries_written += written
        else:
            if replacement is not None:
                self._adopt_earlier_write(stores, rule, replacement)
            # Not in the cache (yet): the game has not loaded this asset.
            report.unmatched.append(orig_id)

    def _adopt_earlier_write(self, stores: list[RbxStorage], rule: str, replacement: bytes) -> None:
        """Record an entry this rule replaced before the ledger existed.

        Its original is gone, so turning the rule off drops the entry and Roblox
        downloads the asset again.
        """
        for store in stores:
            entry_id = store.find_entry_for_body(replacement)
            if entry_id is not None and not self._ledger.has(store.db_path, entry_id):
                self._record_write(store, entry_id, rule, replacement, replacement)

    def _strip_texture_packs(self, store: RbxStorage) -> int:
        """Make every cached TexturePack slot fail to load ("remove TexturePack").

        The proxy used to drop TexturePack assets from the client's batch
        request, so their surfaces fell back to plain materials. The cache does
        the same when a slot texture's body is not an image: Roblox logs the
        load as failed and does not download it again. Slot textures are found
        through the redirects Roblox cached for asset type 63; each redirect's
        content resolves to the KTX2 ``contentHash`` shared by every cached mip
        pack of that texture.
        """
        urls = store.redirect_urls_for_asset_type(_TEXTUREPACK_TYPE_ID)
        self._pack_fetch_problems = {}
        hashes = self._texturepack_content_hashes(urls)
        broken = 0
        found = 0
        for content_hash in hashes:
            if self._should_stop():
                break
            for id_hex in store.find_ktx2_by_content_hash(content_hash):
                found += 1
                blob = store.read_blob(id_hex)
                entry = parse_rbxh(blob) if blob else None
                if entry is None:
                    continue
                if store.replace_entry_body(id_hex, _REMOVED_TEXTURE):
                    self._record_write(
                        store, id_hex, _TEXTUREPACK_RULE, entry.body, _REMOVED_TEXTURE
                    )
                    broken += 1
        removed = len(store.inline_entries_ending_with(_REMOVED_TEXTURE))
        note = (
            f'TexturePack: {len(urls)} map links cached, {len(hashes)} resolved to textures, '
            f'{found} cached texture packs matched, {removed} removed so far'
        )
        if self._pack_fetch_problems:
            problems = ', '.join(f'{k} x{v}' for k, v in sorted(self._pack_fetch_problems.items()))
            note += f'; could not read links: {problems}'
        if note != self._strip_note:
            log_buffer.log('Cache', note)
            self._strip_note = note
        return broken

    def _record_write(
        self, store: RbxStorage, entry_id: str, rule: str, original: bytes, written: bytes
    ) -> None:
        """Record one overwritten entry on disk at once.

        A pass can take minutes; if Fleasion closed before a save at its end,
        nothing would know these entries are replaced and they would stay so.
        """
        self._ledger.note(store.db_path, entry_id, rule, original, written)
        self._ledger.save()

    def _undo_disabled(
        self, stores: list[RbxStorage], active_rules: set[str], report: ApplyReport
    ) -> None:
        """Put back everything whose rule is off, recorded in the ledger or not."""
        rules_changed = active_rules != self._settled_rules
        for store in stores:
            try:
                self._restore_disabled(store, active_rules, report)
                if rules_changed:
                    report.restored += self._drop_unrecorded(store, active_rules)
            except Exception as exc:
                report.restore_failed += 1
                log_buffer.log(
                    'Cache', f'Restoring disabled rules failed: {type(exc).__name__}: {exc}'
                )
        if not report.restore_failed:
            self._settled_rules = active_rules

    def _restore_disabled(
        self, store: RbxStorage, active_rules: set[str], report: ApplyReport
    ) -> None:
        """Undo recorded entries whose rule is no longer enabled.

        An entry is only touched while it still holds the body Fleasion wrote.
        It gets its saved original back, or is dropped when there is none so
        Roblox downloads the asset again. An entry that cannot be read or
        written now keeps its record, so the next pass tries again.
        """
        for entry_id, rec in self._ledger.records(store.db_path).items():
            if rec.rule in active_rules:
                continue
            try:
                blob = store.read_blob(entry_id)
                if blob is None and store.is_unreadable(entry_id):
                    report.restore_failed += 1
                    continue
                entry = parse_rbxh(blob) if blob else None
                written = (rec.written_md5, rec.written_size)
                if entry is not None and fingerprint(entry.body) == written:
                    original = (
                        self._ledger.backup(store.db_path, entry_id) if rec.has_backup else None
                    )
                    if original is not None:
                        done = store.replace_entry_body(entry_id, original)
                    else:
                        done = store.delete_entry(entry_id)
                    report.restored += int(done)
            except (OSError, sqlite3.Error) as exc:
                report.restore_failed += 1
                log_buffer.log(
                    'Cache', f'Could not restore {entry_id}: {type(exc).__name__}: {exc}'
                )
                continue
            self._ledger.forget(store.db_path, entry_id)

    def _drop_unrecorded(self, store: RbxStorage, active_rules: set[str]) -> int:
        """Drop removed assets that no ledger record covers; return how many.

        Older versions wrote them without a record, or closed before saving it.
        The blank body does not say which asset it replaced, so once any removal
        rule goes off all of them are dropped: Roblox downloads the originals
        again, and rules that are still on blank theirs again.
        """
        tails: list[tuple[bytes, int]] = []
        if _TEXTUREPACK_RULE not in active_rules:
            tails.append((_REMOVED_TEXTURE, 0))
        turned_off = (self._settled_rules or set()) - active_rules
        if any('|remove|' in rule for rule in turned_off) or not any(
            '|remove|' in rule for rule in active_rules
        ):
            tails.extend((body, 0) for name in _BLANK_ASSETS if (body := _bundled_empty(name)))
            solid = _solid_ktx2(bytes(_RGBA_PIXEL_BYTES))
            if solid is not None:
                # Any colour: only the single pixel at the end differs
                tails.append((solid[:-_RGBA_PIXEL_BYTES], _RGBA_PIXEL_BYTES))
        dropped = 0
        for tail, trailing in tails:
            for entry_id in store.inline_entries_ending_with(tail, trailing):
                if self._ledger.has(store.db_path, entry_id):
                    continue
                blob = store.read_blob(entry_id)
                entry = parse_rbxh(blob) if blob else None
                if entry is not None and len(entry.body) == len(tail) + trailing:
                    dropped += int(store.delete_entry(entry_id))
        return dropped

    def _texturepack_content_hashes(self, urls: dict[str, str]) -> set[str]:
        """Map TexturePack CDN hashes to KTX2 contentHashes, remembering them.

        The redirect URLs are signed and expire after about two days, so each
        resolution is stored on disk and reused for later passes.
        """
        # A blank value is a failure an older version saved, not an answer
        known = {k: v for k, v in self._load_pack_hash_map().items() if v}
        pending: dict[str, str] = {}
        for cdn_hash, url in urls.items():
            if cdn_hash in known:
                continue
            if url in self._pack_bad_links:
                self._count_pack_problem(self._pack_bad_links[url])
            else:
                pending[cdn_hash] = url
        if not pending:
            return {known[h] for h in urls if h in known}
        with ThreadPoolExecutor(_PACK_LINK_WORKERS) as pool:
            results = pool.map(self._read_pack_link, pending.values())
            for cdn_hash, (content_hash, problem, retry) in zip(pending, results, strict=True):
                if content_hash:
                    known[cdn_hash] = content_hash
                elif problem:
                    self._count_pack_problem(problem)
                    if not retry:
                        self._pack_bad_links[pending[cdn_hash]] = problem
        self._save_pack_hash_map(known)
        return {known[h] for h in urls if h in known}

    def _count_pack_problem(self, problem: str) -> None:
        self._pack_fetch_problems[problem] = self._pack_fetch_problems.get(problem, 0) + 1

    def _read_pack_link(self, url: str) -> tuple[str, str, bool]:
        """Read one TexturePack link; return (contentHash, problem, worth retrying)."""
        if self._should_stop():
            return '', '', True
        data, status = self._http_get(url, with_place=False, with_login=False)
        if data is None:
            expired = status in _EXPIRED_LINK_STATUSES
            return '', f'HTTP {status}' if status > 0 else 'no response', not expired
        body = _decompress_cdn_body(data)
        if body[:12] != KTX2_MAGIC:
            return '', f'not a KTX2 texture ({body[:8]!r})', False
        content_hash = ktx2_kvd(body).get('contentHash', '')
        return content_hash, '' if content_hash else 'texture without contentHash', False

    @staticmethod
    def _load_pack_hash_map() -> dict[str, str]:
        try:
            data = json.loads(_PACK_HASH_MAP.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}

    @staticmethod
    def _save_pack_hash_map(known: dict[str, str]) -> None:
        try:
            _PACK_HASH_MAP.parent.mkdir(parents=True, exist_ok=True)
            _PACK_HASH_MAP.write_text(json.dumps(known, indent=0, sort_keys=True), encoding='utf-8')
        except OSError as exc:
            log_buffer.log('Cache', f'Could not save TexturePack hash map: {exc}')
