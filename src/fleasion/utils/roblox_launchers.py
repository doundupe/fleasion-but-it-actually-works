"""Find custom Roblox launchers and keep Fleasion's FastFlags in their settings.

Bloxstrap and its forks (Fishstrap, Voidstrap, Froststrap and so on) and the
WEAO web launcher install their own copy of Roblox, away from
``%LocalAppData%\\Roblox\\Versions``. Each launch they also rewrite that copy's
``ClientAppSettings.json`` from their own FastFlag store. Fleasion therefore
has to find their installs and put its flags in the launcher's own store, or a
launch wipes them.

Asset replacements need none of this: every launcher's Roblox shares the
``%LocalAppData%\\Roblox`` cache that Fleasion edits.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from .paths import CONFIG_DIR, CONFIG_FILE, LOCAL_APPDATA, ROBLOX_PROCESS

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

log = logging.getLogger(__name__)

CUSTOM_ROBLOX_PATH_KEY = 'custom_roblox_path'
LEDGER_FILE = CONFIG_DIR / 'launcher_fflags.json'

# Folder names Bloxstrap-family launchers keep next to their Roblox copy that
# never hold an install, skipped to keep the scan cheap
_SKIP_DIRS = frozenset(
    {
        'modifications',
        'logs',
        'downloads',
        'localstorage',
        'customthemes',
        'ebwebview',
        'cache',
        'integrations',
    }
)
_SCAN_DEPTH = 3


class FlagFormat(StrEnum):
    """How a launcher stores FastFlags."""

    # A flat ``{name: value}`` ClientAppSettings.json the launcher copies into Roblox
    CLIENT_APP_SETTINGS = 'client_app_settings'
    # The ``fflags`` object inside the WEAO web launcher's configuration.json
    WEBLAUNCHER = 'weblauncher'


@dataclass(frozen=True, slots=True)
class RobloxLauncher:
    """One installed custom launcher."""

    name: str
    root: Path
    install_dirs: tuple[Path, ...]
    flag_store: Path
    flag_format: FlagFormat


def roaming_appdata() -> Path:
    # Derived from LOCAL_APPDATA so an elevated Fleasion still looks at the
    # signed-in user's folders
    sibling = LOCAL_APPDATA.parent / 'Roaming'
    if sibling.is_dir():
        return sibling
    return Path(os.environ.get('APPDATA', str(sibling)))


def _has_player(folder: Path) -> bool:
    try:
        return (folder / ROBLOX_PROCESS).is_file()
    except OSError:
        return False


def _scan_installs(root: Path, depth: int = _SCAN_DEPTH) -> list[Path]:
    """Return folders under *root* holding a Roblox player, newest first."""
    found: list[Path] = []

    def _walk(folder: Path, level: int) -> None:
        try:
            children = [child for child in folder.iterdir() if child.is_dir()]
        except OSError:
            return
        for child in children:
            if child.name.lower() in _SKIP_DIRS:
                continue
            if _has_player(child):
                found.append(child)
            elif level < depth:
                _walk(child, level + 1)

    if root.is_dir():
        _walk(root, 1)

    def _mtime(path: Path) -> float:
        try:
            return (path / ROBLOX_PROCESS).stat().st_mtime
        except OSError:
            return 0.0

    return sorted(found, key=_mtime, reverse=True)


def _looks_like_strap(folder: Path) -> bool:
    return any(
        (folder / marker).exists()
        for marker in ('Settings.json', 'Modifications', 'Versions', 'Roblox')
    )


def _strap_launchers(scan_installs: bool = True) -> list[RobloxLauncher]:
    """Bloxstrap and every fork, found by their shared ``*strap`` folder layout."""
    launchers: list[RobloxLauncher] = []
    try:
        candidates = sorted(LOCAL_APPDATA.iterdir())
    except OSError:
        return launchers
    for folder in candidates:
        if not folder.is_dir() or not folder.name.lower().endswith('strap'):
            continue
        if not _looks_like_strap(folder):
            continue
        launchers.append(
            RobloxLauncher(
                name=folder.name,
                root=folder,
                install_dirs=tuple(_scan_installs(folder)) if scan_installs else (),
                flag_store=folder / 'Modifications' / 'ClientSettings' / 'ClientAppSettings.json',
                flag_format=FlagFormat.CLIENT_APP_SETTINGS,
            )
        )
    return launchers


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding='utf-8-sig'))
    except OSError, ValueError:
        return None
    return cast('dict[str, Any]', payload) if isinstance(payload, dict) else None


def _weblauncher() -> RobloxLauncher | None:
    """The WEAO web launcher (``%AppData%\\weblauncher``)."""
    core = roaming_appdata() / 'weblauncher' / 'core'
    config = core / 'configuration.json'
    if not config.is_file():
        return None
    installs: list[Path] = []
    client = (_read_json_object(config) or {}).get('client')
    if isinstance(client, dict):
        client = cast('dict[str, Any]', client)
        for key in ('roblox_path', 'versions_dir'):
            value = client.get(key)
            if isinstance(value, str) and value.strip():
                folder = Path(value.strip())
                if _has_player(folder):
                    installs.append(folder)
    installs.extend(_scan_installs(core / 'roblox', 1))
    return RobloxLauncher(
        name='WEAO Web Launcher',
        root=core.parent,
        install_dirs=tuple(_unique(installs)),
        flag_store=config,
        flag_format=FlagFormat.WEBLAUNCHER,
    )


def _unique(paths: Iterable[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = os.path.normcase(os.path.normpath(str(path)))
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def find_launchers(*, scan_installs: bool = True) -> list[RobloxLauncher]:
    """Return the custom Roblox launchers installed for this user (Windows only)."""
    if sys.platform != 'win32':
        return []
    launchers = _strap_launchers(scan_installs)
    web = _weblauncher()
    if web is not None:
        launchers.append(web)
    return launchers


def launcher_install_dirs() -> list[Path]:
    """Roblox installs owned by custom launchers."""
    return _unique(path for launcher in find_launchers() for path in launcher.install_dirs)


def is_launcher_install_dir(path: Path) -> bool:
    """Whether *path* is a Roblox copy that a custom launcher manages."""
    key = os.path.normcase(os.path.normpath(str(path)))
    return any(
        key.startswith(os.path.normcase(os.path.normpath(str(launcher.root))) + os.sep)
        for launcher in find_launchers(scan_installs=False)
    )


# Custom Roblox path


def custom_roblox_path() -> str:
    """The Roblox path the user set in Settings, or ''."""
    settings = _read_json_object(CONFIG_FILE) or {}
    value = settings.get(CUSTOM_ROBLOX_PATH_KEY, '')
    return value.strip() if isinstance(value, str) else ''


def resolve_roblox_path(raw: str) -> list[Path]:
    """Turn a user-given path into Roblox install folders.

    Accepts the player exe itself, the folder holding it, or a folder above
    it such as a launcher's ``Versions`` folder.
    """
    raw = raw.strip().strip('"')
    if not raw:
        return []
    path = Path(os.path.expandvars(raw)).expanduser()
    if path.name.lower() == ROBLOX_PROCESS.lower():
        path = path.parent
    if _has_player(path):
        return [path]
    return _scan_installs(path)


def custom_roblox_dirs() -> list[Path]:
    """Install folders from the custom Roblox path setting."""
    return resolve_roblox_path(custom_roblox_path())


# FastFlag sync


def _flag_value(value: str) -> str:
    """A value in the web launcher's own style, which writes booleans in lowercase."""
    lowered = value.lower()
    return lowered if lowered in {'true', 'false'} else value


class LauncherFlagSync:
    """Merge Fleasion's FastFlags into launcher stores, and take them out again.

    A ledger records each flag's value before Fleasion first set it, so a flag
    Fleasion no longer wants goes back to what the user had, and a flag the
    user changed since is left alone.
    """

    def __init__(self, ledger_file: Path | None = None) -> None:
        self._ledger_file = LEDGER_FILE if ledger_file is None else ledger_file

    def _load_ledger(self) -> dict[str, dict[str, dict[str, Any]]]:
        payload = _read_json_object(self._ledger_file) or {}
        return cast('dict[str, dict[str, dict[str, Any]]]', payload)

    def _save_ledger(self, ledger: Mapping[str, Mapping[str, Any]]) -> None:
        live = {store: flags for store, flags in ledger.items() if flags}
        try:
            if not live:
                self._ledger_file.unlink(missing_ok=True)
                return
            self._ledger_file.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(self._ledger_file, live)
        except OSError as exc:
            log.warning('Could not save launcher FastFlag ledger: %s', exc)

    def sync(
        self,
        flags: Mapping[str, str],
        launchers: Iterable[RobloxLauncher] | None = None,
    ) -> list[str]:
        """Make every launcher's store carry *flags*; return the launchers changed.

        An empty *flags* takes all of Fleasion's flags back out.
        """
        ledger = self._load_ledger()
        changed: list[str] = []
        for launcher in find_launchers() if launchers is None else launchers:
            try:
                if self._sync_one(launcher, flags, ledger):
                    changed.append(launcher.name)
            except OSError as exc:
                log.warning('Could not update %s FastFlags: %s', launcher.name, exc)
        self._save_ledger(ledger)
        return changed

    def _sync_one(
        self,
        launcher: RobloxLauncher,
        flags: Mapping[str, str],
        ledger: dict[str, dict[str, dict[str, Any]]],
    ) -> bool:
        store_key = str(launcher.flag_store)
        records = ledger.setdefault(store_key, {})
        if not flags and not records:
            return False

        document: dict[str, Any]
        if launcher.flag_format is FlagFormat.WEBLAUNCHER:
            loaded = _read_json_object(launcher.flag_store)
            if loaded is None:
                return False
            document = loaded
            current_raw = document.get('fflags')
            current = cast('dict[str, Any]', current_raw) if isinstance(current_raw, dict) else {}
            wanted = {name: _flag_value(value) for name, value in flags.items()}
        else:
            if not launcher.root.is_dir():
                return False
            document = _read_json_object(launcher.flag_store) or {}
            current = document
            wanted = dict(flags)

        before = dict(current)

        # Flags Fleasion set before but no longer wants go back to the user's value
        for name in [name for name in records if name not in wanted]:
            record = records.pop(name)
            if current.get(name) != record.get('written'):
                continue  # Changed since; the user's value wins
            if record.get('had'):
                current[name] = record.get('original')
            else:
                current.pop(name, None)

        for name, value in wanted.items():
            record = records.get(name)
            if record is None:
                records[name] = {
                    'had': name in current,
                    'original': current.get(name),
                    'written': value,
                }
            else:
                record['written'] = value
            current[name] = value

        if current == before:
            return False
        if launcher.flag_format is FlagFormat.WEBLAUNCHER:
            document['fflags'] = current
        launcher.flag_store.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(launcher.flag_store, document)
        return True

    def store_signature(self) -> tuple[tuple[str, int], ...]:
        """Modification times of every launcher store, to notice a launcher rewriting one."""
        signature: list[tuple[str, int]] = []
        for launcher in find_launchers(scan_installs=False):
            try:
                stamp = launcher.flag_store.stat().st_mtime_ns
            except OSError:
                stamp = 0
            signature.append((str(launcher.flag_store), stamp))
        return tuple(signature)


def _write_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f'.{path.name}.fleasion-{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        if path.exists():
            os.chmod(path, 0o666)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def describe_launchers(launchers: Iterable[RobloxLauncher]) -> str:
    """One log line naming each launcher and its Roblox copies."""
    parts = [
        f'{launcher.name} ({len(launcher.install_dirs)} Roblox install'
        f'{"" if len(launcher.install_dirs) == 1 else "s"})'
        for launcher in launchers
    ]
    return ', '.join(parts) if parts else 'none'
