"""FastFlags carried by replacer configs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from fleasion.config.fast_flags import ALLOWLISTED_FLAGS, normalize_fast_flags
from fleasion.gui.config_fast_flags_dialog import format_flags, parse_flags
from fleasion.modifications.fflag_manager import FastFlagManager
from fleasion.modifications.manager import ModificationManager

if TYPE_CHECKING:
    from pathlib import Path

VOXEL = 'DFFlagDebugPauseVoxelizer'
FRM = 'DFIntDebugFRMQualityLevelOverride'
MSAA = 'FIntDebugForceMSAASamples'


def test_normalize_keeps_only_allowlisted_flags_as_strings() -> None:
    assert {VOXEL, FRM, MSAA} <= ALLOWLISTED_FLAGS
    raw = {VOXEL: True, FRM: 1, MSAA: '4', 'FFlagSomethingElse': 'True', 'DFIntTaskSchedulerTargetFps': 999}
    assert normalize_fast_flags(raw) == {VOXEL: 'True', FRM: '1', MSAA: '4'}
    assert normalize_fast_flags(['not', 'a', 'dict']) == {}
    assert normalize_fast_flags({VOXEL: '', FRM: None}) == {}


def test_parse_flags_reads_lines_and_json() -> None:
    flags, rejected = parse_flags(f'# comment\n{VOXEL} = True\n"{FRM}": "1",\nFFlagNope = 1\n')
    assert flags == {VOXEL: 'True', FRM: '1'}
    assert rejected == ['FFlagNope']
    assert parse_flags(json.dumps({MSAA: 4})) == ({MSAA: '4'}, [])
    assert parse_flags(format_flags({VOXEL: 'True', MSAA: '4'})) == ({VOXEL: 'True', MSAA: '4'}, [])


def _bare_manager(tmp_path: Path, roblox_dir: Path) -> ModificationManager:
    import threading

    manager = ModificationManager.__new__(ModificationManager)
    manager._data = {}
    manager._fs_lock = threading.Lock()
    manager._config_fast_flags_synced = False
    manager.fflag_manager = FastFlagManager([roblox_dir], tmp_path / 'stash')
    manager._unlock_managed_files_locked = lambda: None
    manager._protect_managed_files_locked = lambda: None
    manager._record_permission_denied_dir = lambda _d: None
    manager._save_json = lambda: None
    return manager


def _settings(roblox_dir: Path) -> dict[str, str] | None:
    path = roblox_dir / 'ClientSettings' / 'ClientAppSettings.json'
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def test_config_flags_apply_merge_and_restore(tmp_path: Path) -> None:
    roblox_dir = tmp_path / 'Roblox' / 'Versions' / 'version-1'
    roblox_dir.mkdir(parents=True)
    original = {'FFlagUserOwnFlag': 'True'}
    (roblox_dir / 'ClientSettings').mkdir()
    (roblox_dir / 'ClientSettings' / 'ClientAppSettings.json').write_text(json.dumps(original), encoding='utf-8')
    manager = _bare_manager(tmp_path, roblox_dir)

    # Nothing to do with no config flags and nothing written
    assert manager.set_config_fast_flags({}) is False
    assert _settings(roblox_dir) == original

    assert manager.set_config_fast_flags({VOXEL: 'True', MSAA: '4'}) is True
    written = _settings(roblox_dir)
    assert written is not None
    assert written[VOXEL] == 'True'
    assert written[MSAA] == '4'

    # Unchanged flags are not rewritten
    assert manager.set_config_fast_flags({VOXEL: 'True', MSAA: '4'}) is False

    # Modifications-tab presets win over config flags
    manager._data.update({'fast_flags_enabled': True, 'fast_flags': {'msaa': '8x'}})
    assert manager.set_config_fast_flags({VOXEL: 'True', MSAA: '2'}) is True
    written = _settings(roblox_dir)
    assert written is not None
    assert written[MSAA] == '8'
    assert written[VOXEL] == 'True'

    # Turning the presets off keeps the config's flags
    manager.fast_flags_enabled = False
    written = _settings(roblox_dir)
    assert written is not None
    assert written[VOXEL] == 'True'
    assert written[MSAA] == '2'

    # Disabling the config puts the user's own file back
    assert manager.set_config_fast_flags({}) is True
    assert _settings(roblox_dir) == original


def test_flags_already_in_the_file_go_off_with_the_config(tmp_path: Path) -> None:
    roblox_dir = tmp_path / 'Roblox' / 'Versions' / 'version-1'
    (roblox_dir / 'ClientSettings').mkdir(parents=True)
    # The config's flags copied in by hand, next to the user's own
    by_hand = {VOXEL: True, MSAA: '2', 'FFlagUserOwnFlag': 'True'}
    (roblox_dir / 'ClientSettings' / 'ClientAppSettings.json').write_text(
        json.dumps(by_hand), encoding='utf-8'
    )
    manager = _bare_manager(tmp_path, roblox_dir)

    assert manager.set_config_fast_flags({VOXEL: 'True', MSAA: '4'}) is True
    assert manager.set_config_fast_flags({}) is True

    # A different value was the user's choice, so it stays
    assert _settings(roblox_dir) == {MSAA: '2', 'FFlagUserOwnFlag': 'True'}
