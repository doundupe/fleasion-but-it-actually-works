"""Custom launcher detection, the custom Roblox path, and launcher FastFlag sync."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from fleasion.utils import roblox_dirs, roblox_launchers
from fleasion.utils.roblox_launchers import (
    FlagFormat,
    LauncherFlagSync,
    find_launchers,
    resolve_roblox_path,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    not __import__('sys').platform.startswith('win'), reason='Windows launchers'
)


def _install(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / 'RobloxPlayerBeta.exe').write_bytes(b'MZ')
    return folder


@pytest.fixture
def appdata() -> tuple[Path, Path]:
    local = roblox_launchers.LOCAL_APPDATA
    roaming = roblox_launchers.roaming_appdata()
    local.mkdir(parents=True, exist_ok=True)
    roaming.mkdir(parents=True, exist_ok=True)
    return local, roaming


def test_finds_strap_forks_and_their_installs(appdata: tuple[Path, Path]) -> None:
    local, _roaming = appdata
    bloxstrap = local / 'Bloxstrap'
    old_layout = _install(bloxstrap / 'Versions' / 'version-abc')
    new_layout = _install(bloxstrap / 'Roblox' / 'Player')
    (local / 'Fishstrap' / 'Modifications').mkdir(parents=True)
    (local / 'NotALauncherstrap').mkdir()  # No launcher files inside
    (local / 'Roblox').mkdir()

    launchers = {launcher.name: launcher for launcher in find_launchers()}

    assert set(launchers) == {'Bloxstrap', 'Fishstrap'}
    assert set(launchers['Bloxstrap'].install_dirs) == {old_layout, new_layout}
    assert launchers['Bloxstrap'].flag_store == (
        bloxstrap / 'Modifications' / 'ClientSettings' / 'ClientAppSettings.json'
    )
    assert launchers['Fishstrap'].install_dirs == ()


def test_finds_weblauncher_from_its_configuration(appdata: tuple[Path, Path]) -> None:
    _local, roaming = appdata
    core = roaming / 'weblauncher' / 'core'
    install = _install(core / 'roblox' / 'version-def')
    (core / 'configuration.json').write_text(
        json.dumps({'client': {'roblox_path': str(install)}, 'fflags': {}}), encoding='utf-8'
    )

    [launcher] = find_launchers()

    assert launcher.flag_format is FlagFormat.WEBLAUNCHER
    assert launcher.install_dirs == (install,)


def test_launcher_installs_join_roblox_discovery(appdata: tuple[Path, Path]) -> None:
    local, _roaming = appdata
    install = _install(local / 'Voidstrap' / 'Versions' / 'version-1')

    assert install in roblox_dirs.load_saved_roblox_dirs()


def test_custom_path_accepts_exe_folder_or_parent(tmp_path: Path) -> None:
    install = _install(tmp_path / 'MyRoblox' / 'version-9')

    assert resolve_roblox_path(str(install / 'RobloxPlayerBeta.exe')) == [install]
    assert resolve_roblox_path(f'"{install}"') == [install]
    assert resolve_roblox_path(str(tmp_path / 'MyRoblox')) == [install]
    assert resolve_roblox_path(str(tmp_path / 'nowhere')) == []
    assert resolve_roblox_path('') == []


def test_custom_path_setting_joins_discovery(tmp_path: Path) -> None:
    install = _install(tmp_path / 'Custom' / 'Roblox')
    roblox_launchers.CONFIG_FILE.write_text(
        json.dumps({'custom_roblox_path': str(install)}), encoding='utf-8'
    )

    assert roblox_dirs.load_saved_roblox_dirs()[0] == install


def test_sync_merges_and_restores_strap_flags(appdata: tuple[Path, Path]) -> None:
    local, _roaming = appdata
    store = local / 'Fishstrap' / 'Modifications' / 'ClientSettings' / 'ClientAppSettings.json'
    store.parent.mkdir(parents=True)
    store.write_text(json.dumps({'FFlagUserOwn': 'True', 'DFIntShared': '1'}), encoding='utf-8')
    sync = LauncherFlagSync()

    assert sync.sync({'DFIntShared': '4', 'FFlagFleasion': 'True'}) == ['Fishstrap']
    assert json.loads(store.read_text(encoding='utf-8')) == {
        'FFlagUserOwn': 'True',
        'DFIntShared': '4',
        'FFlagFleasion': 'True',
    }
    assert sync.sync({'DFIntShared': '4', 'FFlagFleasion': 'True'}) == []

    # Dropping a flag puts back the user's value; the user's own flags stay
    sync.sync({'FFlagFleasion': 'True'})
    assert json.loads(store.read_text(encoding='utf-8'))['DFIntShared'] == '1'

    sync.sync({})
    assert json.loads(store.read_text(encoding='utf-8')) == {
        'FFlagUserOwn': 'True',
        'DFIntShared': '1',
    }
    assert not roblox_launchers.LEDGER_FILE.exists()


def test_sync_leaves_flags_the_user_changed(appdata: tuple[Path, Path]) -> None:
    local, _roaming = appdata
    store = local / 'Bloxstrap' / 'Modifications' / 'ClientSettings' / 'ClientAppSettings.json'
    store.parent.mkdir(parents=True)
    sync = LauncherFlagSync()
    sync.sync({'FFlagFleasion': 'True'})
    store.write_text(json.dumps({'FFlagFleasion': 'False'}), encoding='utf-8')

    sync.sync({})

    assert json.loads(store.read_text(encoding='utf-8')) == {'FFlagFleasion': 'False'}


def test_sync_writes_weblauncher_style_flags(appdata: tuple[Path, Path]) -> None:
    _local, roaming = appdata
    config = roaming / 'weblauncher' / 'core' / 'configuration.json'
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {'theme': {'bg': '#161616'}, 'fflags': {'FFlagDebugGraphicsPreferD3D11': 'true'}}
        ),
        encoding='utf-8',
    )
    sync = LauncherFlagSync()

    sync.sync({'DFFlagDebugPauseVoxelizer': 'True', 'FIntDebugForceMSAASamples': '4'})
    payload = json.loads(config.read_text(encoding='utf-8'))
    assert payload['theme'] == {'bg': '#161616'}
    assert payload['fflags'] == {
        'FFlagDebugGraphicsPreferD3D11': 'true',
        'DFFlagDebugPauseVoxelizer': 'true',
        'FIntDebugForceMSAASamples': '4',
    }

    sync.sync({})
    assert json.loads(config.read_text(encoding='utf-8'))['fflags'] == {
        'FFlagDebugGraphicsPreferD3D11': 'true'
    }
