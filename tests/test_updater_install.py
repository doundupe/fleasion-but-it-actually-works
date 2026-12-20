"""In-place update install: release asset selection, verification and file swap."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from packaging.version import Version

from fleasion.utils import update_resolver, updater
from fleasion.utils.update_resolver import ReleaseCandidate, UpdateResolver

if TYPE_CHECKING:
    from pathlib import Path

    from pytest import MonkeyPatch


def _release(**fields: object) -> ReleaseCandidate:
    values: dict[str, object] = {
        'version': Version('9.0.0'),
        'tag': 'v9.0.0',
        'html_url': 'https://github.com/o/r/releases/tag/v9.0.0',
    }
    values.update(fields)
    return ReleaseCandidate(**values)  # pyright: ignore[reportArgumentType]


def test_resolver_picks_the_windows_build_asset(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(update_resolver, 'platform_asset_suffix', lambda: '-Windows.exe')
    resolver = UpdateResolver('1.0.0', 'https://github.com/o/r')
    release = {
        'tag_name': 'v1.1.0',
        'html_url': 'https://github.com/o/r/releases/tag/v1.1.0',
        'body': 'Notes',
        'assets': [
            {'name': 'Fleasion-v1.1.0-Linux', 'browser_download_url': 'https://github.com/a'},
            {
                'name': 'Fleasion-v1.1.0-Windows.exe',
                'browser_download_url': 'https://github.com/o/r/releases/download/v1.1.0/x.exe',
                'size': 123,
                'digest': 'sha256:ab',
            },
        ],
    }

    selected = resolver.select_update(release)

    assert selected is not None
    assert selected.asset_url.endswith('/x.exe')
    assert (selected.asset_size, selected.asset_digest, selected.notes) == (
        123,
        'sha256:ab',
        'Notes',
    )


def test_resolver_ignores_assets_hosted_off_github(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr(update_resolver, 'platform_asset_suffix', lambda: '-Windows.exe')
    resolver = UpdateResolver('1.0.0', 'https://github.com/o/r')
    release = {
        'tag_name': 'v1.1.0',
        'assets': [{'name': 'F-Windows.exe', 'browser_download_url': 'https://evil.example/x.exe'}],
    }

    selected = resolver.select_update(release)

    assert selected is not None
    assert selected.asset_url == ''


def test_verify_download_checks_size_header_and_digest(tmp_path: Path) -> None:
    body = b'MZ' + b'\0' * 30
    path = tmp_path / 'new.exe'
    path.write_bytes(body)
    good = 'sha256:' + hashlib.sha256(body).hexdigest()

    assert updater.verify_download(path, _release(asset_size=len(body), asset_digest=good)) is None
    assert updater.verify_download(path, _release(asset_size=len(body) + 1)) is not None
    assert updater.verify_download(path, _release(asset_digest='sha256:' + '0' * 64)) is not None
    path.write_bytes(b'<html>' + b'\0' * 26)
    assert updater.verify_download(path, _release()) is not None


def test_swap_and_roll_back_keep_exactly_one_runnable_exe(tmp_path: Path) -> None:
    exe = tmp_path / 'Fleasion.exe'
    exe.write_bytes(b'MZ-old')
    staged = tmp_path / '.Fleasion.exe.update.part'
    staged.write_bytes(b'MZ-new')

    old = updater.swap_in_update(exe, staged)

    assert exe.read_bytes() == b'MZ-new'
    assert old.read_bytes() == b'MZ-old'
    assert not staged.exists()

    updater.roll_back_update(exe, old)

    assert exe.read_bytes() == b'MZ-old'
    assert not old.exists()
    assert (tmp_path / 'Fleasion.exe.failed').read_bytes() == b'MZ-new'
