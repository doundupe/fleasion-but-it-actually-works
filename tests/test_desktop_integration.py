"""The start-menu shortcut opens Fleasion without a terminal window."""

from __future__ import annotations

import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from fleasion.utils import desktop_integration

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ('platform', 'installed', 'expected'),
    [
        ('win32', ('uv.exe', 'uvw.exe'), 'uvw.exe'),
        ('win32', ('uv.exe',), 'uv.exe'),
        ('darwin', ('uv.exe', 'uvw.exe'), 'uv.exe'),
    ],
)
def test_source_launch_uses_the_windowless_uv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    installed: tuple[str, ...],
    expected: str,
) -> None:
    for name in installed:
        (tmp_path / name).touch()
    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(sys, 'frozen', False, raising=False)
    monkeypatch.setattr(shutil, 'which', lambda _name: str(tmp_path / 'uv.exe'))

    command, project, _ = desktop_integration._launch_command()

    assert command == [
        str((tmp_path / expected).resolve()),
        '--project',
        str(project),
        'run',
        'fleasion',
    ]
