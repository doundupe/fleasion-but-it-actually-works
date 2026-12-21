"""Editor for the FastFlags a replacer config carries."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from ..config.fast_flags import ALLOWLISTED_FLAGS, normalize_fast_flags
from ..localization import tr
from ..utils.roblox_dirs import load_saved_roblox_dirs

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget

    from ..config.manager import ConfigManager

_CLIENT_SETTINGS = ('ClientSettings', 'ClientAppSettings.json')
_EXAMPLE_FLAG = 'DFFlagDebugPauseVoxelizer'


def format_flags(flags: dict[str, str]) -> str:
    """One ``Name = Value`` line per flag."""
    return '\n'.join(f'{name} = {value}' for name, value in flags.items())


def parse_flags(text: str) -> tuple[dict[str, str], list[str]]:
    """Read ``Name = Value`` lines or a JSON object; return the kept flags and rejected names."""
    raw: dict[str, object] = {}
    stripped = text.strip()
    if stripped.startswith('{'):
        try:
            loaded: Any = json.loads(stripped)
        except ValueError:
            loaded = None
        if isinstance(loaded, dict):
            raw = {str(k): v for k, v in cast('dict[Any, object]', loaded).items()}
    if not raw:
        for raw_line in text.splitlines():
            line = raw_line.strip().rstrip(',')
            if not line or line.startswith('#'):
                continue
            sep = '=' if '=' in line else ':'
            name, _, value = line.partition(sep)
            raw[name.strip().strip('"')] = value.strip().strip('"')
    rejected = [name for name in raw if name not in ALLOWLISTED_FLAGS]
    return normalize_fast_flags(raw), rejected


def current_roblox_flags() -> dict[str, str]:
    """Allowlisted flags in the ClientAppSettings.json of the detected Roblox folders."""
    flags: dict[str, str] = {}
    for roblox_dir in load_saved_roblox_dirs():
        path = roblox_dir.joinpath(*_CLIENT_SETTINGS)
        try:
            flags.update(normalize_fast_flags(json.loads(path.read_text(encoding='utf-8'))))
        except OSError, ValueError:
            continue
    return flags


class ConfigFastFlagsDialog(QDialog):
    """Edit the FastFlags a config applies while it is enabled."""

    def __init__(
        self, config_manager: ConfigManager, config_name: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._config_manager = config_manager
        self._config_name = config_name
        self.setWindowTitle(tr('replacer.fast_flags.title', name=config_name))
        self.resize(560, 360)

        layout = QVBoxLayout(self)
        info = QLabel(tr('replacer.fast_flags.info'))
        info.setWordWrap(True)
        layout.addWidget(info)

        self._editor = QPlainTextEdit()
        # A flag name is not translatable text
        self._editor.setPlaceholderText(format_flags({_EXAMPLE_FLAG: 'True'}))
        self._editor.setPlainText(format_flags(config_manager.get_config_fast_flags(config_name)))
        layout.addWidget(self._editor)

        buttons = QHBoxLayout()
        copy_btn = QPushButton(tr('replacer.fast_flags.copy_from_roblox'))
        copy_btn.setToolTip(tr('replacer.fast_flags.copy_from_roblox_tooltip'))
        copy_btn.clicked.connect(self._copy_from_roblox)
        buttons.addWidget(copy_btn)
        buttons.addStretch()
        save_btn = QPushButton(tr('replacer.fast_flags.save'))
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._save)
        buttons.addWidget(save_btn)
        cancel_btn = QPushButton(tr('ui.gui.replacer_config.cancel'))
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        layout.addLayout(buttons)

    def _copy_from_roblox(self) -> None:
        flags, _ = parse_flags(self._editor.toPlainText())
        flags.update(current_roblox_flags())
        self._editor.setPlainText(format_flags(flags))

    def _save(self) -> None:
        flags, rejected = parse_flags(self._editor.toPlainText())
        if rejected:
            QMessageBox.warning(
                self,
                tr('replacer.fast_flags.rejected_title'),
                tr('replacer.fast_flags.rejected', names=', '.join(rejected)),
            )
            self._editor.setPlainText(format_flags(flags))
            return
        self._config_manager.set_config_fast_flags(self._config_name, flags)
        self.accept()
