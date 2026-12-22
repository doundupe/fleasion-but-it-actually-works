"""Picker for the custom sky: ready-made skies and the player's own pictures."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImageReader, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..localization import tr
from ..modifications import sky
from ..utils import log_buffer
from ..utils.threading import run_in_thread

if TYPE_CHECKING:
    from ..config.manager import ConfigManager

_THUMBNAIL = QSize(112, 84)
_CELL = QSize(136, 124)
_ROWS_SHOWN = 2
_NAME_ROLE = Qt.ItemDataRole.UserRole


def preset_labels() -> dict[str, str]:
    """Return the name shown for each ready-made sky."""
    return {
        'purple_galaxy': tr('modifications.sky_preset.purple_galaxy'),
        'blue_nebula': tr('modifications.sky_preset.blue_nebula'),
        'red_nebula': tr('modifications.sky_preset.red_nebula'),
        'starry_night': tr('modifications.sky_preset.starry_night'),
        'aurora': tr('modifications.sky_preset.aurora'),
        'vaporwave': tr('modifications.sky_preset.vaporwave'),
        'pink_clouds': tr('modifications.sky_preset.pink_clouds'),
        'purple_sunset': tr('modifications.sky_preset.purple_sunset'),
        'pastel_dusk': tr('modifications.sky_preset.pastel_dusk'),
        'golden_sunset': tr('modifications.sky_preset.golden_sunset'),
        'moonlight': tr('modifications.sky_preset.moonlight'),
        'blue_sky': tr('modifications.sky_preset.blue_sky'),
        'storm': tr('modifications.sky_preset.storm'),
        'black': tr('modifications.sky_preset.black'),
    }


def _thumbnail(path: Path | None) -> QIcon:
    """Return the middle of a face, or a plain tile for the normal sky."""
    if path is not None:
        reader = QImageReader(str(path))
        reader.setScaledSize(QSize(_THUMBNAIL.width(), _THUMBNAIL.width()))
        image = reader.read()
        if not image.isNull():
            top = (image.height() - _THUMBNAIL.height()) // 2
            cut = image.copy(0, top, _THUMBNAIL.width(), _THUMBNAIL.height())
            return QIcon(QPixmap.fromImage(cut))
    tile = QPixmap(_THUMBNAIL)
    tile.fill(QColor(120, 160, 205))
    return QIcon(tile)


class SkyPicker(QWidget):
    """Lets the player choose one sky; ``sky_chosen`` carries its name."""

    sky_chosen = pyqtSignal(str)
    _import_done = pyqtSignal(str, str)

    def __init__(self, config: ConfigManager | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 8)

        self._list = QListWidget()
        self._list.setViewMode(QListView.ViewMode.IconMode)
        self._list.setResizeMode(QListView.ResizeMode.Adjust)
        self._list.setMovement(QListView.Movement.Static)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setIconSize(_THUMBNAIL)
        self._list.setGridSize(_CELL)
        self._list.setWordWrap(True)
        self._list.setFixedHeight(_CELL.height() * _ROWS_SHOWN + 8)
        layout.addWidget(self._list)

        controls = QHBoxLayout()
        self._own_button = QPushButton(tr('modifications.sky.use_own_picture'))
        self._own_button.clicked.connect(self._on_own_picture)
        controls.addWidget(self._own_button)
        self._in_games = QCheckBox(tr('modifications.sky.replace_game_skies'))
        self._in_games.setChecked(config is None or config.custom_sky_in_games)
        self._in_games.toggled.connect(self._on_in_games)
        # Games' own skies are replaced through the cache, which only Windows has
        self._in_games.setVisible(config is not None and config.uses_cache_injection)
        controls.addWidget(self._in_games)
        controls.addStretch()
        layout.addLayout(controls)

        hint = QLabel(tr('modifications.sky.hint'))
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._fill(config.custom_sky if config is not None else '')
        self._list.itemClicked.connect(self._on_item)
        self._list.itemActivated.connect(self._on_item)
        self._import_done.connect(self._on_import_done)

    def _fill(self, chosen: str) -> None:
        self._list.clear()
        self._add('', tr('modifications.sky.normal'), None)
        labels = preset_labels()
        for name in sky.PRESETS:
            self._add(name, labels[name], sky.preset_thumbnail(name))
        for name, picture in sky.own_skies().items():
            self._add(name, tr('modifications.sky.my_picture'), picture)
        self._select(chosen)

    def _add(self, name: str, label: str, picture: Path | None) -> None:
        item = QListWidgetItem(_thumbnail(picture), label)
        item.setData(_NAME_ROLE, name)
        self._list.addItem(item)

    def _select(self, name: str) -> None:
        for row in range(self._list.count()):
            item = self._list.item(row)
            if item is not None and item.data(_NAME_ROLE) == name:
                self._list.setCurrentItem(item)
                return
        self._list.setCurrentRow(0)

    def _on_item(self, item: QListWidgetItem) -> None:
        self._choose(str(item.data(_NAME_ROLE)))

    def _choose(self, name: str) -> None:
        if self._config is not None:
            if self._config.custom_sky == name:
                # A double click reports the same item twice
                return
            self._config.custom_sky = name
        self.sky_chosen.emit(name)

    def _on_in_games(self, checked: bool) -> None:
        if self._config is not None:
            self._config.custom_sky_in_games = checked

    def _on_own_picture(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr('modifications.sky.use_own_picture'),
            '',
            tr('modifications.filter.image_files'),
        )
        if path:
            self._own_button.setEnabled(False)
            self._import(Path(path))

    @run_in_thread
    def _import(self, path: Path) -> None:
        name, problem = '', ''
        try:
            name = sky.import_picture(path)
        except (OSError, ValueError) as exc:
            log_buffer.log('Modifications', f'Could not use {path.name} as a sky: {exc}')
            problem = str(exc)
        try:
            self._import_done.emit(name, problem)
        except RuntimeError:
            # The window was closed meanwhile
            return

    def _on_import_done(self, name: str, problem: str) -> None:
        self._own_button.setEnabled(True)
        if not name:
            QMessageBox.warning(
                self,
                tr('modifications.sky.use_own_picture'),
                tr('modifications.sky.cannot_open', error=problem),
            )
            return
        self._fill(name)
        self._choose(name)
