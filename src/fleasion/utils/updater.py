"""Qt integration for the GitHub updater: periodic checks, a prompt, in-place install."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
)

from ..localization import tr
from . import log_buffer
from .metadata import APP_REPO, APP_VERSION
from .update_resolver import ReleaseCandidate, UpdateResolver

if TYPE_CHECKING:
    from collections.abc import Callable

    from PyQt6.QtWidgets import QWidget

# How often a running Fleasion looks for a newer release
UPDATE_POLL_INTERVAL_MS = 30 * 60 * 1000
_DOWNLOAD_CHUNK = 1 << 20
_NOTES_MAX_CHARS = 4000
# A cold one-file start unpacks ~80 MB before Python runs
_SELF_TEST_TIMEOUT = 120.0


class QtUpdateChecker(QObject):
    """Run an owned update resolver off-thread and emit results through Qt."""

    found = pyqtSignal(str, str)  # (tag, html_url)
    found_release = pyqtSignal(object)  # ReleaseCandidate
    finished = pyqtSignal()

    def __init__(self, resolver: UpdateResolver | None = None) -> None:
        super().__init__()
        self.resolver = resolver if resolver is not None else UpdateResolver(APP_VERSION, APP_REPO)
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        try:
            selected = self.resolver.check()
            if selected is not None:
                self.found.emit(selected.tag, selected.html_url)
                self.found_release.emit(selected)
        finally:
            self.finished.emit()

    def start(self) -> None:
        """Start a non-blocking update check unless one is already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()


# --------------------------------------------------------------------------- #
# In-place install                                                             #
# --------------------------------------------------------------------------- #


def running_executable() -> Path | None:
    """Return the packaged Fleasion executable, or None when running from source."""
    if not getattr(sys, 'frozen', False) or sys.platform != 'win32':
        return None
    return Path(sys.executable).resolve()


def can_install_in_place(release: ReleaseCandidate) -> bool:
    """Whether this release can replace the running executable directly."""
    return running_executable() is not None and bool(release.asset_url)


def _staging_paths(exe: Path) -> tuple[Path, Path, Path]:
    """Return the download, previous-version and failed-version paths next to ``exe``."""
    return (
        exe.with_name(f'{exe.stem}.update{exe.suffix}'),
        exe.with_name(f'{exe.name}.old'),
        exe.with_name(f'{exe.name}.failed'),
    )


def cleanup_previous_update() -> None:
    """Delete what an earlier update left next to the executable.

    The previous version keeps running until the new one has taken over, so
    its file may still be locked on the first try.
    """
    exe = running_executable()
    if exe is None:
        return
    for path in _staging_paths(exe):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            continue


def verify_download(path: Path, release: ReleaseCandidate) -> str | None:
    """Return why a downloaded build is unusable, or None when it checks out."""
    size = path.stat().st_size
    if release.asset_size and size != release.asset_size:
        return f'size {size} does not match the published {release.asset_size}'
    with path.open('rb') as handle:
        if handle.read(2) != b'MZ':
            return 'the download is not a Windows program'
    algorithm, _, expected = release.asset_digest.partition(':')
    if algorithm == 'sha256' and expected:
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(_DOWNLOAD_CHUNK), b''):
                digest.update(chunk)
        if digest.hexdigest().lower() != expected.lower():
            return 'the SHA-256 checksum does not match the release'
    return None


def self_test_build(path: Path) -> str | None:
    """Start a downloaded build in self-test mode; return why it failed, if it did.

    ``--update-self-test`` exits right after the bundle has unpacked and its
    imports and Qt have loaded, so a broken build is caught before it replaces
    the working one.
    """
    env = os.environ.copy()
    # A fresh one-file runtime, not this process's unpacked bundle
    env['PYINSTALLER_RESET_ENVIRONMENT'] = '1'
    try:
        result = subprocess.run(
            [str(path), '--update-self-test'],
            env=env,
            timeout=_SELF_TEST_TIMEOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 'the new version did not finish starting'
    except OSError as exc:
        return f'the new version could not be started: {exc}'
    if result.returncode != 0:
        return f'the new version failed to start (exit code {result.returncode})'
    return None


def swap_in_update(exe: Path, staged: Path) -> Path:
    """Move ``staged`` into ``exe``'s place and return where the old file went.

    Windows lets a running program's file be renamed, though not deleted, so
    the running version is moved aside and the new build takes its name.
    """
    _part, old, _failed = _staging_paths(exe)
    old.unlink(missing_ok=True)
    os.replace(exe, old)
    try:
        os.replace(staged, exe)
    except OSError:
        os.replace(old, exe)
        raise
    return old


def roll_back_update(exe: Path, old: Path) -> None:
    """Put the previous version back after the new one failed to start."""
    _part, _old, failed = _staging_paths(exe)
    try:
        failed.unlink(missing_ok=True)
        os.replace(exe, failed)
    except OSError:
        pass
    os.replace(old, exe)


class _Downloader(QObject):
    """Stream the newest release's asset to disk off the UI thread.

    The prompt may have been open for days, so ``newest`` is asked again before
    the download, and once more after it, instead of installing a release that is
    itself outdated and prompting for the next one right after.
    """

    switched = pyqtSignal(object)  # newer ReleaseCandidate taken instead
    progress = pyqtSignal(int, int)  # (received, total)
    checking = pyqtSignal()  # download complete, self-test running
    done = pyqtSignal(str)  # downloaded path
    failed = pyqtSignal(str)

    def __init__(
        self,
        release: ReleaseCandidate,
        target: Path,
        newest: Callable[[], ReleaseCandidate | None],
    ) -> None:
        super().__init__()
        self.release = release
        self.target = target
        self._newest = newest
        self.cancelled = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _take_newest(self) -> bool:
        """Switch to a release published since the current one was found, if any."""
        newest = self._newest()
        if (
            newest is None
            or newest.version <= self.release.version
            or not can_install_in_place(newest)
        ):
            return False
        self.release = newest
        self.switched.emit(newest)
        return True

    def _fetch(self) -> str | None:
        """Download the current release; return what is wrong with the file, if anything."""
        import requests

        log_buffer.log('Update', f'Downloading {self.release.asset_url}')
        with requests.get(self.release.asset_url, stream=True, timeout=30) as response:
            response.raise_for_status()
            total = int(response.headers.get('Content-Length') or self.release.asset_size or 0)
            received = 0
            with self.target.open('wb') as handle:
                for chunk in response.iter_content(_DOWNLOAD_CHUNK):
                    if self.cancelled.is_set():
                        raise InterruptedError('cancelled')
                    handle.write(chunk)
                    received += len(chunk)
                    self.progress.emit(received, total)
        return verify_download(self.target, self.release)

    def _run(self) -> None:
        try:
            self._take_newest()
            problem = self._fetch()
            while problem is None and self._take_newest():
                problem = self._fetch()
            if problem is None:
                self.checking.emit()
                problem = self_test_build(self.target)
            if problem:
                raise ValueError(problem)
        except Exception as exc:
            try:
                self.target.unlink(missing_ok=True)
            except OSError:
                pass
            self.failed.emit('' if isinstance(exc, InterruptedError) else str(exc))
            return
        self.done.emit(str(self.target))


# --------------------------------------------------------------------------- #
# UI                                                                           #
# --------------------------------------------------------------------------- #


def _dialog_parent() -> tuple[QWidget | None, bool]:
    from PyQt6.QtWidgets import QApplication

    top_level_widgets = QApplication.topLevelWidgets()
    parent = next((widget for widget in top_level_widgets if widget.isVisible()), None)
    stays_on_top = any(
        widget.isVisible() and bool(widget.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        for widget in top_level_widgets
    )
    return parent, stays_on_top


def _apply_window_chrome(dialog: QDialog, stays_on_top: bool) -> None:
    if stays_on_top:
        dialog.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint)
    try:
        from .paths import get_icon_path

        if icon_path := get_icon_path():
            dialog.setWindowIcon(QIcon(str(icon_path)))
    except Exception:
        pass


def _ask_to_update(release: ReleaseCandidate) -> bool:
    """Show the update prompt; return True when the user chose to install/open."""
    parent, stays_on_top = _dialog_parent()
    dialog = QDialog(parent)
    _apply_window_chrome(dialog, stays_on_top)
    dialog.setWindowTitle(tr('ui.utils.updater.update_available'))
    dialog.setMinimumWidth(460)

    layout = QVBoxLayout(dialog)
    latest = UpdateResolver.display_version(release.tag)
    in_place = can_install_in_place(release)
    if in_place:
        text = tr('ui.utils.updater.ready_to_install', value0=latest, value1=APP_VERSION.strip())
    else:
        text = tr(
            'ui.utils.updater.a_newer_version_of_fleasion_is_available',
            value0=latest,
            value1=APP_VERSION.strip(),
        )
    label = QLabel(text)
    label.setWordWrap(True)
    layout.addWidget(label)

    if release.notes:
        layout.addWidget(QLabel(tr('ui.utils.updater.whats_new')))
        notes = QTextBrowser()
        notes.setOpenExternalLinks(True)
        notes.setMarkdown(release.notes[:_NOTES_MAX_CHARS])
        notes.setMinimumHeight(180)
        layout.addWidget(notes)

    buttons = QHBoxLayout()
    later = QPushButton(tr('ui.utils.updater.later'))
    accept = QPushButton(
        tr('ui.utils.updater.install') if in_place else tr('ui.utils.updater.open')
    )
    buttons.addStretch(1)
    buttons.addWidget(later)
    buttons.addWidget(accept)
    layout.addLayout(buttons)
    accept.setDefault(True)
    accept.clicked.connect(dialog.accept)
    later.clicked.connect(dialog.reject)
    return dialog.exec() == QDialog.DialogCode.Accepted


class UpdateManager(QObject):
    """Look for updates on a timer, prompt once per version, install in place.

    Parameters
    ----------
    exit_app:
        Ends this Fleasion process once the updated one has taken over.
    """

    def __init__(self, exit_app: Callable[[], None] | None = None) -> None:
        super().__init__()
        self._exit_app = exit_app
        self._checker = QtUpdateChecker()
        self._checker.found_release.connect(self._on_release)
        self._timer = QTimer(self)
        self._timer.setInterval(UPDATE_POLL_INTERVAL_MS)
        self._timer.timeout.connect(self._checker.start)
        self._dismissed: set[str] = set()
        self._busy = False
        self._downloader: _Downloader | None = None
        self._progress: QProgressDialog | None = None
        self._release: ReleaseCandidate | None = None

    def start(self) -> None:
        """Check now, then keep checking every :data:`UPDATE_POLL_INTERVAL_MS`."""
        cleanup_previous_update()
        # The previous version may still hold its old file for a few seconds
        QTimer.singleShot(60_000, cleanup_previous_update)
        self._checker.start()
        self._timer.start()

    def _on_release(self, release: ReleaseCandidate) -> None:
        if self._busy or release.tag in self._dismissed:
            return
        self._busy = True
        try:
            if not _ask_to_update(release):
                # Asked again for a newer release, or after Fleasion restarts
                self._dismissed.add(release.tag)
                self._busy = False
                return
        except Exception:
            self._busy = False
            raise
        if not can_install_in_place(release):
            webbrowser.open(release.html_url)
            self._dismissed.add(release.tag)
            self._busy = False
            return
        self._download(release)

    def _download(self, release: ReleaseCandidate) -> None:
        exe = running_executable()
        assert exe is not None
        part, _old, _failed = _staging_paths(exe)
        latest = UpdateResolver.display_version(release.tag)
        parent, _stays_on_top = _dialog_parent()
        progress = QProgressDialog(
            tr('ui.utils.updater.downloading', value0=latest),
            tr('ui.utils.updater.cancel'),
            0,
            100,
            parent,
        )
        progress.setWindowTitle(tr('ui.utils.updater.update_available'))
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        self._progress = progress

        downloader = _Downloader(release, part, self._checker.resolver.check)
        self._downloader = downloader
        progress.canceled.connect(downloader.cancelled.set)
        downloader.switched.connect(self._on_switched)
        downloader.progress.connect(self._on_progress)
        downloader.checking.connect(self._on_checking)
        downloader.failed.connect(self._on_failed)
        self._release = release
        downloader.done.connect(self._on_downloaded)
        downloader.start()

    def _on_switched(self, release: ReleaseCandidate) -> None:
        """Follow the downloader to a release newer than the one prompted for."""
        self._release = release
        latest = UpdateResolver.display_version(release.tag)
        log_buffer.log('Update', f'Fleasion {latest} is out by now; installing that instead')
        if self._progress is not None:
            self._progress.setLabelText(tr('ui.utils.updater.downloading', value0=latest))

    def _on_downloaded(self, path: str) -> None:
        if self._release is not None:
            self._install(self._release, Path(path))

    def _on_checking(self) -> None:
        if self._progress is not None and self._release is not None:
            latest = UpdateResolver.display_version(self._release.tag)
            self._progress.setLabelText(tr('ui.utils.updater.checking', value0=latest))
            self._progress.setValue(100)

    def _on_progress(self, received: int, total: int) -> None:
        if self._progress is not None and total > 0:
            self._progress.setValue(min(100, received * 100 // total))

    def _close_progress(self) -> None:
        if self._progress is not None:
            self._progress.close()
            self._progress = None
        self._downloader = None

    def _on_failed(self, reason: str) -> None:
        self._close_progress()
        self._busy = False
        if not reason:
            log_buffer.log('Update', 'Download cancelled')
            return
        log_buffer.log('Update', f'Update failed: {reason}')
        parent, _stays_on_top = _dialog_parent()
        QMessageBox.warning(
            parent,
            tr('ui.utils.updater.install_failed'),
            tr('ui.utils.updater.install_failed_body', value0=reason),
        )

    def _install(self, release: ReleaseCandidate, staged: Path) -> None:
        exe = running_executable()
        assert exe is not None
        latest = UpdateResolver.display_version(release.tag)
        if self._progress is not None:
            self._progress.setLabelText(tr('ui.utils.updater.restarting', value0=latest))
            self._progress.setCancelButton(None)
            self._progress.setValue(100)
        try:
            old = swap_in_update(exe, staged)
        except OSError as exc:
            staged.unlink(missing_ok=True)
            self._on_failed(f'could not replace {exe.name}: {exc}')
            return
        log_buffer.log('Update', f'Installed Fleasion {latest}; restarting into it')

        from ..app import restart_fleasion_normally

        # The build already passed its self-test. The verified handoff needs
        # an elevated process on Windows, so this is a plain relaunch: the new
        # process takes over the single-instance slot from this one.
        try:
            restarted = restart_fleasion_normally()
        except Exception as exc:
            log_buffer.log('Update', f'Relaunch after update failed: {exc}')
            restarted = False
        if not restarted:
            try:
                roll_back_update(exe, old)
            except OSError as exc:
                log_buffer.log('Update', f'Rolling back the update failed: {exc}')
            self._on_failed(f'Fleasion {latest} did not start')
            return
        self._close_progress()
        if self._exit_app is not None:
            self._exit_app()


_managers: list[UpdateManager] = []


def start_update_polling(exit_app: Callable[[], None] | None = None) -> UpdateManager:
    """Start checking for updates now and every :data:`UPDATE_POLL_INTERVAL_MS`."""
    manager = UpdateManager(exit_app)
    _managers.append(manager)
    manager.start()
    return manager


def start_update_check() -> None:
    """Run a single background check and prompt for any available update."""
    start_update_polling()
