# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import queue
import sys
import threading
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock
from pathlib import Path

import pytest
from PIL import Image

from factories import pick, tk_event, video_metadata
from jasna.gui import raw_player
from jasna.gui import scaling
from jasna.gui import video_player as video_player_module
from jasna.gui import windows_playback
from jasna.locales import t
from jasna.gui.models import AppSettings, JobItem
from jasna.gui.raw_player import PlayerFrame
from jasna.gui.player_settings_card import available_player_secondary_restorations
from jasna.gui.video_player import VideoPlayerDialog, format_player_time
from jasna.gui.video_presenter import TkVideoPresenter


def test_standalone_player_resolves_startup_imports(monkeypatch) -> None:
    from jasna import bootstrap
    from jasna.gui.player_app import run_player

    class StartupImportsResolved(Exception):
        pass

    def stop_before_gui():
        raise StartupImportsResolved

    monkeypatch.setattr(bootstrap, "configure_process", stop_before_gui)
    with pytest.raises(StartupImportsResolved):
        run_player(None)


def test_format_player_time_handles_minutes_and_hours() -> None:
    assert format_player_time(65) == "1:05"
    assert format_player_time(3661) == "1:01:01"
    assert format_player_time(-5) == "0:00"


@pytest.mark.parametrize(
    ("previous_deadline", "now", "expected_deadline", "expected_delay"),
    [
        (10.0, 10.005, 10.0 + 1 / 60, 12),
        (10.0, 10.020, 10.0 + 2 / 60, 14),
    ],
)
def test_player_tick_schedule_keeps_absolute_frame_cadence(
    previous_deadline: float,
    now: float,
    expected_deadline: float,
    expected_delay: int,
) -> None:
    deadline, delay = video_player_module.next_player_tick(
        previous_deadline,
        now,
    )

    assert deadline == pytest.approx(expected_deadline)
    assert delay == expected_delay


def test_windows_player_timer_resolution_is_scoped(monkeypatch) -> None:
    calls = []
    timer = SimpleNamespace(
        timeBeginPeriod=lambda milliseconds: (
            calls.append(("begin", milliseconds)) or 0
        ),
        timeEndPeriod=lambda milliseconds: calls.append(("end", milliseconds)) or 0,
    )
    monkeypatch.setattr(windows_playback.sys, "platform", "win32")
    monkeypatch.setattr(
        windows_playback,
        "_load_windows_multimedia_timer",
        lambda: timer,
    )

    resolution = windows_playback.WindowsTimerResolution()
    resolution.close()
    resolution.close()

    assert calls == [("begin", 1), ("end", 1)]


def test_player_timer_resolution_does_nothing_off_windows(monkeypatch) -> None:
    load_timer = MagicMock()
    monkeypatch.setattr(windows_playback.sys, "platform", "linux")
    monkeypatch.setattr(
        windows_playback,
        "_load_windows_multimedia_timer",
        load_timer,
    )

    resolution = windows_playback.WindowsTimerResolution()
    resolution.close()

    load_timer.assert_not_called()


def test_native_video_presenter_is_windows_only(monkeypatch) -> None:
    monkeypatch.setattr(windows_playback.sys, "platform", "linux")

    assert windows_playback.create_native_video_presenter(object()) is None


class _FakePlayerWorker:
    """Stands in for the decode/restore worker: records the positions it is asked to play from."""

    def __init__(self, path, metadata, settings, frame_buffer, *, max_size, on_stopped, frame_format=None):
        self.path = path
        self.frame_buffer = frame_buffer
        self.frame_format = frame_format
        self.settings = settings
        self.events: queue.SimpleQueue = queue.SimpleQueue()
        self.positions: list[float] = []
        self.closed = False
        self._on_stopped = on_stopped

    def start(self) -> None:
        pass

    def play_from(self, seconds: float) -> int:
        self.positions.append(seconds)
        self.frame_buffer.reset(len(self.positions))
        return len(self.positions)

    def reload_from(self, settings: AppSettings, seconds: float) -> int:
        self.settings = settings
        return self.play_from(seconds)

    def set_max_size(self, size) -> None:
        pass

    def close(self) -> None:
        self.closed = True
        self._on_stopped()


_METADATA = video_metadata(fps=24, num_frames=2400, video_width=1920, video_height=1080)


@pytest.fixture
def player(tk_root, monkeypatch, user_config_dir):
    """A real player dialog whose probe returns ``_METADATA`` and whose worker is a fake."""
    monkeypatch.setattr(raw_player, "get_video_meta_data", lambda _path: _METADATA)
    monkeypatch.setattr(video_player_module, "RawPlayerWorker", _FakePlayerWorker)
    monkeypatch.setattr(raw_player, "source_has_audio", lambda _path: False)
    closed: list[bool] = []

    def open_player(settings: AppSettings = AppSettings(), initial_path: Path | None = None, **kwargs):
        dialog = VideoPlayerDialog(
            tk_root, settings, initial_path=initial_path, on_closed=lambda: closed.append(True), **kwargs
        )
        return dialog, closed

    return open_player


def _run_posted_work(dialog) -> None:
    """Finish the probe thread and run what it posted back to the Tk thread."""
    for thread in threading.enumerate():
        if thread.name.startswith("player-probe-"):
            thread.join()
    dialog._main_thread._run_pending()


def _playing_dialog(player, settings: AppSettings = AppSettings()):
    dialog, closed = player(settings, Path("/videos/clip.mp4"))
    _run_posted_work(dialog)
    dialog._play_btn.invoke()
    return dialog, dialog._worker, closed


def test_player_starts_in_file_picker_state_and_closes_once(player) -> None:
    dialog, closed = player()

    assert dialog._play_btn.cget("state") == "disabled"
    assert dialog._choose_btn.cget("state") == "normal"
    assert int(dialog._settings_card._secondary.grid_info()["column"]) == 3

    dialog.request_close()
    dialog.request_close()
    assert closed == [True]


def test_player_window_is_centered_on_screen(player) -> None:
    dialog, _closed = player()

    size, x, y = dialog.geometry().split("+")
    width, height = (int(value) for value in size.split("x"))
    # Centered in the work area: on Windows that leaves out the taskbar.
    area_x, area_y, area_width, area_height = scaling.screen_rect(dialog)
    assert abs(int(x) - (area_x + (area_width - width) // 2)) <= 1
    assert abs(int(y) - (area_y + (area_height - height) // 2)) <= 1


def test_initial_path_is_probed_but_not_played(player) -> None:
    dialog, _closed = player(initial_path=Path("/videos/queued.mp4"))

    assert dialog._play_btn.cget("state") == "disabled"
    _run_posted_work(dialog)

    assert dialog._file_label.cget("text") == "queued.mp4"
    assert dialog._message.cget("text") == t("player_ready_to_play")
    assert dialog._play_btn.cget("state") == "normal"
    assert dialog._worker is None


def test_play_starts_the_worker_and_keys_toggle_and_seek(player) -> None:
    dialog, worker, _closed = _playing_dialog(player)

    assert worker.positions == [0.0]
    assert dialog._play_btn.cget("text") == "⏸"
    assert dialog._seek_relative(30.0) == "break"
    assert dialog._space_pressed() == "break"

    assert worker.positions == [0.0, 30.0]
    assert dialog._play_btn.cget("text") == "▶"


def test_setting_change_reloads_at_current_position_with_the_standard_model(player) -> None:
    dialog, worker, _closed = _playing_dialog(player, AppSettings(restoration_model="ltx"))
    dialog._seek_relative(30.0)

    pick(dialog._settings_card._secondary, "none")

    assert worker.positions[-1] == 30.0
    assert worker.settings.restoration_model == "basicvsrpp"
    assert dialog._status.cget("text") == t("player_loading_models")


def test_choose_video_stops_playback_before_opening_picker(player, monkeypatch) -> None:
    dialog, worker, _closed = _playing_dialog(player)
    picked: list[bool] = []
    monkeypatch.setattr(
        video_player_module.filedialog, "askopenfilename", lambda **_kwargs: picked.append(worker.closed) or ""
    )

    dialog._choose_btn.invoke()
    dialog._main_thread._run_pending()

    assert picked == [True]
    assert dialog._worker is None


def test_choosing_a_video_starts_playing_it(player, monkeypatch) -> None:
    dialog, _closed = player()
    monkeypatch.setattr(
        video_player_module.filedialog, "askopenfilename", lambda **_kwargs: "/videos/clip.mp4"
    )

    dialog._choose_btn.invoke()
    _run_posted_work(dialog)

    assert dialog._worker is not None
    assert dialog._worker.positions == [0.0]
    dialog.request_close()


def test_closing_while_playing_stops_the_worker_first(player) -> None:
    dialog, worker, closed = _playing_dialog(player)

    dialog.request_close()
    assert worker.closed
    assert closed == []

    dialog._main_thread._run_pending()
    assert closed == [True]


def test_same_sized_frames_reuse_the_scaled_tk_image(player, monkeypatch) -> None:
    # The Tk presenter is the one used off Windows; force it so this runs there too.
    monkeypatch.setattr(video_player_module, "create_video_presenter", TkVideoPresenter)
    dialog, _closed = player()
    presenter = dialog._presenter
    first = PlayerFrame.from_image(0.0, Image.new("RGB", (640, 360), "red"), 0)
    second = PlayerFrame.from_image(0.0, Image.new("RGB", (640, 360), "blue"), 0)

    dialog._show_frame(first)
    photo = presenter._photo
    dialog._show_frame(second)

    assert isinstance(presenter, TkVideoPresenter)
    assert presenter._photo is photo
    assert (photo.width(), photo.height()) == dialog._view_size
    assert dialog._video_surface.winfo_manager() == "place"


def test_fullscreen_hides_chrome_and_shows_controls_at_the_bottom_edge(player) -> None:
    dialog, _closed = player()
    dialog.update()

    dialog._toggle_fullscreen()
    dialog.update()
    assert not dialog._settings_card.winfo_manager()
    assert dialog._fullscreen_btn.cget("text") == t("player_exit_fullscreen")

    bottom = dialog.winfo_rooty() + dialog.winfo_height() - 1
    dialog._fullscreen_mouse_moved(tk_event(x_root=100, y_root=bottom))
    assert dialog._bottom_panel.winfo_manager() == "place"
    dialog._fullscreen_mouse_moved(tk_event(x_root=100, y_root=dialog.winfo_rooty()))
    assert not dialog._bottom_panel.winfo_manager()

    dialog._toggle_fullscreen()
    dialog.update()
    assert dialog._settings_card.winfo_manager() == "grid"
    assert dialog._bottom_panel.winfo_manager() == "grid"


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ((1920, 1080), (1920, 1080)),
        ((1000, 1000), (1000, 562)),
        ((1000, 400), (711, 400)),
    ],
)
def test_player_view_size_preserves_sixteen_by_nine(
    bounds: tuple[int, int],
    expected: tuple[int, int],
) -> None:
    assert video_player_module.fit_player_view_size(bounds) == expected


def test_player_view_size_uses_source_aspect_ratio() -> None:
    assert video_player_module.fit_player_view_size(
        (1920, 1080),
        (4, 3),
    ) == (1440, 1080)


def test_player_display_aspect_includes_sample_aspect_ratio() -> None:
    metadata = video_metadata(video_width=720, video_height=576, sample_aspect_ratio=Fraction(16, 15))

    assert video_player_module.video_display_aspect(metadata) == (768, 576)


def test_player_dialog_size_maximizes_sixteen_by_nine_view() -> None:
    size = video_player_module.player_dialog_size(
        screen_size=(1920, 1080),
        chrome_size=(32, 260),
        screen_margin=(40, 80),
        minimum_size=(820, 620),
    )

    assert size == (1348, 1000)


def test_player_secondary_options_follow_gpu_and_model_availability(
    monkeypatch,
    tmp_path,
) -> None:
    from jasna import accelerator, engine_paths

    monkeypatch.setattr(accelerator, "vendor_for_device", lambda: accelerator.AcceleratorVendor.NVIDIA)
    monkeypatch.setattr(engine_paths, "UNET4X_ONNX_PATH", tmp_path / "missing.onnx")
    monkeypatch.setattr(engine_paths, "UNET4X_ONNX_ENC_PATH", tmp_path / "missing.enc")

    assert available_player_secondary_restorations() == ("none", "rtx-super-res")

    engine_paths.UNET4X_ONNX_PATH.touch()
    assert available_player_secondary_restorations() == (
        "none",
        "rtx-super-res",
        "unet-4x",
    )

    monkeypatch.setattr(accelerator, "vendor_for_device", lambda: accelerator.AcceleratorVendor.AMD)
    assert available_player_secondary_restorations() == ("none", "unet-4x")

    monkeypatch.setattr(accelerator, "vendor_for_device", lambda: accelerator.AcceleratorVendor.CPU)
    assert available_player_secondary_restorations() == ("none",)


def test_header_player_button_follows_gpu_use(jasna_app, monkeypatch) -> None:
    button = jasna_app._header_bar._video_player_btn

    jasna_app._set_preview_gpu_busy("preview", True)
    jasna_app._main_thread._run_pending()
    assert button.cget("state") == "disabled"

    jasna_app._set_preview_gpu_busy("preview", False)
    jasna_app._main_thread._run_pending()
    assert button.cget("state") == "normal"

    monkeypatch.setattr(jasna_app._processor, "is_running", lambda: True)
    jasna_app._update_video_player_button_state()
    assert button.cget("state") == "disabled"


def test_queue_player_opens_one_player_and_frees_the_gpu_on_close(jasna_app, monkeypatch) -> None:
    monkeypatch.setattr(raw_player, "get_video_meta_data", lambda _path: _METADATA)

    jasna_app._queue_panel.add_jobs([JobItem(path=Path("/videos/queued.mp4"))])
    jasna_app._queue_panel._job_widgets[0]._handle_play()
    dialog = jasna_app._video_player_dialog
    jasna_app._open_video_player(Path("/videos/other.mp4"))

    assert dialog is not None
    assert jasna_app._video_player_dialog is dialog
    assert jasna_app._preview_gpu_busy

    dialog.request_close()
    assert jasna_app._video_player_dialog is None
    assert not jasna_app._preview_gpu_busy


def test_player_does_not_open_while_processing(jasna_app, monkeypatch) -> None:
    monkeypatch.setattr(jasna_app._processor, "is_running", lambda: True)

    jasna_app._open_video_player(Path("/videos/queued.mp4"))

    assert jasna_app._video_player_dialog is None


def test_player_settings_card_picks_model_threshold_and_falls_back_to_known_choices(tk_root) -> None:
    from jasna.gui.player_settings_card import PlayerSettingsCard
    from jasna.mosaic.detection_registry import detection_model_choices, recommended_score_threshold

    changes: list[bool] = []
    card = PlayerSettingsCard(
        tk_root,
        AppSettings(detection_model="retired-model", secondary_restoration="tvai"),
        lambda: changes.append(True),
    )
    first_model = detection_model_choices()[0]
    assert card.apply_to(AppSettings()).detection_model == first_model
    assert card.apply_to(AppSettings()).secondary_restoration == "none"

    last_model = detection_model_choices()[-1]
    pick(card._model, last_model)

    settings = card.apply_to(AppSettings())
    assert settings.detection_model == last_model
    assert settings.detection_score_threshold == pytest.approx(recommended_score_threshold(last_model), abs=0.05)
    assert changes == [True]


def _frame(dialog, seconds: float, color: str = "red") -> PlayerFrame:
    return PlayerFrame.from_image(seconds, Image.new("RGB", (64, 36), color), dialog._generation)


def _deliver(dialog, *frames: PlayerFrame) -> None:
    for frame in frames:
        assert dialog._frame_buffer.put(frame, threading.Event())
    dialog._tick_playback()


def test_volume_and_mute_are_remembered_for_the_next_player(player) -> None:
    dialog, _closed = player()
    dialog._change_volume(-35)
    dialog._toggle_mute()
    dialog.request_close()

    reopened, _closed = player()

    assert round(reopened._volume.get()) == 45
    assert reopened._volume_label.cget("text") == "45%"
    assert reopened._mute.get() == 1
    reopened.request_close()


def test_seeking_keeps_the_picture_until_the_new_position_has_a_frame(player) -> None:
    dialog, worker, _closed = _playing_dialog(player)
    first = _frame(dialog, 0.0, "red")
    _deliver(dialog, first)
    assert dialog._presenter.current is first

    dialog._seek_relative(30.0)

    assert worker.positions == [0.0, 30.0]
    assert dialog._presenter.current is first
    assert dialog._video_surface.winfo_manager() == "place"
    assert not dialog._message.winfo_manager()

    arrived = _frame(dialog, 30.0, "blue")
    _deliver(dialog, arrived)
    assert dialog._presenter.current is arrived


def test_pausing_keeps_the_picture_and_stops_taking_frames(player) -> None:
    dialog, _worker, _closed = _playing_dialog(player)
    shown = _frame(dialog, 0.0)
    _deliver(dialog, shown, *(_frame(dialog, index / 24) for index in range(1, 48)))
    assert dialog._playing

    dialog._space_pressed()

    assert dialog._presenter.current is shown
    assert dialog._presenter._source is None
    assert dialog._video_surface.winfo_manager() == "place"
    assert dialog._play_btn.cget("text") == "▶"


def test_frame_step_pauses_and_shows_the_next_frame(player) -> None:
    dialog, _worker, _closed = _playing_dialog(player)
    frames = [_frame(dialog, index / 24) for index in range(48)]
    _deliver(dialog, *frames)

    dialog._step_frame()
    dialog._step_frame()

    assert not dialog._desired_playing
    assert dialog._presenter.current.seconds == pytest.approx(2 / 24)
    assert dialog._current_seconds == pytest.approx(2 / 24)


def test_player_continues_where_the_video_was_left(player) -> None:
    dialog, _worker, _closed = _playing_dialog(player)
    dialog._current_seconds = 65.0
    dialog.request_close()
    dialog._main_thread._run_pending()

    reopened, _closed = player(initial_path=Path("/videos/clip.mp4"))
    _run_posted_work(reopened)
    assert reopened._status.cget("text") == t("player_resume_at", time="1:05")
    reopened._play_btn.invoke()
    assert reopened._worker.positions == [65.0]

    reopened._seek_to_start()
    assert reopened._worker.positions == [65.0, 0.0]


def test_home_before_playing_starts_from_the_beginning(player) -> None:
    dialog, _worker, _closed = _playing_dialog(player)
    dialog._current_seconds = 65.0
    dialog.request_close()
    dialog._main_thread._run_pending()

    reopened, _closed = player(initial_path=Path("/videos/clip.mp4"))
    _run_posted_work(reopened)
    reopened._seek_to_start()
    reopened._play_btn.invoke()

    assert reopened._worker.positions == [0.0]


def test_initial_path_autoplays_in_the_standalone_player(player) -> None:
    dialog, _closed = player(initial_path=Path("/videos/clip.mp4"), standalone=True, autoplay=True)
    _run_posted_work(dialog)

    assert dialog._worker is not None
    assert dialog._worker.positions == [0.0]
    assert dialog.title() == "clip.mp4 - " + t("player_title")
    dialog.request_close()


def test_time_label_toggles_to_the_time_left(player) -> None:
    dialog, _closed = player(initial_path=Path("/videos/clip.mp4"))
    _run_posted_work(dialog)

    dialog._toggle_remaining_time()

    assert dialog._time_label.cget("text") == "-1:40 / 1:40"


def test_next_video_in_folder_stops_playback_and_plays_it(player, tmp_path) -> None:
    for name in ("clip 10.mp4", "clip 2.mp4", "clip 1.mp4", "notes.txt"):
        (tmp_path / name).touch()
    dialog, _closed = player(initial_path=tmp_path / "clip 2.mp4", autoplay=True)
    _run_posted_work(dialog)
    worker = dialog._worker

    dialog._open_sibling(1)
    dialog._main_thread._run_pending()
    _run_posted_work(dialog)

    assert worker.closed
    assert dialog._path == tmp_path / "clip 10.mp4"
    assert dialog._worker is not worker and dialog._worker.positions == [0.0]


def test_sibling_video_follows_file_manager_order(tmp_path) -> None:
    for name in ("b.mkv", "a 10.mp4", "a 9.MP4", "readme.txt"):
        (tmp_path / name).touch()

    assert video_player_module.sibling_video(tmp_path / "a 9.MP4", 1) == tmp_path / "a 10.mp4"
    assert video_player_module.sibling_video(tmp_path / "a 10.mp4", 1) == tmp_path / "b.mkv"
    assert video_player_module.sibling_video(tmp_path / "a 9.MP4", -1) is None
    assert video_player_module.sibling_video(tmp_path / "b.mkv", 1) is None


def test_saved_frame_is_named_after_the_video_and_time() -> None:
    assert video_player_module.frame_file_name(Path("/v/clip.mp4"), 3725.4) == "clip_1-02-05.png"


def test_player_preferences_keep_recent_positions_worth_resuming(user_config_dir) -> None:
    from jasna.gui.player_preferences import MAX_REMEMBERED_POSITIONS, PlayerPreferences

    preferences = PlayerPreferences()
    preferences.remember_position(Path("/v/a.mp4"), 60.0, 600.0)
    preferences.remember_position(Path("/v/start.mp4"), 3.0, 600.0)
    preferences.remember_position(Path("/v/end.mp4"), 595.0, 600.0)
    for index in range(MAX_REMEMBERED_POSITIONS):
        preferences.remember_position(Path(f"/v/{index}.mp4"), 30.0, 600.0)
    preferences.remember_position(Path("/v/latest.mp4"), 45.0, 600.0)
    preferences.save()

    loaded = PlayerPreferences.load()
    assert len(loaded.positions) == MAX_REMEMBERED_POSITIONS
    assert loaded.resume_position(Path("/v/a.mp4"), 600.0) is None  # oldest, dropped
    assert loaded.resume_position(Path("/v/start.mp4"), 600.0) is None
    assert loaded.resume_position(Path("/v/end.mp4"), 600.0) is None
    assert loaded.resume_position(Path("/v/latest.mp4"), 600.0) == 45.0


class _FakeGdi:
    """Stands in for the Windows calls: each vertical blank waits for the test to release it."""

    def __init__(self) -> None:
        self.painted: list = []
        self.vblank = threading.Semaphore(0)
        self.painted_event = threading.Event()

    def wait_for_vblank(self, _hwnd):
        self.vblank.acquire(timeout=5)
        return "vblank"

    def visible(self, _hwnd):
        return True

    def paint(self, _hwnd, frame):
        self.painted.append(frame)
        self.painted_event.set()

    def close(self):
        pass


class _FakeSurface:
    def winfo_id(self):
        return 1

    def bind(self, *_args, **_kwargs):
        pass

    def after_idle(self, callback):
        callback()


def _wait_painted(gdi: _FakeGdi, release_vblank: bool = False):
    gdi.painted_event.clear()
    if release_vblank:
        gdi.vblank.release()
    assert gdi.painted_event.wait(5)
    return gdi.painted[-1]


def test_gdi_presenter_paints_the_due_frame_at_each_refresh_and_holds_on_pause() -> None:
    gdi = _FakeGdi()
    presenter = windows_playback.GdiVideoPresenter(_FakeSurface(), gdi=gdi)
    try:
        frame_buffer = raw_player.TimestampFrameBuffer()
        frame_buffer.reset(1)
        frames = [PlayerFrame.from_image(index / 30, Image.new("RGB", (4, 4)), 1) for index in range(4)]
        for frame in frames:
            frame_buffer.put(frame, threading.Event())
        clock = [0.0]

        presenter.show(None)
        assert _wait_painted(gdi) is None

        presenter.play(frame_buffer, lambda: clock[0], 1)
        assert _wait_painted(gdi, release_vblank=True) is frames[0]
        clock[0] = 2 / 30 - presenter._refresh_seconds
        assert _wait_painted(gdi, release_vblank=True) is frames[2]

        presenter.hold()
        clock[0] = 10.0
        gdi.vblank.release()
        presenter.redraw()
        assert _wait_painted(gdi) is frames[2]
        assert presenter.current is frames[2]
        assert frame_buffer.peek() is frames[3]
    finally:
        gdi.vblank.release()
        presenter.close()


def _window_pixel(hwnd: int, x: int, y: int) -> int | None:
    """The window's pixel at (x, y) as 0x00BBGGRR, or None when Windows can't read it."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    gdi32 = ctypes.WinDLL("gdi32")
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi32.GetPixel.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.GetPixel.restype = wintypes.DWORD
    dc = user32.GetDC(hwnd)
    try:
        value = gdi32.GetPixel(dc, x, y)
    finally:
        user32.ReleaseDC(hwnd, dc)
    return None if value == 0xFFFFFFFF else int(value)


def _wait_for_pixel(root, hwnd: int, expected: int) -> int | None:
    import time

    deadline = time.monotonic() + 5
    value = None
    while time.monotonic() < deadline:
        root.update()
        value = _window_pixel(hwnd, 10, 10)
        if value == expected:
            break
        time.sleep(0.02)
    return value


@pytest.mark.skipif(sys.platform != "win32", reason="paints with Windows GDI")
def test_gdi_presenter_paints_frames_on_a_real_window(tk_root) -> None:
    import tkinter as tk

    import torch

    from jasna.gui.preview_frames import gpu_frame_pixels

    def frame(seconds: float, rgb: tuple[int, int, int]) -> PlayerFrame:
        image = torch.tensor(rgb, dtype=torch.uint8).view(3, 1, 1).expand(3, 36, 63).contiguous()
        pixels, width = gpu_frame_pixels(image, (63, 36), bgr=True, row_align=4)
        return PlayerFrame(seconds, pixels, 1, width=width, bgr=True)

    tk_root.geometry("200x120+50+50")
    surface = tk.Frame(tk_root, background="", width=63, height=36, borderwidth=0, highlightthickness=0)
    surface.place(x=0, y=0, width=63, height=36)
    tk_root.update()
    presenter = windows_playback.GdiVideoPresenter(surface)
    try:
        hwnd = int(surface.winfo_id())
        presenter.show(frame(0.0, (255, 0, 0)))
        red = _wait_for_pixel(tk_root, hwnd, 0x0000FF)
        if red is None:
            pytest.skip("this Windows session can't read window pixels back")
        assert red == 0x0000FF

        frame_buffer = raw_player.TimestampFrameBuffer()
        frame_buffer.reset(1)
        frame_buffer.put(frame(0.5, (0, 0, 255)), threading.Event())
        presenter.play(frame_buffer, lambda: 1.0, 1)
        assert _wait_for_pixel(tk_root, hwnd, 0xFF0000) == 0xFF0000
        assert frame_buffer.empty()
    finally:
        presenter.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows display timing")
def test_windows_vblank_wait_answers_on_a_real_window(tk_root) -> None:
    import time

    tk_root.update()
    gdi = windows_playback._Gdi()
    try:
        started = time.perf_counter()
        kinds = [gdi.wait_for_vblank(int(tk_root.winfo_id())) for _ in range(5)]
        elapsed = time.perf_counter() - started
    finally:
        gdi.close()

    assert set(kinds) <= {"vblank", "compositor", None}
    assert elapsed < 2
