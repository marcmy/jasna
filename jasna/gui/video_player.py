# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging
import math
import re
import sys
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path

import customtkinter as ctk
from tkinter import TclError, filedialog, messagebox

from jasna.gui import scaling
from jasna.gui.components import grab_modal
from jasna.gui.file_dialogs import ask_open_file
from jasna.locales import t
from jasna.gui.models import AppSettings
from jasna.gui.player_preferences import PlayerPreferences
from jasna.gui.player_settings_card import PlayerSettingsCard
from jasna.gui.queues import MainThreadCalls, queued_now
from jasna.gui.raw_player import (
    PREROLL_SECONDS,
    PlaybackClock,
    PlayerEnded,
    PlayerFailed,
    PlayerFrame,
    PlayerStatus,
    RawPlayerWorker,
    SoftwareClock,
    TimestampFrameBuffer,
    VlcAudioClock,
    VlcUnavailableError,
    probe_video,
)
from jasna.gui.theme import Colors, Fonts
from jasna.gui.video_presenter import create_video_presenter
from jasna.gui.windows_playback import WindowsTimerResolution
from jasna.media.probe import VideoMetadata
from jasna.media.media_files import VIDEO_EXTENSIONS

_TICK_SECONDS = 1 / 60
_PLAYER_MIN_SIZE = (820, 620)
_PLAYER_ASPECT = (16, 9)
_PLAYER_CHROME_SIZE = (32, 270)
_SEEK_SMALL_SECONDS = 5.0
_SEEK_LARGE_SECONDS = 30.0
_VOLUME_STEP = 5
_FULLSCREEN_EDGE_PX = 8
_FULLSCREEN_CURSOR_HIDE_MS = 2000
_BUFFER_STATUS_INTERVAL_SECONDS = 0.25
_SEEK_UPDATE_INTERVAL_SECONDS = 0.1
_OSD_MS = 1500
_CLICK_DELAY_MS = 250
_SAVE_PREFERENCES_DELAY_MS = 800
_PLAYER_SWITCH_INTERVAL = 0.002
"""The GIL hand-over interval while the player is open (Python's default is 5 ms): the
presenting and Tk threads then wait less for the restoring threads to let go of it."""

logger = logging.getLogger(__name__)


def next_player_tick(
    previous_deadline: float,
    now: float,
    tick_seconds: float = _TICK_SECONDS,
) -> tuple[float, int]:
    deadline = previous_deadline + tick_seconds
    if deadline <= now:
        missed_ticks = math.floor((now - deadline) / tick_seconds) + 1
        deadline += missed_ticks * tick_seconds
    delay_ms = max(1, math.ceil((deadline - now) * 1000))
    return deadline, delay_ms


def fit_player_view_size(
    bounds: tuple[int, int],
    aspect: tuple[float, float] = _PLAYER_ASPECT,
) -> tuple[int, int]:
    width, height = max(1, int(bounds[0])), max(1, int(bounds[1]))
    aspect_width = max(1.0, float(aspect[0]))
    aspect_height = max(1.0, float(aspect[1]))
    view_width = min(width, round(height * aspect_width / aspect_height))
    view_height = min(
        height,
        round(view_width * aspect_height / aspect_width),
    )
    return max(1, view_width), max(1, view_height)


def video_display_aspect(metadata: VideoMetadata | None) -> tuple[float, float]:
    if metadata is None:
        return _PLAYER_ASPECT
    sample_aspect = float(metadata.sample_aspect_ratio)
    if sample_aspect <= 0:
        sample_aspect = 1.0
    return (
        max(1.0, float(metadata.video_width) * sample_aspect),
        max(1.0, float(metadata.video_height)),
    )


def player_dialog_size(
    *,
    screen_size: tuple[int, int],
    chrome_size: tuple[int, int],
    screen_margin: tuple[int, int],
    minimum_size: tuple[int, int],
) -> tuple[int, int]:
    max_width = max(1, screen_size[0] - screen_margin[0])
    max_height = max(1, screen_size[1] - screen_margin[1])
    view_bounds = (
        max(1, max_width - chrome_size[0]),
        max(1, max_height - chrome_size[1]),
    )
    view_width, view_height = fit_player_view_size(view_bounds)
    return (
        min(max_width, max(minimum_size[0], view_width + chrome_size[0])),
        min(max_height, max(minimum_size[1], view_height + chrome_size[1])),
    )


def format_player_time(seconds: float) -> str:
    total = max(0, round(float(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _natural_key(path: Path) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name.casefold())]


def sibling_video(path: Path, step: int) -> Path | None:
    """The video ``step`` places after (or, negative, before) ``path`` in its folder, in the
    order a file manager lists them; None past either end."""
    try:
        videos = sorted(
            (
                entry
                for entry in path.parent.iterdir()
                if entry.suffix.lower() in VIDEO_EXTENSIONS and entry.is_file()
            ),
            key=_natural_key,
        )
    except OSError:
        return None
    names = [entry.name for entry in videos]
    if path.name not in names:
        return None
    index = names.index(path.name) + int(step)
    if not 0 <= index < len(videos):
        return None
    return videos[index]


def frame_file_name(path: Path, seconds: float) -> str:
    stamp = format_player_time(seconds).replace(":", "-")
    return f"{path.stem}_{stamp}.png"


class VideoPlayerDialog(ctk.CTkToplevel):
    def __init__(
        self,
        master,
        settings: AppSettings,
        *,
        initial_path: Path | None = None,
        on_closed,
        standalone: bool = False,
        autoplay: bool = False,
    ) -> None:
        super().__init__(master)
        self._main_thread = MainThreadCalls(self, 50)
        self.withdraw()
        self._base_settings = settings
        self._on_closed = on_closed
        self._standalone = standalone
        self._preferences = PlayerPreferences.load()
        self._path: Path | None = None
        self._metadata: VideoMetadata | None = None
        self._probe_generation = 0
        self._worker: RawPlayerWorker | None = None
        self._frame_buffer: TimestampFrameBuffer | None = None
        self._clock: PlaybackClock | None = None
        self._has_audio = False
        self._source_audio: bool | OSError = False
        self._generation = 0
        self._aligned_generation = -1
        self._desired_playing = False
        self._playing = False
        self._buffering = False
        self._eof = False
        self._current_seconds = 0.0
        self._resume_seconds: float | None = None
        self._autoplay_after_probe = False
        self._seek_dragging = False
        self._seek_target = 0.0
        self._show_remaining = False
        self._fullscreen = False
        self._fullscreen_controls_visible = False
        self._closed = False
        self._stopping = False
        self._choose_after_stop = False
        self._close_after_stop = False
        self._load_after_stop: Path | None = None
        self._failed_message = ""
        self._view_size = (2, 2)
        self._surface_shown = False
        self._last_status: tuple[str, str] | None = None
        self._last_time_text: str | None = None
        self._next_buffer_status_at = 0.0
        self._next_seek_update_at = 0.0
        self._osd_after = None
        self._click_after = None
        self._cursor_after = None
        self._save_after = None
        self._presenter = None
        self._switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(min(self._switch_interval, _PLAYER_SWITCH_INTERVAL))

        self.title(t("player_title"))
        self.configure(fg_color=Colors.BG_MAIN)
        if not standalone:
            self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self.request_close)
        self._build_ui()
        self.update_idletasks()
        self._show_centered(master)
        self._presenter = create_video_presenter(self._video_surface)
        self._presenter.resize(self._view_size)
        self._tick_seconds = float(getattr(self._presenter, "tick_seconds", _TICK_SECONDS))
        if not standalone:
            grab_modal(self)
        else:
            self.focus_force()
        self._bind_keys()
        self._register_file_drop()
        self._timer_resolution = WindowsTimerResolution()
        self._next_tick_at = time.monotonic() + self._tick_seconds
        self.after(max(1, round(self._tick_seconds * 1000)), self._tick)
        if initial_path is not None:
            self._load_path(initial_path, autoplay=autoplay)

    def _size_and_center(self, master) -> None:
        rect = scaling.screen_rect(master)
        screen_size = rect[2:]
        size = player_dialog_size(
            screen_size=screen_size,
            chrome_size=scaling.to_physical(self, *_PLAYER_CHROME_SIZE),
            screen_margin=scaling.to_physical(self, *scaling.SCREEN_MARGIN),
            minimum_size=scaling.to_physical(self, *_PLAYER_MIN_SIZE),
        )
        scaling.apply_geometry(self, *size, *scaling.centered_position(size, rect, rect))
        logical_size = scaling.to_logical(self, *size)
        scaling.apply_minsize(
            self,
            min(_PLAYER_MIN_SIZE[0], logical_size[0]),
            min(_PLAYER_MIN_SIZE[1], logical_size[1]),
        )

    def _show_centered(self, master) -> None:
        self._size_and_center(master)
        self.deiconify()
        self.wait_visibility()
        self._size_and_center(master)
        self.update_idletasks()

    # -- layout -------------------------------------------------------------------------------

    def _build_ui(self) -> None:
        self._outer = ctk.CTkFrame(self, fg_color="transparent")
        self._outer.pack(fill="both", expand=True, padx=16, pady=16)
        self._outer.grid_columnconfigure(0, weight=1)
        self._outer.grid_rowconfigure(1, weight=1)

        self._file_row = ctk.CTkFrame(self._outer, fg_color="transparent")
        self._file_row.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self._file_label = ctk.CTkLabel(
            self._file_row,
            text=t("player_no_video"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.STATUS_PENDING,
            anchor="w",
        )
        self._file_label.pack(side="left", fill="x", expand=True)

        self._video_area = ctk.CTkFrame(
            self._outer,
            fg_color="#000000",
            corner_radius=0,
            height=1,
        )
        self._video_area.grid(row=1, column=0, sticky="nsew")
        self._message = tk.Label(
            self._video_area,
            text=t("player_choose_prompt"),
            foreground=Colors.STATUS_PENDING,
            background="#000000",
            font=(Fonts.FAMILY, scaling.raw_tk_font_size(self, Fonts.SIZE_NORMAL)),
            borderwidth=0,
            highlightthickness=0,
        )
        self._message.place(relx=0.5, rely=0.5, anchor="center")
        if sys.platform == "win32":
            # Painted by the presenter's thread; an empty background keeps Tk from painting over it.
            self._video_surface = tk.Frame(self._video_area, background="", borderwidth=0, highlightthickness=0)
        else:
            self._video_surface = tk.Label(self._video_area, background="#000000", borderwidth=0, highlightthickness=0)
        self._osd = tk.Label(
            self._video_area,
            text="",
            foreground="#FFFFFF",
            background="#1A1A1A",
            font=(Fonts.FAMILY, scaling.raw_tk_font_size(self, Fonts.SIZE_LARGE)),
            padx=10,
            pady=4,
            borderwidth=0,
            highlightthickness=0,
        )
        self._video_area.bind("<Configure>", self._video_area_resized)
        for widget in (self._video_area, self._video_surface, self._message):
            widget.bind("<Button-1>", self._video_clicked)
            widget.bind("<Double-Button-1>", self._video_double_clicked)
            widget.bind("<MouseWheel>", self._video_wheel)
            widget.bind("<Button-4>", lambda event: self._change_volume(_VOLUME_STEP, event))
            widget.bind("<Button-5>", lambda event: self._change_volume(-_VOLUME_STEP, event))

        self._bottom_panel = ctk.CTkFrame(self._outer, fg_color="transparent")
        self._bottom_panel.grid(row=2, column=0, sticky="ew")

        transport = ctk.CTkFrame(self._bottom_panel, fg_color="transparent")
        transport.pack(fill="x", padx=10, pady=(10, 4))
        self._play_btn = ctk.CTkButton(
            transport,
            text="▶",
            width=48,
            state="disabled",
            command=self._toggle_play,
        )
        self._play_btn.pack(side="left")
        self._seek = ctk.CTkSlider(
            transport,
            from_=0,
            to=1,
            number_of_steps=1,
            state="disabled",
            command=self._seek_moved,
        )
        self._seek.pack(side="left", fill="x", expand=True, padx=10)
        self._seek.bind("<ButtonRelease-1>", self._seek_released)
        self._time_label = ctk.CTkLabel(
            transport,
            text="0:00 / 0:00",
            width=135,
            font=(Fonts.FAMILY_MONO, Fonts.SIZE_SMALL),
            text_color=Colors.TEXT_PRIMARY,
            cursor="hand2",
        )
        self._time_label.pack(side="left")
        self._time_label.bind("<Button-1>", self._toggle_remaining_time)
        self._fullscreen_btn = ctk.CTkButton(
            transport,
            text=t("player_fullscreen"),
            width=110,
            fg_color=Colors.BG_CARD,
            hover_color=Colors.BORDER_LIGHT,
            command=self._toggle_fullscreen,
        )
        self._fullscreen_btn.pack(side="right", padx=(10, 0))

        audio = ctk.CTkFrame(self._bottom_panel, fg_color="transparent")
        audio.pack(fill="x", padx=10, pady=(0, 8))
        self._mute = ctk.CTkSwitch(
            audio,
            text=t("player_mute"),
            command=self._mute_changed,
        )
        if self._preferences.muted:
            self._mute.select()
        self._mute.pack(side="left")
        ctk.CTkLabel(
            audio,
            text=t("player_volume"),
            text_color=Colors.TEXT_PRIMARY,
        ).pack(side="left", padx=(14, 6))
        self._volume = ctk.CTkSlider(
            audio,
            from_=0,
            to=100,
            number_of_steps=100,
            width=150,
            command=self._volume_changed,
        )
        self._volume.set(self._preferences.volume)
        self._volume.pack(side="left")
        self._volume_label = ctk.CTkLabel(
            audio,
            text=f"{self._preferences.volume}%",
            width=44,
            font=(Fonts.FAMILY_MONO, Fonts.SIZE_SMALL),
            text_color=Colors.TEXT_PRIMARY,
        )
        self._volume_label.pack(side="left", padx=(6, 0))
        self._status = ctk.CTkLabel(
            audio,
            text=t("player_idle"),
            text_color=Colors.STATUS_PENDING,
            anchor="e",
        )
        self._status.pack(side="right", fill="x", expand=True)

        self._settings_card = PlayerSettingsCard(self._outer, self._base_settings, self._request_pipeline_reload)
        self._settings_card.grid(row=3, column=0, sticky="ew", pady=(2, 10))

        self._actions = ctk.CTkFrame(self._outer, fg_color="transparent")
        self._actions.grid(row=4, column=0, sticky="ew")
        self._choose_btn = ctk.CTkButton(
            self._actions,
            text=t("player_choose_video"),
            command=self._choose_video_action,
        )
        self._choose_btn.pack(side="left")
        ctk.CTkButton(
            self._actions,
            text=t("btn_close"),
            width=90,
            fg_color=Colors.BG_CARD,
            hover_color=Colors.BORDER_LIGHT,
            command=self.request_close,
        ).pack(side="right")
        self._shortcuts_btn = ctk.CTkButton(
            self._actions,
            text=t("player_shortcuts"),
            width=110,
            fg_color=Colors.BG_CARD,
            hover_color=Colors.BORDER_LIGHT,
            command=self._show_shortcuts,
        )
        self._shortcuts_btn.pack(side="right", padx=(0, 10))

    def _bind_keys(self) -> None:
        bindings = {
            "<F11>": self._toggle_fullscreen,
            "<KeyPress-f>": self._toggle_fullscreen,
            "<Alt-Return>": self._toggle_fullscreen,
            "<Escape>": self._exit_fullscreen,
            "<Left>": lambda event: self._seek_relative(-_SEEK_SMALL_SECONDS, event),
            "<Right>": lambda event: self._seek_relative(_SEEK_SMALL_SECONDS, event),
            "<Shift-Left>": lambda event: self._seek_relative(-_SEEK_LARGE_SECONDS, event),
            "<Shift-Right>": lambda event: self._seek_relative(_SEEK_LARGE_SECONDS, event),
            "<Control-Right>": self._step_frame,
            "<period>": self._step_frame,
            "<Home>": self._seek_to_start,
            "<Up>": lambda event: self._change_volume(_VOLUME_STEP, event),
            "<Down>": lambda event: self._change_volume(-_VOLUME_STEP, event),
            "<KeyPress-m>": self._toggle_mute,
            "<space>": self._space_pressed,
            "<Next>": lambda event: self._open_sibling(1, event),
            "<Prior>": lambda event: self._open_sibling(-1, event),
            "<Control-o>": self._choose_video_key,
            "<Alt-i>": self._save_frame,
        }
        for sequence, handler in bindings.items():
            self.bind(sequence, handler)
        self.bind("<Motion>", self._fullscreen_mouse_moved, add="+")

    def _register_file_drop(self) -> None:
        try:
            from tkinterdnd2 import DND_FILES

            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self._file_dropped)
        except (ImportError, AttributeError, TclError):
            logger.debug("Video player: dropping files is not available", exc_info=True)

    # -- choosing a video ---------------------------------------------------------------------

    def _choose_video_action(self) -> None:
        if self._worker is None:
            self._choose_video()
            return
        self._choose_after_stop = True
        self._begin_stop()

    def _choose_video_key(self, _event=None):
        if self._choose_btn.cget("state") != "disabled":
            self._choose_video_action()
        return "break"

    def _choose_video(self) -> None:
        patterns = " ".join(f"*{extension}" for extension in sorted(VIDEO_EXTENSIONS))
        initial_dir = self._preferences.video_folder
        if self._path is not None:
            initial_dir = str(self._path.parent)
        selected = ask_open_file(
            parent=self,
            title=t("player_choose_video"),
            initialdir=initial_dir or "",
            filetypes=[
                (t("player_video_files"), patterns),
                (t("player_all_files"), "*.*"),
            ],
        )
        if not selected:
            return
        self._load_path(Path(selected), autoplay=True)

    def _open_path(self, path: Path, *, autoplay: bool) -> None:
        """Open another video, stopping the current one first."""
        if self._stopping:
            return
        if self._worker is None:
            self._load_path(path, autoplay=autoplay)
            return
        self._load_after_stop = path
        self._autoplay_after_probe = autoplay
        self._begin_stop()

    def _open_sibling(self, step: int, _event=None):
        if self._path is not None:
            sibling = sibling_video(self._path, step)
            if sibling is None:
                self._show_osd(t("player_no_more_videos"))
            else:
                self._open_path(sibling, autoplay=True)
        return "break"

    def _file_dropped(self, event):
        for name in self.tk.splitlist(event.data):
            path = Path(name)
            if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file():
                self._open_path(path, autoplay=True)
                break
        else:
            self._show_osd(t("player_not_a_video"))
        return getattr(event, "action", None)

    def _load_path(self, path: Path, *, autoplay: bool = False) -> None:
        self._path = path
        self._metadata = None
        self._resume_seconds = None
        self._autoplay_after_probe = autoplay
        self._probe_generation += 1
        generation = self._probe_generation
        self._preferences.video_folder = str(path.parent)
        self._schedule_preferences_save()
        self.title(f"{path.name} - {t('player_title')}")
        self._file_label.configure(
            text=self._path.name,
            text_color=Colors.TEXT_PRIMARY,
        )
        self._show_message(t("player_loading_video"))
        self._play_btn.configure(state="disabled", text="▶")
        self._set_status(t("player_loading_video"), Colors.STATUS_PENDING)

        probe_video(path, lambda *probed: self._main_thread.post(lambda: self._video_probed(generation, *probed)))

    def _video_probed(
        self,
        generation: int,
        metadata: VideoMetadata | None,
        has_audio: bool | OSError,
        error: str,
    ) -> None:
        if generation != self._probe_generation or self._closed:
            return
        if metadata is None:
            self._show_message(t("player_video_failed", message=error))
            self._set_status(
                t("player_video_failed", message=error),
                Colors.STATUS_ERROR,
            )
            return
        self._metadata = metadata
        self._source_audio = has_audio
        self._resume_seconds = self._preferences.resume_position(self._path, float(metadata.duration))
        self._seek.configure(
            to=max(0.001, float(metadata.duration)),
            number_of_steps=max(1, int(metadata.duration * 10)),
        )
        start = self._resume_seconds or 0.0
        self._current_seconds = start
        self._seek.set(start)
        self._update_time_label(start)
        self._show_message(t("player_ready_to_play"))
        self._play_btn.configure(state="normal")
        self._fit_video_surface(
            self._video_area.winfo_width(),
            self._video_area.winfo_height(),
        )
        if self._resume_seconds is not None:
            self._set_status(
                t("player_resume_at", time=format_player_time(self._resume_seconds)),
                Colors.STATUS_COMPLETED,
            )
        else:
            self._set_status(t("player_ready"), Colors.STATUS_COMPLETED)
        if self._autoplay_after_probe:
            self._autoplay_after_probe = False
            self._start_playback(seconds=start)

    # -- playback -----------------------------------------------------------------------------

    def _start_playback(
        self,
        *,
        seconds: float = 0.0,
        autoplay: bool = True,
    ) -> None:
        if self._path is None or self._metadata is None or self._stopping:
            return
        seconds = min(float(self._metadata.duration), max(0.0, float(seconds)))
        settings = self._playback_settings()
        try:
            if isinstance(self._source_audio, OSError):
                raise self._source_audio
            self._has_audio = self._source_audio
            self._clock = VlcAudioClock(self._path) if self._has_audio else SoftwareClock()
            if self._has_audio:
                self._clock.set_volume(round(self._volume.get()))
                self._clock.set_muted(self._mute.get() == 1)
        except (OSError, VlcUnavailableError) as exc:
            self._clock = None
            message = t("player_vlc_missing")
            self._set_status(message, Colors.STATUS_ERROR)
            messagebox.showerror(t("player_title"), f"{message}\n\n{exc}", parent=self)
            return

        self._frame_buffer = TimestampFrameBuffer()
        self._worker = RawPlayerWorker(
            self._path,
            self._metadata,
            settings,
            self._frame_buffer,
            max_size=self._view_size,
            on_stopped=lambda: self._main_thread.post(self._finish_stop),
            frame_format=self._presenter.frame_format,
        )
        self._worker.start()
        self._clock.seek(seconds)
        self._generation = self._worker.play_from(seconds)
        self._aligned_generation = -1
        self._desired_playing = bool(autoplay)
        self._playing = False
        self._buffering = bool(autoplay)
        self._eof = False
        self._current_seconds = seconds
        self._resume_seconds = None
        self._next_buffer_status_at = 0.0
        self._next_seek_update_at = 0.0
        self._play_btn.configure(state="normal", text="⏸" if autoplay else "▶")
        self._seek.configure(state="normal")
        self._message.configure(text=t("player_loading_models"))
        self._set_status(t("player_loading_models"), Colors.STATUS_PENDING)

    def _playback_settings(self) -> AppSettings:
        return replace(self._settings_card.apply_to(self._base_settings), restoration_model="basicvsrpp")

    def _tick(self) -> None:
        if self._closed:
            return
        self._poll_worker_events()
        self._tick_playback()
        self._presenter.tick()
        self._next_tick_at, delay_ms = next_player_tick(
            self._next_tick_at,
            time.monotonic(),
            self._tick_seconds,
        )
        self.after(delay_ms, self._tick)

    def _poll_worker_events(self) -> None:
        if self._worker is None:
            return
        for event in queued_now(self._worker.events):
            if event.generation != self._generation:
                continue
            if isinstance(event, PlayerStatus):
                if event.message == "loading_models":
                    message = t("player_loading_models")
                else:
                    message = t("player_restoring")
                self._set_status(message, Colors.STATUS_PENDING)
                if not self._surface_shown:
                    self._message.configure(text=message)
            elif isinstance(event, PlayerEnded):
                self._eof = True
            elif isinstance(event, PlayerFailed):
                self._failed_message = t("player_failed", message=event.message)
                self._set_status(self._failed_message, Colors.STATUS_ERROR)
                self._begin_stop()

    def _tick_playback(self) -> None:
        if (
            self._frame_buffer is None
            or self._clock is None
            or self._metadata is None
            or self._stopping
        ):
            return
        first = self._frame_buffer.peek()
        if first is not None and self._aligned_generation != self._generation:
            self._show_frame(first)
            self._clock.seek(first.seconds)
            self._current_seconds = first.seconds
            self._aligned_generation = self._generation
            self._update_time_label(first.seconds)
            if not self._desired_playing:
                self._set_status(t("player_paused"), Colors.STATUS_WARNING)

        if self._desired_playing and not self._playing:
            if self._frame_buffer.ready(PREROLL_SECONDS):
                try:
                    self._clock.play()
                except VlcUnavailableError as exc:
                    self._failed_message = t("player_failed", message=str(exc))
                    self._begin_stop()
                    return
                self._presenter.play(self._frame_buffer, self._clock.now, self._generation)
                self._playing = True
                self._buffering = False
                self._play_btn.configure(text="⏸")
                self._update_playing_buffer_status(
                    self._current_seconds,
                    force=True,
                )
            elif first is not None:
                self._buffering = True
                self._set_status(t("player_buffering"), Colors.STATUS_WARNING)

        if not self._playing:
            return
        try:
            now = min(float(self._metadata.duration), self._clock.seconds())
        except VlcUnavailableError as exc:
            self._failed_message = t("player_failed", message=str(exc))
            self._begin_stop()
            return
        self._current_seconds = now
        self._update_playing_buffer_status(now)
        if not self._seek_dragging:
            self._update_seek_position(now)
            self._update_time_label(now)

        if self._frame_buffer.empty():
            self._clock.pause()
            self._presenter.hold()
            self._playing = False
            if self._eof or self._frame_buffer.eof:
                self._desired_playing = False
                self._buffering = False
                self._play_btn.configure(text="▶")
                self._set_status(t("player_finished"), Colors.STATUS_COMPLETED)
                self._forget_position()
            else:
                self._buffering = True
                self._set_status(t("player_buffering"), Colors.STATUS_WARNING)

    def _show_frame(self, frame: PlayerFrame) -> None:
        if frame.generation != self._generation:
            return
        self._show_surface()
        self._presenter.show(frame)

    def _show_surface(self) -> None:
        if self._surface_shown:
            return
        self._surface_shown = True
        self._message.place_forget()
        width, height = self._view_size
        self._video_surface.place(relx=0.5, rely=0.5, anchor="center", width=width, height=height)
        self._osd.lift()

    def _show_message(self, text: str) -> None:
        """Replace the picture with ``text`` (choosing or reading a video, a failure)."""
        if self._presenter is not None:
            self._presenter.hold()
            self._presenter.show(None)
        self._surface_shown = False
        self._video_surface.place_forget()
        self._message.configure(text=text)
        self._message.place(relx=0.5, rely=0.5, anchor="center")

    def _toggle_play(self) -> None:
        if self._clock is None or self._frame_buffer is None:
            if self._metadata is not None:
                self._start_playback(seconds=self._resume_seconds or 0.0)
            return
        if self._desired_playing:
            self._pause()
            self._show_osd("⏸ " + t("player_paused"))
            return
        if (self._eof or self._frame_buffer.eof) and self._frame_buffer.empty():
            self._desired_playing = True
            self._seek_to(0)
            return
        self._desired_playing = True
        self._buffering = not self._frame_buffer.ready(PREROLL_SECONDS)
        self._next_buffer_status_at = 0.0
        self._play_btn.configure(text="⏸")
        self._show_osd("▶")

    def _pause(self) -> None:
        self._desired_playing = False
        self._playing = False
        self._buffering = False
        if self._clock is not None:
            self._clock.pause()
            self._current_seconds = self._clock.now()
        self._presenter.hold()
        self._play_btn.configure(text="▶")
        self._set_status(t("player_paused"), Colors.STATUS_WARNING)

    def _space_pressed(self, _event=None):
        if self._play_btn.cget("state") != "disabled":
            self._toggle_play()
        return "break"

    def _video_clicked(self, _event=None) -> None:
        # Wait for a possible second click: a double click toggles full screen, not playback.
        self._cancel_pending_click()
        self._click_after = self.after(_CLICK_DELAY_MS, self._click_confirmed)

    def _click_confirmed(self) -> None:
        self._click_after = None
        if self._play_btn.cget("state") != "disabled":
            self._toggle_play()

    def _video_double_clicked(self, _event=None):
        self._cancel_pending_click()
        self._toggle_fullscreen()
        return "break"

    def _cancel_pending_click(self) -> None:
        if self._click_after is not None:
            self.after_cancel(self._click_after)
            self._click_after = None

    def _seek_relative(self, offset: float, _event=None):
        if self._worker is not None and self._metadata is not None:
            target = min(
                float(self._metadata.duration),
                max(0.0, self._current_seconds + float(offset)),
            )
            self._seek_to(target)
        return "break"

    def _seek_to_start(self, _event=None):
        if self._worker is not None:
            self._seek_to(0.0)
        elif self._metadata is not None:
            self._resume_seconds = None
            self._current_seconds = 0.0
            self._seek.set(0)
            self._update_time_label(0)
            self._set_status(t("player_ready"), Colors.STATUS_COMPLETED)
        return "break"

    def _seek_moved(self, value: float) -> None:
        if self._worker is None or self._metadata is None:
            return
        self._seek_dragging = True
        self._seek_target = min(float(self._metadata.duration), max(0.0, float(value)))
        self._update_time_label(self._seek_target)

    def _seek_released(self, _event) -> None:
        if not self._seek_dragging:
            return
        self._seek_dragging = False
        self._seek_to(self._seek_target)

    def _seek_to(self, seconds: float) -> None:
        """Play from ``seconds``. The picture on screen stays until the first restored frame
        from there replaces it."""
        if self._worker is None or self._clock is None:
            return
        self._presenter.hold()
        self._clock.pause()
        self._clock.seek(seconds)
        self._playing = False
        self._buffering = self._desired_playing
        self._eof = False
        self._current_seconds = seconds
        self._next_buffer_status_at = 0.0
        self._next_seek_update_at = 0.0
        self._generation = self._worker.play_from(seconds)
        self._aligned_generation = -1
        self._seek.set(seconds)
        self._update_time_label(seconds)
        self._set_status(t("player_restoring"), Colors.STATUS_PENDING)
        self._show_osd(format_player_time(seconds))

    def _step_frame(self, _event=None):
        """Show the next frame, pausing first: MPC-HC's frame step."""
        if self._frame_buffer is None or self._clock is None or self._stopping:
            return "break"
        if self._desired_playing:
            self._pause()
        if self._aligned_generation != self._generation:
            return "break"
        shown = self._presenter.current
        after = shown.seconds if shown is not None and shown.generation == self._generation else self._current_seconds
        frame = self._frame_buffer.pop_after(after)
        if frame is None or frame.generation != self._generation:
            self._set_status(t("player_buffering"), Colors.STATUS_WARNING)
            return "break"
        self._presenter.show(frame)
        self._clock.seek(frame.seconds)
        self._current_seconds = frame.seconds
        self._seek.set(frame.seconds)
        self._update_time_label(frame.seconds)
        return "break"

    def _request_pipeline_reload(self) -> None:
        if self._worker is None or self._clock is None or self._stopping:
            return
        seconds = self._current_seconds
        self._presenter.hold()
        self._clock.pause()
        self._clock.seek(seconds)
        self._playing = False
        self._buffering = self._desired_playing
        self._eof = False
        self._next_buffer_status_at = 0.0
        self._next_seek_update_at = 0.0
        self._generation = self._worker.reload_from(
            self._playback_settings(),
            seconds,
        )
        self._aligned_generation = -1
        self._play_btn.configure(text="⏸" if self._desired_playing else "▶")
        self._set_status(t("player_loading_models"), Colors.STATUS_PENDING)

    # -- sound --------------------------------------------------------------------------------

    def _volume_changed(self, value: float) -> None:
        volume = round(float(value))
        self._preferences.volume = volume
        self._volume_label.configure(text=f"{volume}%")
        if isinstance(self._clock, VlcAudioClock):
            self._clock.set_volume(volume)
        self._schedule_preferences_save()

    def _change_volume(self, step: int, _event=None):
        volume = max(0, min(100, round(self._volume.get()) + int(step)))
        self._volume.set(volume)
        self._volume_changed(volume)
        if volume and self._mute.get() == 1:
            self._mute.deselect()
            self._mute_changed()
        self._show_osd(t("player_osd_volume", volume=volume))
        return "break"

    def _video_wheel(self, event):
        return self._change_volume(_VOLUME_STEP if event.delta > 0 else -_VOLUME_STEP, event)

    def _toggle_mute(self, _event=None):
        if self._mute.get() == 1:
            self._mute.deselect()
        else:
            self._mute.select()
        self._mute_changed()
        return "break"

    def _mute_changed(self) -> None:
        muted = self._mute.get() == 1
        self._preferences.muted = muted
        if isinstance(self._clock, VlcAudioClock):
            self._clock.set_muted(muted)
        self._show_osd(t("player_osd_muted") if muted else t("player_osd_volume", volume=round(self._volume.get())))
        self._schedule_preferences_save()

    # -- remembering --------------------------------------------------------------------------

    def _schedule_preferences_save(self) -> None:
        if self._save_after is not None:
            self.after_cancel(self._save_after)
        self._save_after = self.after(_SAVE_PREFERENCES_DELAY_MS, self._save_preferences)

    def _save_preferences(self) -> None:
        if self._save_after is not None:
            self.after_cancel(self._save_after)
            self._save_after = None
        self._preferences.save()

    def _remember_position(self) -> None:
        if self._path is not None and self._metadata is not None and self._worker is not None:
            self._preferences.remember_position(self._path, self._current_seconds, float(self._metadata.duration))
            self._schedule_preferences_save()

    def _forget_position(self) -> None:
        if self._path is not None and self._metadata is not None:
            self._preferences.remember_position(self._path, 0.0, float(self._metadata.duration))
            self._schedule_preferences_save()

    # -- extras -------------------------------------------------------------------------------

    def _toggle_remaining_time(self, _event=None) -> None:
        self._show_remaining = not self._show_remaining
        self._last_time_text = None
        self._update_time_label(self._seek_target if self._seek_dragging else self._current_seconds)

    def _save_frame(self, _event=None):
        frame = self._presenter.current
        if frame is None or self._path is None:
            return "break"
        if self._desired_playing:
            self._pause()
        image = frame.rgb_image()
        selected = filedialog.asksaveasfilename(
            parent=self,
            title=t("player_save_frame"),
            initialdir=self._preferences.screenshot_folder or str(self._path.parent),
            initialfile=frame_file_name(self._path, frame.seconds),
            defaultextension=".png",
            filetypes=[(t("player_png_files"), "*.png")],
        )
        if not selected:
            return "break"
        target = Path(selected)
        try:
            image.save(target)
        except (OSError, ValueError) as exc:
            messagebox.showerror(t("player_title"), str(exc), parent=self)
            return "break"
        self._preferences.screenshot_folder = str(target.parent)
        self._schedule_preferences_save()
        self._show_osd(t("player_frame_saved", name=target.name))
        return "break"

    def _show_shortcuts(self) -> None:
        messagebox.showinfo(t("player_shortcuts"), t("player_shortcuts_text"), parent=self)

    def _show_osd(self, text: str) -> None:
        if self._closed:
            return
        if self._osd_after is not None:
            self.after_cancel(self._osd_after)
        self._osd.configure(text=text)
        self._osd.place(x=12, y=12, anchor="nw")
        self._osd.lift()
        self._osd_after = self.after(_OSD_MS, self._hide_osd)

    def _hide_osd(self) -> None:
        self._osd_after = None
        self._osd.place_forget()

    # -- size and full screen -----------------------------------------------------------------

    def _video_area_resized(self, event) -> None:
        self._fit_video_surface(event.width, event.height)

    def _fit_video_surface(self, area_width: int, area_height: int) -> None:
        width, height = fit_player_view_size(
            (area_width, area_height),
            video_display_aspect(self._metadata),
        )
        self._view_size = (width, height)
        if self._surface_shown:
            self._video_surface.place_configure(width=width, height=height)
        if self._worker is not None:
            self._worker.set_max_size((width, height))
        if self._presenter is not None:
            self._presenter.resize((width, height))

    def _toggle_fullscreen(self, _event=None):
        if self._fullscreen:
            return self._exit_fullscreen(_event)
        self._file_row.grid_remove()
        self._settings_card.grid_remove()
        self._actions.grid_remove()
        self._bottom_panel.grid_remove()
        self._outer.pack_configure(padx=0, pady=0)
        self.attributes("-fullscreen", True)
        self._fullscreen = True
        self._fullscreen_controls_visible = False
        self._fullscreen_btn.configure(text=t("player_exit_fullscreen"))
        self._schedule_cursor_hide()
        return "break" if _event is not None else None

    def _exit_fullscreen(self, _event=None):
        if not self._fullscreen:
            return None
        self._hide_fullscreen_controls()
        self.attributes("-fullscreen", False)
        self._file_row.grid()
        self._bottom_panel.configure(fg_color="transparent")
        self._bottom_panel.grid()
        self._settings_card.grid()
        self._actions.grid()
        self._outer.pack_configure(padx=16, pady=16)
        self._fullscreen = False
        self._fullscreen_btn.configure(text=t("player_fullscreen"))
        self._show_cursor()
        return "break" if _event is not None else None

    def _fullscreen_mouse_moved(self, event) -> None:
        if not self._fullscreen:
            return
        self._show_cursor()
        self._schedule_cursor_hide()
        if not self._fullscreen_controls_visible:
            window_bottom = self.winfo_rooty() + self.winfo_height()
            if event.y_root >= window_bottom - _FULLSCREEN_EDGE_PX:
                self._show_fullscreen_controls()
            return
        left = self._bottom_panel.winfo_rootx()
        top = self._bottom_panel.winfo_rooty()
        right = left + self._bottom_panel.winfo_width()
        bottom = top + self._bottom_panel.winfo_height()
        if not (left <= event.x_root < right and top <= event.y_root < bottom):
            self._hide_fullscreen_controls()

    def _schedule_cursor_hide(self) -> None:
        if self._cursor_after is not None:
            self.after_cancel(self._cursor_after)
        self._cursor_after = self.after(_FULLSCREEN_CURSOR_HIDE_MS, self._hide_cursor)

    def _hide_cursor(self) -> None:
        self._cursor_after = None
        if self._fullscreen and not self._fullscreen_controls_visible:
            self._set_video_cursor("none")

    def _show_cursor(self) -> None:
        self._set_video_cursor("")

    def _set_video_cursor(self, cursor: str) -> None:
        for widget in (self._video_area, self._video_surface, self._message):
            try:
                widget.configure(cursor=cursor)
            except TclError:
                return

    def _show_fullscreen_controls(self) -> None:
        if not self._fullscreen or self._fullscreen_controls_visible:
            return
        self._bottom_panel.configure(fg_color=Colors.BG_PANEL)
        self._bottom_panel.place(
            relx=0,
            rely=1,
            relwidth=1,
            anchor="sw",
        )
        self._bottom_panel.lift()
        self._fullscreen_controls_visible = True

    def _hide_fullscreen_controls(self) -> None:
        self._bottom_panel.place_forget()
        self._fullscreen_controls_visible = False

    # -- stopping and closing -----------------------------------------------------------------

    def _begin_stop(self) -> None:
        if self._stopping:
            return
        if self._worker is None:
            self._finish_stop()
            return
        self._remember_position()
        self._stopping = True
        self._desired_playing = False
        self._playing = False
        self._presenter.hold()
        if self._clock is not None:
            self._clock.close()
            self._clock = None
        self._worker.close()
        self._set_status(t("player_stopping"), Colors.STATUS_PENDING)
        self._set_config_enabled(False)
        self._play_btn.configure(state="disabled")
        self._seek.configure(state="disabled")

    def _finish_stop(self) -> None:
        self._worker = None
        self._frame_buffer = None
        self._stopping = False
        self._desired_playing = False
        self._playing = False
        self._buffering = False
        self._eof = False
        self._play_btn.configure(
            state="normal" if self._metadata is not None else "disabled",
            text="▶",
        )
        self._seek.configure(state="disabled")
        self._set_config_enabled(True)
        if self._failed_message:
            self._set_status(self._failed_message, Colors.STATUS_ERROR)
            self._failed_message = ""
        else:
            self._set_status(t("player_ready"), Colors.STATUS_COMPLETED)
        if self._close_after_stop:
            self._destroy_dialog()
        elif self._load_after_stop is not None:
            path, self._load_after_stop = self._load_after_stop, None
            self._load_path(path, autoplay=self._autoplay_after_probe)
        elif self._choose_after_stop:
            self._choose_after_stop = False
            self._choose_video()

    def _set_config_enabled(self, enabled: bool) -> None:
        self._choose_btn.configure(state="normal" if enabled else "disabled")
        self._settings_card.set_enabled(enabled)

    def _set_status(self, text: str, color: str) -> None:
        value = (text, color)
        if value == self._last_status:
            return
        self._last_status = value
        self._status.configure(text=text, text_color=color)

    def _update_playing_buffer_status(
        self,
        seconds: float,
        *,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and now < self._next_buffer_status_at:
            return
        self._next_buffer_status_at = now + _BUFFER_STATUS_INTERVAL_SECONDS
        buffered = self._frame_buffer.buffered_ahead(seconds)
        self._set_status(
            t("player_playing_buffer", seconds=f"{buffered:.1f}"),
            Colors.STATUS_COMPLETED,
        )

    def _update_time_label(self, seconds: float) -> None:
        duration = float(self._metadata.duration) if self._metadata is not None else 0.0
        if self._show_remaining:
            shown = f"-{format_player_time(max(0.0, duration - seconds))}"
        else:
            shown = format_player_time(seconds)
        text = f"{shown} / {format_player_time(duration)}"
        if text == self._last_time_text:
            return
        self._last_time_text = text
        self._time_label.configure(text=text)

    def _update_seek_position(self, seconds: float) -> None:
        now = time.monotonic()
        if now < self._next_seek_update_at:
            return
        self._next_seek_update_at = now + _SEEK_UPDATE_INTERVAL_SECONDS
        self._seek.set(seconds)

    def request_close(self) -> None:
        if self._closed:
            return
        if self._worker is not None:
            self._close_after_stop = True
            self._begin_stop()
        else:
            self._destroy_dialog()

    def _destroy_dialog(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._probe_generation += 1
        self._save_preferences()
        for after_id in (self._osd_after, self._click_after, self._cursor_after):
            if after_id is not None:
                self.after_cancel(after_id)
        if not self._standalone:
            self.grab_release()
        self._presenter.close()
        self._timer_resolution.close()
        self._main_thread.close()
        sys.setswitchinterval(self._switch_interval)
        self.destroy()
        self._on_closed()
