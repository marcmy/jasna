# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import importlib
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from jasna._frozen import is_frozen
from jasna.gui.models import AppSettings
from jasna.gui.preview_frames import gpu_frame_pixels
from jasna.gui.video_session import PreviewPipelineWorker
from jasna.media.probe import VideoMetadata, get_video_meta_data
from jasna.os_utils import resolve_executable, subprocess_no_window_kwargs

logger = logging.getLogger(__name__)

MAX_DISPLAY_FPS = 60.0
"""Frames above this rate are dropped before they reach the CPU (a 120 FPS video plays at 60)."""
BUFFER_SECONDS = 3.0
BUFFER_FRAMES = 360
BUFFER_BYTES = 1 << 30
"""Restored frames kept ahead of the playhead: at most this many seconds, frames and bytes."""
PREROLL_SECONDS = 1.5


@dataclass(frozen=True, eq=False)
class PlayerFrame:
    """One restored frame at ``seconds``: ``pixels`` is a ``(height, padded width, 3)`` uint8
    array, RGB or (``bgr``) BGR, whose first ``width`` columns are shown (0: all of them)."""

    seconds: float
    pixels: np.ndarray
    generation: int
    width: int = 0
    bgr: bool = False

    @property
    def size(self) -> tuple[int, int]:
        return (self.width or int(self.pixels.shape[1])), int(self.pixels.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.pixels.nbytes)

    def rgb_image(self) -> Image.Image:
        width, _height = self.size
        pixels = self.pixels[:, :width]
        if self.bgr:
            pixels = pixels[:, :, ::-1]
        return Image.fromarray(np.ascontiguousarray(pixels))

    @classmethod
    def from_image(cls, seconds: float, image: Image.Image, generation: int) -> "PlayerFrame":
        return cls(seconds, np.asarray(image.convert("RGB")), generation)


@dataclass(frozen=True)
class PlayerStatus:
    message: str
    generation: int


@dataclass(frozen=True)
class PlayerEnded:
    generation: int


@dataclass(frozen=True)
class PlayerFailed:
    message: str
    generation: int


PlayerEvent = PlayerStatus | PlayerEnded | PlayerFailed


class TimestampFrameBuffer:
    """Restored frames waiting for their time, shared by the restoring thread (``put``), the
    presenting thread (``pop_due``) and the Tk thread. ``reset`` starts a new generation and
    drops what the old one left; frames of other generations are refused."""

    def __init__(
        self,
        *,
        max_seconds: float = BUFFER_SECONDS,
        max_frames: int = BUFFER_FRAMES,
        max_bytes: int = BUFFER_BYTES,
    ) -> None:
        self._max_seconds = float(max_seconds)
        self._max_frames = int(max_frames)
        self._max_bytes = int(max_bytes)
        self._frames: deque[PlayerFrame] = deque()
        self._bytes = 0
        self._condition = threading.Condition()
        self._generation = 0
        self._eof = False

    @property
    def eof(self) -> bool:
        with self._condition:
            return self._eof

    def reset(self, generation: int) -> None:
        with self._condition:
            self._generation = int(generation)
            self._frames.clear()
            self._bytes = 0
            self._eof = False
            self._condition.notify_all()

    def mark_eof(self, generation: int) -> None:
        with self._condition:
            if generation == self._generation:
                self._eof = True
                self._condition.notify_all()

    def put(self, frame: PlayerFrame, cancel_event: threading.Event) -> bool:
        with self._condition:
            while (
                frame.generation == self._generation
                and self._would_overflow_locked(frame)
            ):
                if cancel_event.is_set():
                    return False
                self._condition.wait(timeout=0.05)
            if cancel_event.is_set() or frame.generation != self._generation:
                return False
            self._frames.append(frame)
            self._bytes += frame.nbytes
            self._condition.notify_all()
            return True

    def peek(self) -> PlayerFrame | None:
        with self._condition:
            return self._frames[0] if self._frames else None

    def pop_due(self, seconds: float, tolerance: float = 0.0) -> PlayerFrame | None:
        """The newest frame due by ``seconds`` (+ ``tolerance``); the older due ones are dropped."""
        due: PlayerFrame | None = None
        with self._condition:
            limit = float(seconds) + float(tolerance)
            while self._frames and self._frames[0].seconds <= limit:
                due = self._popleft_locked()
            if due is not None:
                self._condition.notify_all()
        return due

    def pop_after(self, seconds: float) -> PlayerFrame | None:
        """The first frame later than ``seconds``, dropping the ones before it: a frame step."""
        with self._condition:
            while self._frames and self._frames[0].seconds <= float(seconds) + 1e-6:
                self._popleft_locked()
            frame = self._popleft_locked() if self._frames else None
            self._condition.notify_all()
            return frame

    def ready(self, minimum_seconds: float = PREROLL_SECONDS) -> bool:
        """Enough is buffered to start: ``minimum_seconds``, the end of the video, or all the
        buffer holds (a small byte budget for big frames may keep less than ``minimum_seconds``)."""
        with self._condition:
            if not self._frames:
                return False
            if self._eof or self._full_locked():
                return True
            return self._span_locked() >= float(minimum_seconds)

    def buffered_ahead(self, seconds: float) -> float:
        with self._condition:
            if not self._frames:
                return 0.0
            return max(0.0, self._frames[-1].seconds - float(seconds))

    def empty(self) -> bool:
        with self._condition:
            return not self._frames

    def _popleft_locked(self) -> PlayerFrame:
        frame = self._frames.popleft()
        self._bytes -= frame.nbytes
        return frame

    def _span_locked(self) -> float:
        if len(self._frames) < 2:
            return 0.0
        return self._frames[-1].seconds - self._frames[0].seconds

    def _full_locked(self) -> bool:
        newest = self._frames[-1]
        return (
            len(self._frames) >= self._max_frames
            or newest.seconds - self._frames[0].seconds >= self._max_seconds * 0.95
            or self._bytes + newest.nbytes > self._max_bytes
        )

    def _would_overflow_locked(self, frame: PlayerFrame) -> bool:
        return bool(self._frames) and (
            len(self._frames) >= self._max_frames
            or frame.seconds - self._frames[0].seconds >= self._max_seconds
            or self._bytes + frame.nbytes > self._max_bytes
        )


class RawFrameWriter:
    """Turns the restored frames of one pass into ``PlayerFrame``s of the player's size, format
    and rate, and queues them in ``frame_buffer``."""

    def __init__(
        self,
        metadata: VideoMetadata,
        frame_buffer: TimestampFrameBuffer,
        cancel_event: threading.Event,
        generation: int,
        max_size: tuple[int, int],
        lut_applier=None,
        *,
        frame_format: "FrameFormat | None" = None,
    ) -> None:
        self._metadata = metadata
        self._frame_buffer = frame_buffer
        self._cancel_event = cancel_event
        self._generation = int(generation)
        self._max_size = max_size
        self._size_lock = threading.Lock()
        self._lut_applier = lut_applier
        self._format = frame_format or FrameFormat()
        self._last_emitted_seconds: float | None = None

    def set_max_size(self, max_size: tuple[int, int]) -> None:
        with self._size_lock:
            self._max_size = (
                max(2, int(max_size[0])),
                max(2, int(max_size[1])),
            )

    def write(self, frame, pts: int) -> None:
        seconds = max(
            0.0,
            (int(pts) - int(self._metadata.start_pts)) * float(self._metadata.time_base),
        )
        minimum_interval = 1.0 / self._format.max_fps
        if (
            self._last_emitted_seconds is not None
            and seconds - self._last_emitted_seconds < minimum_interval - 1e-4
        ):
            return
        if self._lut_applier is not None:
            frame = self._lut_applier.apply(frame)
        with self._size_lock:
            max_size = self._max_size
        pixels, width = gpu_frame_pixels(
            frame,
            max_size,
            bgr=self._format.bgr,
            row_align=self._format.row_align,
        )
        player_frame = PlayerFrame(
            seconds=seconds,
            pixels=pixels,
            generation=self._generation,
            width=width,
            bgr=self._format.bgr,
        )
        if self._frame_buffer.put(player_frame, self._cancel_event):
            self._last_emitted_seconds = seconds

    def after_write(self, frames_written: int, stop_event: threading.Event) -> None:
        pass


@dataclass(frozen=True)
class FrameFormat:
    """What the player's presenter takes: the channel order, the row alignment in bytes and the
    highest frame rate it shows."""

    bgr: bool = False
    row_align: int = 1
    max_fps: float = MAX_DISPLAY_FPS


@dataclass(frozen=True)
class _Play:
    seconds: float
    generation: int
    settings: AppSettings


class RawPlayerWorker(PreviewPipelineWorker):
    def __init__(
        self,
        path: str | Path,
        metadata: VideoMetadata,
        settings: AppSettings,
        frame_buffer: TimestampFrameBuffer,
        *,
        max_size: tuple[int, int],
        on_stopped: Callable[[], None],
        frame_format: FrameFormat | None = None,
    ) -> None:
        super().__init__(Path(path), metadata, thread_name=f"raw-player-{Path(path).name}", on_stopped=on_stopped)
        self.settings = settings
        self.frame_buffer = frame_buffer
        self.events: queue.Queue[PlayerEvent] = queue.Queue()
        self._max_size = max_size
        self._frame_format = frame_format or FrameFormat()
        self._active_writer: RawFrameWriter | None = None

    def play_from(self, seconds: float) -> int:
        self._generation += 1
        generation = self._generation
        self.frame_buffer.reset(generation)
        self._cancel_active_pass()
        self._send(
            _Play(
                max(0.0, float(seconds)),
                generation,
                self.settings,
            )
        )
        return generation

    def reload_from(self, settings: AppSettings, seconds: float) -> int:
        self.settings = settings
        return self.play_from(seconds)

    def set_max_size(self, max_size: tuple[int, int]) -> None:
        self._max_size = max_size
        with self._cancel_lock:
            if self._active_writer is not None:
                self._active_writer.set_max_size(max_size)

    def _load_session(self, command: _Play):
        from jasna.gui.video_session import build_video_session

        self.events.put(PlayerStatus("loading_models", command.generation))
        return build_video_session(command.settings, log=logger.info)

    def _build_pipeline(self, command: _Play, session):
        try:
            return super()._build_pipeline(command, session)
        except Exception:
            self._sessions.close()
            raise

    def _run_command(self, command: _Play, pipeline, session) -> None:
        self.events.put(PlayerStatus("restoring", command.generation))
        completed = self._run_pass(command, pipeline, session)
        if completed and not self._superseded():
            self.frame_buffer.mark_eof(command.generation)
            self.events.put(PlayerEnded(command.generation))

    def _report_failure(self, command: _Play, exc: Exception) -> None:
        self.events.put(PlayerFailed(str(exc), command.generation))

    def _run_pass(self, command: _Play, pipeline, session) -> bool:
        from jasna.media.lut import lut_applier

        with self._cancellable_pass() as cancel_event:
            writer = RawFrameWriter(
                self.metadata,
                self.frame_buffer,
                cancel_event,
                command.generation,
                self._max_size,
                lut_applier(command.settings.lut_path, session.device),
                frame_format=self._frame_format,
            )
            with self._cancel_lock:
                self._active_writer = writer
            try:
                run_raw_restoration_pass(
                    pipeline,
                    self.metadata,
                    writer,
                    cancel_event,
                    seek_seconds=command.seconds,
                )
                return not cancel_event.is_set()
            finally:
                with self._cancel_lock:
                    self._active_writer = None


def run_raw_restoration_pass(
    pipeline,
    metadata: VideoMetadata,
    frame_writer: RawFrameWriter,
    cancel_event: threading.Event,
    *,
    seek_seconds: float,
) -> None:
    from jasna.pipeline_threads import run_restoration_pass
    from jasna.restorer.secondary_restorer import AsyncSecondaryRestorer

    if isinstance(pipeline.restoration_pipeline.secondary_restorer, AsyncSecondaryRestorer):
        raise ValueError("Topaz Video AI is not available in the video player")
    error = run_restoration_pass(
        pipeline,
        metadata,
        frame_writer,
        cancel_event,
        seek_ts=float(seek_seconds) if seek_seconds > 0 else None,
        use_async_secondary=False,
    )
    if error is not None and not cancel_event.is_set():
        raise error


class PlaybackClock(Protocol):
    def play(self) -> None: ...
    def pause(self) -> None: ...
    def seek(self, seconds: float) -> None: ...
    def seconds(self) -> float: ...
    def now(self) -> float: ...
    def close(self) -> None: ...


class SoftwareClock:
    """The playhead in seconds, run by ``time.perf_counter`` (``time.monotonic`` ticks in
    15.6 ms steps on older Windows Pythons, which shows as uneven motion). ``now`` may be
    read from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._position = 0.0
        self._anchor = time.perf_counter()
        self._playing = False

    @property
    def playing(self) -> bool:
        return self._playing

    def play(self) -> None:
        with self._lock:
            if not self._playing:
                self._anchor = time.perf_counter()
                self._playing = True

    def pause(self) -> None:
        with self._lock:
            if self._playing:
                self._position = self._now_locked()
                self._playing = False

    def seek(self, seconds: float) -> None:
        with self._lock:
            self._position = max(0.0, float(seconds))
            self._anchor = time.perf_counter()

    def seconds(self) -> float:
        return self.now()

    def now(self) -> float:
        with self._lock:
            return self._now_locked()

    def _now_locked(self) -> float:
        if not self._playing:
            return self._position
        return self._position + time.perf_counter() - self._anchor

    def close(self) -> None:
        self.pause()


class VlcUnavailableError(RuntimeError):
    pass


class VlcAudioClock:
    def __init__(self, path: str | Path) -> None:
        self._dll_directory = _configure_bundled_vlc()
        try:
            vlc = importlib.import_module("vlc")
            self._instance = vlc.Instance("--no-video", "--no-spu", "--quiet")
        except (ImportError, OSError) as exc:
            raise VlcUnavailableError(
                "python-vlc and libVLC 3 are required for video player audio"
            ) from exc
        if self._instance is None:
            raise VlcUnavailableError("libVLC could not be initialized")
        self._media = self._instance.media_new(str(Path(path).resolve()))
        self._media.add_option(":no-video")
        self._player = self._instance.media_player_new()
        self._player.set_media(self._media)
        self._clock = SoftwareClock()
        self._pending_seconds: float | None = 0.0
        self._started = False
        self._volume = 100
        self._muted = False
        self._audio_settings_applied = False

    def play(self) -> None:
        if self._player.play() == -1:
            raise VlcUnavailableError("libVLC could not start audio playback")
        self._started = True
        if self._pending_seconds is not None:
            self._player.set_time(round(self._pending_seconds * 1000))
            self._clock.seek(self._pending_seconds)
            self._pending_seconds = None
        self._clock.play()

    def pause(self) -> None:
        if self._started:
            self._clock.pause()
            self._player.set_pause(1)

    def seek(self, seconds: float) -> None:
        target = max(0.0, float(seconds))
        self._clock.seek(target)
        if self._started:
            self._player.set_time(round(target * 1000))
            self._pending_seconds = None
        else:
            self._pending_seconds = target

    def seconds(self) -> float:
        if not self._started:
            return self._clock.seconds()
        current = self._player.get_time()
        if (
            not self._audio_settings_applied
            and (current > 0 or self._player.is_playing())
        ):
            self._apply_audio_settings()
        return self._clock.seconds()

    def now(self) -> float:
        """The playhead, without touching libVLC: safe from the presenting thread."""
        return self._clock.now()

    def set_volume(self, volume: int) -> None:
        self._volume = max(0, min(100, int(volume)))
        self._audio_settings_applied = False
        if self._audio_output_ready():
            self._apply_audio_settings()

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        self._audio_settings_applied = False
        if self._audio_output_ready():
            self._apply_audio_settings()

    def _audio_output_ready(self) -> bool:
        return self._started and bool(self._player.is_playing())

    def _apply_audio_settings(self) -> None:
        if self._player.audio_set_volume(self._volume) == -1:
            raise VlcUnavailableError("libVLC could not change the audio volume")
        self._player.audio_set_mute(self._muted)
        self._audio_settings_applied = True

    def close(self) -> None:
        self._clock.close()
        self._player.stop()
        self._player.release()
        self._media.release()
        self._instance.release()
        if self._dll_directory is not None:
            self._dll_directory.close()


def source_has_audio(path: str | Path) -> bool:
    result = subprocess.run(
        [
            resolve_executable("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **subprocess_no_window_kwargs(),
    )
    if result.returncode != 0:
        raise OSError(f"ffprobe audio probe failed: {result.stderr.strip()}")
    return bool(result.stdout.strip())


def probe_video(path: Path, on_probed: Callable[[VideoMetadata | None, bool | OSError, str], None]) -> None:
    """Read the metadata of ``path`` and whether it has audio on a daemon thread, then call
    ``on_probed(metadata, has_audio, error)`` there: ``metadata`` None with the error message
    when the video cannot be read, ``has_audio`` the ffprobe ``OSError`` when audio cannot be."""

    def probe() -> None:
        try:
            metadata = get_video_meta_data(str(path))
        except Exception as exc:
            on_probed(None, False, str(exc))
            return
        try:
            has_audio = source_has_audio(path)
        except OSError as exc:
            has_audio = exc
        on_probed(metadata, has_audio, "")

    threading.Thread(target=probe, name=f"player-probe-{path.name}", daemon=True).start()


def _configure_bundled_vlc():
    if not is_frozen():
        return None
    vlc_dir = Path(sys.executable).parent / "vlc"
    if not vlc_dir.is_dir():
        return None
    plugins = vlc_dir / "plugins"
    os.environ["VLC_PLUGIN_PATH"] = str(plugins)
    if os.name == "nt":
        os.environ["PYTHON_VLC_LIB_PATH"] = str(vlc_dir / "libvlc.dll")
        return os.add_dll_directory(str(vlc_dir))
    candidates = (vlc_dir / "libvlc.so.5", vlc_dir / "libvlc.so")
    library = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    os.environ["PYTHON_VLC_LIB_PATH"] = str(library)
    return None
