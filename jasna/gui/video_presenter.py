"""Puts the player's restored frames on screen.

On Windows ``windows_playback.GdiVideoPresenter`` paints them from its own thread in step with
the display. Elsewhere ``TkVideoPresenter`` shows them in a Tk label from the player's ticks,
which caps them at 30 FPS: Tk copies each frame through a Tcl photo image.
"""

from __future__ import annotations

import tkinter as tk

from PIL import Image, ImageTk

from jasna.gui.raw_player import FrameFormat, PlayerFrame, TimestampFrameBuffer

_FRAME_TOLERANCE = 1 / 120


class TkVideoPresenter:
    frame_format = FrameFormat(max_fps=30.0)
    tick_seconds = 1 / 60

    def __init__(self, surface) -> None:
        if "image" not in surface.keys():
            # A plain frame (the surface the Windows presenter paints on): draw in a label filling it.
            label = tk.Label(surface, background="#000000", borderwidth=0, highlightthickness=0)
            label.place(x=0, y=0, relwidth=1, relheight=1)
            surface = label
        self._surface = surface
        self._current: PlayerFrame | None = None
        self._source: tuple[TimestampFrameBuffer, object, int] | None = None
        self._size: tuple[int, int] | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._photo_size: tuple[int, int] | None = None

    @property
    def current(self) -> PlayerFrame | None:
        return self._current

    def show(self, frame: PlayerFrame | None) -> None:
        self._current = frame
        self._render()

    def play(self, frame_buffer: TimestampFrameBuffer, now, generation: int) -> None:
        self._source = (frame_buffer, now, generation)

    def hold(self) -> None:
        self._source = None

    def redraw(self) -> None:
        self._render()

    def resize(self, size: tuple[int, int]) -> None:
        self._size = size
        self._render()

    def tick(self) -> None:
        if self._source is None:
            return
        frame_buffer, now, generation = self._source
        due = frame_buffer.pop_due(now(), _FRAME_TOLERANCE)
        if due is not None and due.generation == generation:
            self.show(due)

    def close(self) -> None:
        self._source = None

    def _render(self) -> None:
        frame = self._current
        if frame is None:
            self._photo = None
            self._photo_size = None
            self._surface.configure(image="")
            return
        image = frame.rgb_image()
        size = self._size or image.size
        if image.size != size:
            image = image.resize(size, Image.Resampling.BILINEAR)
        if self._photo is not None and self._photo_size == image.size:
            self._photo.paste(image)
            return
        self._photo = ImageTk.PhotoImage(image)
        self._photo_size = image.size
        self._surface.configure(image=self._photo)


def create_video_presenter(surface):
    """The best presenter for this platform, drawing on the Tk widget ``surface``."""
    from jasna.gui.windows_playback import create_native_video_presenter

    return create_native_video_presenter(surface) or TkVideoPresenter(surface)
