# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Windows-only playback helpers: a 1 ms timer resolution while the player is open, and the
presenter that paints restored frames onto the player's video widget in step with the display."""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections import deque

from jasna.gui.raw_player import FrameFormat, PlayerFrame, TimestampFrameBuffer

logger = logging.getLogger(__name__)


def _load_windows_multimedia_timer():
    import ctypes

    return ctypes.WinDLL("winmm")


class WindowsTimerResolution:
    def __init__(self) -> None:
        self._timer = None
        if sys.platform != "win32":
            return
        timer = _load_windows_multimedia_timer()
        if timer.timeBeginPeriod(1) != 0:
            raise OSError("Windows could not enable 1 ms timer resolution")
        self._timer = timer

    def close(self) -> None:
        if self._timer is None:
            return
        timer = self._timer
        self._timer = None
        if timer.timeEndPeriod(1) != 0:
            raise OSError("Windows could not restore timer resolution")


_DEFAULT_REFRESH_SECONDS = 1 / 60
_IDLE_REDRAW_SECONDS = 0.25


class _Gdi:
    """The few user32, gdi32 and dwmapi calls the presenter makes, with their C signatures.
    ctypes releases the GIL during each call, so painting never holds up the restoring threads."""

    _SRCCOPY = 0x00CC0020
    _BLACKNESS = 0x00000042
    _DIB_RGB_COLORS = 0
    _COLORONCOLOR = 3
    _HALFTONE = 4

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

        self._ctypes = ctypes
        self._rect_type = wintypes.RECT
        self._info = BITMAPINFO()
        self._info.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        self._info.bmiHeader.biPlanes = 1
        self._info.bmiHeader.biBitCount = 24

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        user32.GetDC.argtypes = [wintypes.HWND]
        user32.GetDC.restype = wintypes.HDC
        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        user32.ReleaseDC.restype = ctypes.c_int
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL
        gdi32.StretchDIBits.argtypes = [
            wintypes.HDC,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(BITMAPINFO),
            wintypes.UINT,
            wintypes.DWORD,
        ]
        gdi32.StretchDIBits.restype = ctypes.c_int
        gdi32.SetStretchBltMode.argtypes = [wintypes.HDC, ctypes.c_int]
        gdi32.SetStretchBltMode.restype = ctypes.c_int
        gdi32.SetBrushOrgEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        gdi32.SetBrushOrgEx.restype = wintypes.BOOL
        gdi32.PatBlt.argtypes = [
            wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.DWORD,
        ]
        gdi32.PatBlt.restype = wintypes.BOOL
        self._user32 = user32
        self._gdi32 = gdi32
        try:
            dwmapi = ctypes.WinDLL("dwmapi")
            dwmapi.DwmFlush.argtypes = []
            dwmapi.DwmFlush.restype = ctypes.c_long
            self._dwm_flush = dwmapi.DwmFlush
        except (OSError, AttributeError):
            self._dwm_flush = None
        try:
            self._vblank = _VerticalBlank(ctypes, wintypes, user32, gdi32)
        except (OSError, AttributeError):
            logger.debug("Video player: no vertical blank wait, using DwmFlush", exc_info=True)
            self._vblank = None

    def wait_for_vblank(self, hwnd: int) -> str | None:
        """Block until the next refresh of the monitor showing ``hwnd``: "vblank" when the display
        driver said so, "compositor" when only the desktop compositor did, None when neither."""
        if self._vblank is not None and self._vblank.wait(hwnd):
            return "vblank"
        if self._dwm_flush is not None and self._dwm_flush() == 0:
            return "compositor"
        return None

    def close(self) -> None:
        if self._vblank is not None:
            self._vblank.close()

    def visible(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindowVisible(hwnd))

    def paint(self, hwnd: int, frame: PlayerFrame | None) -> None:
        """Draw ``frame`` stretched over the whole window, or black."""
        dc = self._user32.GetDC(hwnd)
        if not dc:
            return
        try:
            rect = self._rect_type()
            if not self._user32.GetClientRect(hwnd, self._ctypes.byref(rect)):
                return
            width, height = rect.right - rect.left, rect.bottom - rect.top
            if width <= 0 or height <= 0:
                return
            if frame is None:
                self._gdi32.PatBlt(dc, 0, 0, width, height, self._BLACKNESS)
                return
            pixels = frame.pixels
            frame_width, frame_height = frame.size
            header = self._info.bmiHeader
            header.biWidth = int(pixels.shape[1])
            header.biHeight = -int(pixels.shape[0])  # negative: rows run top to bottom
            if (frame_width, frame_height) != (width, height):
                # Only until frames of the new size arrive after a resize.
                self._gdi32.SetStretchBltMode(dc, self._HALFTONE)
                self._gdi32.SetBrushOrgEx(dc, 0, 0, None)
            else:
                self._gdi32.SetStretchBltMode(dc, self._COLORONCOLOR)
            self._gdi32.StretchDIBits(
                dc,
                0, 0, width, height,
                0, 0, frame_width, frame_height,
                pixels.ctypes.data,
                self._ctypes.byref(self._info),
                self._DIB_RGB_COLORS,
                self._SRCCOPY,
            )
        finally:
            self._user32.ReleaseDC(hwnd, dc)


class _VerticalBlank:
    """Waits for the vertical blank of the monitor a window is on, as Chromium does
    (``D3DKMTWaitForVerticalBlankEvent``): exact refresh timing whatever the compositor does."""

    _MONITOR_DEFAULTTONEAREST = 2

    def __init__(self, ctypes, wintypes, user32, gdi32) -> None:
        class OPENADAPTERFROMHDC(ctypes.Structure):
            _fields_ = [
                ("hDc", wintypes.HDC),
                ("hAdapter", wintypes.UINT),
                ("AdapterLuidLowPart", wintypes.DWORD),
                ("AdapterLuidHighPart", wintypes.LONG),
                ("VidPnSourceId", wintypes.UINT),
            ]

        class WAITFORVERTICALBLANKEVENT(ctypes.Structure):
            _fields_ = [
                ("hAdapter", wintypes.UINT),
                ("hDevice", wintypes.UINT),
                ("VidPnSourceId", wintypes.UINT),
            ]

        class CLOSEADAPTER(ctypes.Structure):
            _fields_ = [("hAdapter", wintypes.UINT)]

        class MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32),
            ]

        self._ctypes = ctypes
        self._open_type = OPENADAPTERFROMHDC
        self._wait_type = WAITFORVERTICALBLANKEVENT
        self._close_type = CLOSEADAPTER
        self._monitor_info_type = MONITORINFOEXW
        user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        user32.MonitorFromWindow.restype = wintypes.HMONITOR
        user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFOEXW)]
        user32.GetMonitorInfoW.restype = wintypes.BOOL
        gdi32.CreateDCW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p]
        gdi32.CreateDCW.restype = wintypes.HDC
        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        gdi32.DeleteDC.restype = wintypes.BOOL
        gdi32.D3DKMTOpenAdapterFromHdc.argtypes = [ctypes.POINTER(OPENADAPTERFROMHDC)]
        gdi32.D3DKMTOpenAdapterFromHdc.restype = ctypes.c_long
        gdi32.D3DKMTWaitForVerticalBlankEvent.argtypes = [ctypes.POINTER(WAITFORVERTICALBLANKEVENT)]
        gdi32.D3DKMTWaitForVerticalBlankEvent.restype = ctypes.c_long
        gdi32.D3DKMTCloseAdapter.argtypes = [ctypes.POINTER(CLOSEADAPTER)]
        gdi32.D3DKMTCloseAdapter.restype = ctypes.c_long
        self._user32 = user32
        self._gdi32 = gdi32
        self._monitor = None
        self._wait_args = None
        self._checked_monitor_at = 0.0

    def wait(self, hwnd: int) -> bool:
        now = time.perf_counter()
        if self._wait_args is None or now - self._checked_monitor_at > 1.0:
            self._checked_monitor_at = now
            self._follow_monitor(hwnd)
        if self._wait_args is None:
            return False
        if self._gdi32.D3DKMTWaitForVerticalBlankEvent(self._ctypes.byref(self._wait_args)) != 0:
            self.close()
            return False
        return True

    def _follow_monitor(self, hwnd: int) -> None:
        monitor = self._user32.MonitorFromWindow(hwnd, self._MONITOR_DEFAULTTONEAREST)
        if not monitor or (monitor == self._monitor and self._wait_args is not None):
            return
        self.close()
        info = self._monitor_info_type()
        info.cbSize = self._ctypes.sizeof(info)
        if not self._user32.GetMonitorInfoW(monitor, self._ctypes.byref(info)):
            return
        dc = self._gdi32.CreateDCW(None, info.szDevice, None, None)
        if not dc:
            return
        try:
            opened = self._open_type(hDc=dc)
            if self._gdi32.D3DKMTOpenAdapterFromHdc(self._ctypes.byref(opened)) != 0:
                return
        finally:
            self._gdi32.DeleteDC(dc)
        self._monitor = monitor
        self._wait_args = self._wait_type(
            hAdapter=opened.hAdapter, hDevice=0, VidPnSourceId=opened.VidPnSourceId
        )

    def close(self) -> None:
        if self._wait_args is None:
            return
        adapter = self._close_type(hAdapter=self._wait_args.hAdapter)
        self._wait_args = None
        self._monitor = None
        self._gdi32.D3DKMTCloseAdapter(self._ctypes.byref(adapter))


class _Source:
    def __init__(self, frame_buffer: TimestampFrameBuffer, now, generation: int) -> None:
        self.frame_buffer = frame_buffer
        self.now = now
        self.generation = generation


class GdiVideoPresenter:
    """Shows restored frames on a Tk widget from a thread of its own.

    While playing, the thread wakes at each vertical blank of the monitor (the compositor's
    ``DwmFlush`` where the driver can't say), takes the newest frame due by the time the next
    refresh reaches the screen and paints it with GDI. Each frame so
    stays up for a whole number of refreshes, as in a regular media player, whatever the Tk
    thread is busy with. Paused, it paints the frame it was given (or black) when asked to.
    """

    frame_format = FrameFormat(bgr=True, row_align=4)
    tick_seconds = 1 / 30

    def __init__(self, surface, *, gdi: _Gdi | None = None) -> None:
        self._surface = surface
        self._hwnd = int(surface.winfo_id())
        self._gdi = gdi or _Gdi()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closing = threading.Event()
        self._source: _Source | None = None
        self._current: PlayerFrame | None = None
        self._dirty = True
        self._refresh_seconds = _DEFAULT_REFRESH_SECONDS
        surface.bind("<Expose>", self._exposed, add="+")
        surface.bind("<Configure>", self._exposed, add="+")
        self._thread = threading.Thread(target=self._run, name="player-present", daemon=True)
        self._thread.start()

    @property
    def current(self) -> PlayerFrame | None:
        with self._lock:
            return self._current

    def show(self, frame: PlayerFrame | None) -> None:
        """Show ``frame`` (None: black) until the next ``show`` or ``play``."""
        with self._lock:
            self._current = frame
            self._dirty = True
        self._wake.set()

    def play(self, frame_buffer: TimestampFrameBuffer, now, generation: int) -> None:
        """Take frames of ``generation`` from ``frame_buffer`` as ``now()`` reaches them."""
        with self._lock:
            self._source = _Source(frame_buffer, now, generation)
        self._wake.set()

    def hold(self) -> None:
        """Stop taking frames; the one on screen stays."""
        with self._lock:
            self._source = None

    def redraw(self) -> None:
        with self._lock:
            self._dirty = True
        self._wake.set()

    def resize(self, _size: tuple[int, int]) -> None:
        self.redraw()

    def tick(self) -> None:
        pass

    def close(self) -> None:
        self._closing.set()
        self._wake.set()
        self._thread.join(timeout=2)

    def _exposed(self, _event=None) -> None:
        # Tk repaints the widget from idle callbacks queued with this event; paint over it after them.
        self._surface.after_idle(self.redraw)

    def _run(self) -> None:
        last = time.perf_counter()
        intervals: deque[float] = deque(maxlen=16)
        try:
            while not self._closing.is_set():
                with self._lock:
                    playing = self._source is not None
                waited = None
                if playing:
                    waited = self._gdi.wait_for_vblank(self._hwnd)
                    if waited is None:
                        time.sleep(max(0.001, last + self._refresh_seconds - time.perf_counter()))
                else:
                    intervals.clear()
                    if not self._wake.wait(_IDLE_REDRAW_SECONDS):
                        self.redraw()
                    self._wake.clear()
                now = time.perf_counter()
                interval, last = now - last, now
                if waited == "vblank" and 0.003 < interval < 0.05:
                    # The shortest recent wait is one refresh; longer ones skipped a refresh.
                    intervals.append(interval)
                    self._refresh_seconds = min(intervals)
                elif waited == "compositor" and interval < 0.003:
                    # The compositor had nothing to wait for (minimized, remote desktop): don't spin.
                    time.sleep(0.004)
                try:
                    self._present()
                except Exception:
                    logger.exception("Video player could not paint a frame")
                    self._closing.wait(0.1)
        finally:
            self._gdi.close()

    def _present(self) -> None:
        with self._lock:
            source = self._source
            if source is not None:
                # Newest frame due when this refresh reaches the screen, one refresh from now.
                due = source.frame_buffer.pop_due(source.now() + self._refresh_seconds)
                if due is not None and due.generation == source.generation:
                    self._current = due
                    self._dirty = True
            if not self._dirty:
                return
            self._dirty = False
            frame = self._current
        if self._gdi.visible(self._hwnd):
            self._gdi.paint(self._hwnd, frame)


def create_native_video_presenter(surface):
    if sys.platform != "win32":
        return None
    return GdiVideoPresenter(surface)
