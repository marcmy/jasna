"""The video player on its own, without the main Jasna window: ``jasna --player [VIDEO]``.

It loads only what the player needs and plays ``VIDEO`` at once, so Jasna can be set as the
program that opens video files ("Open with")."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def player_video_argument(argv: list[str]) -> Path | None:
    """The video named after ``--player`` in ``argv`` (the arguments after the program), if any."""
    rest = list(argv)
    if rest[:1] == ["--player"]:
        rest = rest[1:]
    for argument in rest:
        if argument and not argument.startswith("-"):
            return Path(argument)
    return None


def run_player(video: Path | None) -> None:
    import customtkinter as ctk

    from jasna.bootstrap import configure_process
    from jasna.gpu_choice import limit_cuda_to_chosen_gpu
    from jasna.gui import scaling
    from jasna.gui.branding import install_window_icon
    from jasna.gui.font_backend import font_backend_error, font_backend_problem, inspect_font_backend
    from jasna.gui.locales import get_locale, t
    from jasna.gui.models import PresetManager
    from jasna.gui.theme import apply_ui_fonts
    from jasna.gui.video_player import _PLAYER_MIN_SIZE, VideoPlayerDialog
    from jasna._frozen import is_frozen
    from jasna import os_utils

    configure_process()
    unusable_gpu = limit_cuda_to_chosen_gpu()
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[logging.StreamHandler()])
    from jasna.media.ffmpeg_log import log_ffmpeg_errors

    log_ffmpeg_errors()
    if unusable_gpu is not None:
        logger.warning("The graphics card picked in Options can't be used (%s); Jasna picks one itself", unusable_gpu)

    scaling.activate_static_dpi(_PLAYER_MIN_SIZE)
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    root.withdraw()
    font_status = inspect_font_backend(root)
    if font_backend_problem(font_status) is not None:
        from tkinter import messagebox

        messagebox.showerror("Jasna GUI font error", font_backend_error(font_status, frozen=is_frozen()), parent=root)
        root.destroy()
        return
    apply_ui_fonts(sys.platform, get_locale().current_language)
    root.title(t("player_title"))
    icon = install_window_icon(root)
    try:
        from tkinterdnd2 import TkinterDnD

        TkinterDnD._require(root)
    except (ImportError, RuntimeError):
        logger.debug("Drag and drop is not available", exc_info=True)

    from jasna import license_status

    license_status.start_pc_license_refresh()
    preset_manager = PresetManager()
    _name, settings = preset_manager.resolve(preset_manager.get_last_selected())
    if video is not None and not video.is_file():
        logger.warning("Video not found: %s", video)
        video = None
    VideoPlayerDialog(
        root,
        settings,
        initial_path=video,
        on_closed=root.destroy,
        standalone=True,
        autoplay=video is not None,
    )
    root.mainloop()
    del icon
    os_utils.exit_without_joining_threads()


def main() -> None:
    """``jasna-player [VIDEO]``."""
    run_player(player_video_argument(sys.argv[1:]))
