#!/usr/bin/env python3
"""Display the latest offscreen Isaac frame and send local replay commands."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time

import numpy as np

from gear_sonic.tactile_3d.external_view import FrameReader, send_command


WINDOW = "Merged-clean G1 Tactile Browser (READ-ONLY)"
PANEL_WIDTH = 360
DISPLAY_HEIGHT = 720
USER_CANCEL_BEFORE_READY = 75
QUIT_RETRY_SECONDS = 3.0
LEFT_KEYS = frozenset((81, 2424832, 65361))
UP_KEYS = frozenset((82, 2490368, 65362))
RIGHT_KEYS = frozenset((83, 2555904, 65363))
DOWN_KEYS = frozenset((84, 2621440, 65364))
PAGE_UP_KEYS = frozenset((2162688, 65365))
PAGE_DOWN_KEYS = frozenset((2228224, 65366))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-file", type=Path, required=True)
    parser.add_argument("--command-socket", type=Path, required=True)
    return parser.parse_args()


def _display_image(cv2, image: np.ndarray) -> np.ndarray:
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _text(cv2, canvas, value: str, origin: tuple[int, int], scale: float = 0.52) -> None:
    cv2.putText(
        canvas,
        value,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )


def _wrap_text(cv2, value: str, max_width: int, scale: float) -> list[str]:
    """Wrap text by rendered pixel width so the side panel never clips it."""
    words = value.split()
    if not words:
        return [""]
    lines: list[str] = []
    line = words[0]
    for word in words[1:]:
        candidate = f"{line} {word}"
        width = cv2.getTextSize(
            candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
        )[0][0]
        if width <= max_width:
            line = candidate
        else:
            lines.append(line)
            line = word
    lines.append(line)
    return lines


def _overlay(cv2, image: np.ndarray, metadata: dict[str, object]) -> np.ndarray:
    height, width = image.shape[:2]
    canvas = np.full(
        (height, width + PANEL_WIDTH, 3), (18, 22, 28), dtype=image.dtype
    )
    canvas[:, :width] = image
    panel_x = width + 16
    text_width = PANEL_WIDTH - 32

    dataset = metadata.get("dataset") or "single episode"
    episode = metadata.get("episode")
    frame = int(metadata.get("frame", 0))
    frame_count = max(int(metadata.get("frame_count", 1)), 1)
    elapsed = float(metadata.get("time", 0.0))
    duration = float(metadata.get("duration", 0.0))
    state = "PLAYING" if metadata.get("playing") else "PAUSED"
    y = 28
    for line in _wrap_text(cv2, f"Dataset: {dataset}", text_width, 0.52)[:2]:
        _text(cv2, canvas, line, (panel_x, y), 0.52)
        y += 23
    _text(cv2, canvas, f"Episode: {episode}   {state}", (panel_x, y), 0.52)
    y += 27
    _text(
        cv2,
        canvas,
        f"Frame {frame + 1}/{frame_count}",
        (panel_x, y),
    )
    y += 22
    _text(cv2, canvas, f"Time {elapsed:.2f}/{duration:.2f}s", (panel_x, y))
    y += 22
    for line in _wrap_text(
        cv2, f"Status: {metadata.get('status', 'Ready')}", text_width, 0.44
    )[:2]:
        _text(cv2, canvas, line, (panel_x, y), 0.44)
        y += 19

    y += 9
    _text(cv2, canvas, "Task", (panel_x, y), 0.52)
    y += 23
    task = str(metadata.get("task") or "")
    for line in _wrap_text(cv2, task, text_width, 0.43)[:6]:
        _text(cv2, canvas, line, (panel_x, y), 0.43)
        y += 19

    _text(
        cv2,
        canvas,
        "RECORDED: robot pose + tactile intensity",
        (panel_x, height - 157),
        0.36,
    )
    _text(
        cv2,
        canvas,
        "Garment shape: kinematic visual proxy",
        (panel_x, height - 135),
        0.36,
    )
    _text(
        cv2,
        canvas,
        "Taxels: repo mapping; sleeves uncalibrated",
        (panel_x, height - 113),
        0.36,
    )
    _text(
        cv2,
        canvas,
        "Space   play / pause",
        (panel_x, height - 91),
        0.40,
    )
    _text(
        cv2,
        canvas,
        "Left/Right frame   Up/Down episode",
        (panel_x, height - 69),
        0.37,
    )
    _text(
        cv2,
        canvas,
        "PgUp/PgDn dataset   R restart",
        (panel_x, height - 47),
        0.37,
    )
    _text(
        cv2,
        canvas,
        "Q/Esc quit   READ-ONLY",
        (panel_x, height - 25),
        0.40,
    )
    return canvas


def _placeholder(cv2, width: int = 960, height: int = 720) -> np.ndarray:
    image = np.full((height, width, 3), (24, 28, 34), dtype=np.uint8)
    _text(cv2, image, "Starting Isaac Sim offscreen renderer...", (40, height // 2), 0.72)
    _text(cv2, image, "Source datasets are mounted read-only.", (40, height // 2 + 34), 0.54)
    _text(
        cv2,
        image,
        "Controls are queued until the renderer connects.",
        (40, height // 2 + 64),
        0.48,
    )
    return _overlay(
        cv2,
        image,
        {
            "dataset": "Waiting for renderer",
            "episode": "-",
            "frame": 0,
            "frame_count": 1,
            "time": 0.0,
            "duration": 0.0,
            "playing": False,
            "status": "Starting Isaac Sim...",
            "task": "Controls are queued until the renderer connects.",
        },
    )


def main() -> int:
    args = parse_args()
    import cv2

    reader = FrameReader(args.frame_file)
    latest_image: np.ndarray | None = None
    latest_metadata: dict[str, object] = {}
    trackbar_limit = 1
    setting_trackbar = False
    pending_commands: deque[tuple[str, int | None]] = deque()
    closing = False
    closing_deadline: float | None = None
    window_visible = True

    def command(name: str, value: int | None = None) -> bool:
        if send_command(args.command_socket, name, value):
            return True
        pending_commands.append((name, value))
        return False

    def seek(value: int) -> None:
        if not setting_trackbar and latest_metadata:
            command("seek", int(value))

    window_flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_GUI_NORMAL", 0)
    window_flags |= getattr(cv2, "WINDOW_KEEPRATIO", 0)
    cv2.namedWindow(WINDOW, window_flags)
    cv2.createTrackbar("Frame", WINDOW, 0, trackbar_limit, seek)
    cv2.imshow(WINDOW, _placeholder(cv2))
    display_width = round((960 + PANEL_WIDTH) * DISPLAY_HEIGHT / 720)
    cv2.resizeWindow(WINDOW, display_width, DISPLAY_HEIGHT)
    cv2.waitKey(1)
    try:
        while True:
            while pending_commands:
                name, value = pending_commands[0]
                if not send_command(args.command_socket, name, value):
                    break
                pending_commands.popleft()
            if closing and not pending_commands:
                break
            if closing:
                assert closing_deadline is not None
                if time.monotonic() >= closing_deadline:
                    return USER_CANCEL_BEFORE_READY
                if window_visible:
                    cv2.waitKey(10)
                time.sleep(0.04)
                continue

            update = reader.read_latest()
            if update is not None:
                rgba, latest_metadata = update
                latest_image = _display_image(cv2, rgba)
                new_limit = max(int(latest_metadata.get("frame_count", 1)) - 1, 1)
                setting_trackbar = True
                try:
                    if new_limit != trackbar_limit:
                        cv2.setTrackbarMax("Frame", WINDOW, new_limit)
                        trackbar_limit = new_limit
                    cv2.setTrackbarPos(
                        "Frame", WINDOW, int(latest_metadata.get("frame", 0))
                    )
                finally:
                    setting_trackbar = False

            if not window_visible:
                time.sleep(0.05)
                continue
            shown = (
                _overlay(cv2, latest_image, latest_metadata)
                if latest_image is not None
                else _placeholder(cv2)
            )
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKeyEx(10)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                window_visible = False
                closing = True
                closing_deadline = time.monotonic() + QUIT_RETRY_SECONDS
                if not any(name == "quit" for name, _ in pending_commands):
                    command("quit")
                continue
            if key in (-1, 255):
                time.sleep(0.005)
                continue
            if key in (27, ord("q"), ord("Q")):
                closing = True
                closing_deadline = time.monotonic() + QUIT_RETRY_SECONDS
                if not any(name == "quit" for name, _ in pending_commands):
                    command("quit")
                continue
            if key == 32:
                command("play_pause")
            elif key in LEFT_KEYS:
                command("frame", -1)
            elif key in RIGHT_KEYS:
                command("frame", 1)
            elif key in UP_KEYS:
                command("episode", -1)
            elif key in DOWN_KEYS:
                command("episode", 1)
            elif key in PAGE_UP_KEYS:
                command("dataset", -1)
            elif key in PAGE_DOWN_KEYS:
                command("dataset", 1)
            elif key in (ord("r"), ord("R")):
                command("restart")
    finally:
        reader.close()
        try:
            cv2.destroyWindow(WINDOW)
        except cv2.error:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
