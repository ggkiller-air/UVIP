"""Local shared-memory transport for the merged-clean OpenCV viewer."""

from __future__ import annotations

import errno
import json
import mmap
import os
from pathlib import Path
import socket
import stat
import struct
from typing import Any, Mapping

import numpy as np


MAGIC = b"G3DVIEW1"
HEADER = struct.Struct("<8sQIIIII")
HEADER_SIZE = 64
METADATA_SIZE = 16 * 1024
PIXEL_OFFSET = HEADER_SIZE + METADATA_SIZE
MAX_DIMENSION = 4096
MAX_FRAME_BYTES = 128 * 1024 * 1024
MAX_COMMAND_BYTES = 512

_NO_VALUE_COMMANDS = frozenset(("play_pause", "restart", "quit"))
_DELTA_COMMANDS = frozenset(("frame", "episode", "dataset"))


def _absolute(path: str | Path) -> Path:
    return Path(path).expanduser().absolute()


def _reject_symlink_components(path: Path, *, include_leaf: bool = True) -> None:
    """Reject existing symlinks without resolving through them."""
    target = path if include_leaf else path.parent
    chain: list[Path] = []
    while target != target.parent:
        chain.append(target)
        target = target.parent
    for component in reversed(chain):
        try:
            info = os.lstat(component)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"IPC path must not contain symlinks: {component}")


def _validate_dimensions(width: int, height: int) -> tuple[int, int]:
    if isinstance(width, bool) or isinstance(height, bool):
        raise ValueError("frame dimensions must be integers")
    width, height = int(width), int(height)
    if not 1 <= width <= MAX_DIMENSION or not 1 <= height <= MAX_DIMENSION:
        raise ValueError(
            f"frame dimensions must be within 1..{MAX_DIMENSION}: {width}x{height}"
        )
    frame_bytes = width * height * 4
    if frame_bytes > MAX_FRAME_BYTES:
        raise ValueError("frame buffer exceeds the safety limit")
    return width, height


def _validate_command(command: object, value: object) -> tuple[str, int | None]:
    if not isinstance(command, str):
        raise ValueError("command must be a string")
    if command in _NO_VALUE_COMMANDS:
        if value is not None:
            raise ValueError(f"{command} does not accept a value")
        return command, None
    if command in _DELTA_COMMANDS:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
            raise ValueError(f"{command} requires value -1 or +1")
        return command, value
    if command == "seek":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("seek requires a non-negative integer")
        return command, value
    raise ValueError(f"unsupported viewer command: {command!r}")


def _command_payload(command: str, value: int | None) -> bytes:
    payload = json.dumps(
        {"command": command, "value": value},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(payload) > MAX_COMMAND_BYTES:
        raise ValueError("command payload is too large")
    return payload


class FramePublisher:
    """Publish only the newest RGB(A) frame and receive viewer commands."""

    def __init__(
        self,
        frame_path: str | Path,
        command_socket_path: str | Path,
        width: int,
        height: int,
    ) -> None:
        self.frame_path = _absolute(frame_path)
        self.command_socket_path = _absolute(command_socket_path)
        self.width, self.height = _validate_dimensions(width, height)
        if self.frame_path.parent != self.command_socket_path.parent:
            raise ValueError("frame file and command socket must share one directory")
        _reject_symlink_components(self.frame_path)
        _reject_symlink_components(self.command_socket_path)
        self.frame_path.parent.mkdir(parents=True, exist_ok=True)
        _reject_symlink_components(self.frame_path.parent)
        if self.frame_path.exists() or self.command_socket_path.exists():
            raise FileExistsError("external-view IPC paths must be new for each session")

        self._fd = -1
        self._map: mmap.mmap | None = None
        self._socket: socket.socket | None = None
        self._sequence = 0
        self._frame_identity: tuple[int, int] | None = None
        self._socket_identity: tuple[int, int] | None = None
        size = PIXEL_OFFSET + self.width * self.height * 4
        try:
            flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            self._fd = os.open(self.frame_path, flags, 0o600)
            os.ftruncate(self._fd, size)
            info = os.fstat(self._fd)
            self._frame_identity = (info.st_dev, info.st_ino)
            self._map = mmap.mmap(self._fd, size, access=mmap.ACCESS_WRITE)
            self._map[:HEADER_SIZE] = b"\0" * HEADER_SIZE
            HEADER.pack_into(
                self._map,
                0,
                MAGIC,
                0,
                self.width,
                self.height,
                0,
                0,
                0,
            )
            self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            self._socket.setblocking(False)
            self._socket.bind(os.fspath(self.command_socket_path))
            socket_info = os.lstat(self.command_socket_path)
            self._socket_identity = (socket_info.st_dev, socket_info.st_ino)
        except Exception:
            self.close()
            raise

    def publish(self, image: np.ndarray, metadata: Mapping[str, Any]) -> None:
        if self._map is None:
            raise RuntimeError("frame publisher is closed")
        array = np.asarray(image)
        expected_prefix = (self.height, self.width)
        if (
            array.dtype != np.uint8
            or array.ndim != 3
            or array.shape[:2] != expected_prefix
            or array.shape[2] not in (3, 4)
        ):
            raise ValueError(
                "image must be uint8 [height, width, 3 or 4] matching the publisher"
            )
        array = np.ascontiguousarray(array)
        metadata_bytes = json.dumps(
            dict(metadata),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        if len(metadata_bytes) > METADATA_SIZE:
            raise ValueError("frame metadata exceeds the fixed shared-memory limit")
        pixels = memoryview(array).cast("B")
        if len(pixels) > self.width * self.height * 4:
            raise ValueError("pixel payload exceeds the allocated frame buffer")

        odd = self._sequence + 1
        even = odd + 1
        HEADER.pack_into(
            self._map,
            0,
            MAGIC,
            odd,
            self.width,
            self.height,
            array.shape[2],
            len(pixels),
            len(metadata_bytes),
        )
        self._map[HEADER_SIZE : HEADER_SIZE + len(metadata_bytes)] = metadata_bytes
        self._map[PIXEL_OFFSET : PIXEL_OFFSET + len(pixels)] = pixels
        struct.pack_into("<Q", self._map, 8, even)
        self._sequence = even

    def poll_commands(self) -> list[tuple[str, int | None]]:
        if self._socket is None:
            return []
        commands: list[tuple[str, int | None]] = []
        while True:
            try:
                payload = self._socket.recv(MAX_COMMAND_BYTES + 1)
            except BlockingIOError:
                break
            if not payload or len(payload) > MAX_COMMAND_BYTES:
                continue
            try:
                raw = json.loads(payload.decode("utf-8"))
                if not isinstance(raw, dict) or set(raw) != {"command", "value"}:
                    raise ValueError("invalid command object")
                commands.append(_validate_command(raw["command"], raw["value"]))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                continue
        return commands

    @staticmethod
    def _unlink_owned(path: Path, identity: tuple[int, int] | None) -> None:
        if identity is None:
            return
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            return
        if (info.st_dev, info.st_ino) == identity:
            path.unlink()

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1
        self._unlink_owned(self.command_socket_path, self._socket_identity)
        self._unlink_owned(self.frame_path, self._frame_identity)
        self._socket_identity = None
        self._frame_identity = None

    def __enter__(self) -> "FramePublisher":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class FrameReader:
    """Consume complete frames only; a duplicate or in-progress frame is None."""

    def __init__(self, frame_path: str | Path) -> None:
        self.frame_path = _absolute(frame_path)
        _reject_symlink_components(self.frame_path, include_leaf=False)
        self._fd = -1
        self._map: mmap.mmap | None = None
        self._last_sequence = -1

    def _open(self) -> bool:
        if self._map is not None:
            return True
        try:
            _reject_symlink_components(self.frame_path)
            flags = os.O_RDONLY
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            self._fd = os.open(self.frame_path, flags)
        except FileNotFoundError:
            return False
        try:
            info = os.fstat(self._fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size < PIXEL_OFFSET:
                raise ValueError("external frame buffer is not a valid regular file")
            self._map = mmap.mmap(self._fd, info.st_size, access=mmap.ACCESS_READ)
        except Exception:
            os.close(self._fd)
            self._fd = -1
            raise
        return True

    def read_latest(self) -> tuple[np.ndarray, dict[str, Any]] | None:
        if not self._open():
            return None
        assert self._map is not None
        first = HEADER.unpack_from(self._map, 0)
        magic, sequence, width, height, channels, pixel_bytes, metadata_bytes = first
        if magic != MAGIC or sequence == 0 or sequence & 1:
            return None
        if sequence == self._last_sequence:
            return None
        _validate_dimensions(width, height)
        expected = width * height * channels
        if channels not in (3, 4) or pixel_bytes != expected:
            raise ValueError("external frame header contains an invalid pixel payload")
        if metadata_bytes > METADATA_SIZE:
            raise ValueError("external frame header contains oversized metadata")
        if PIXEL_OFFSET + pixel_bytes > len(self._map):
            raise ValueError("external frame payload exceeds its mapped file")
        metadata_raw = bytes(
            self._map[HEADER_SIZE : HEADER_SIZE + metadata_bytes]
        )
        pixels = bytes(self._map[PIXEL_OFFSET : PIXEL_OFFSET + pixel_bytes])
        second_sequence = struct.unpack_from("<Q", self._map, 8)[0]
        if second_sequence != sequence or second_sequence & 1:
            return None
        metadata = json.loads(metadata_raw.decode("utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("external frame metadata must be an object")
        image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, channels)
        self._last_sequence = sequence
        return image.copy(), metadata

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def send_command(
    command_socket_path: str | Path,
    command: str,
    value: int | None = None,
) -> bool:
    """Send one validated local command; False means the producer is not ready."""
    command, value = _validate_command(command, value)
    path = _absolute(command_socket_path)
    _reject_symlink_components(path)
    payload = _command_payload(command, value)
    client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        client.sendto(payload, os.fspath(path))
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ECONNREFUSED):
            return False
        raise
    finally:
        client.close()
    return True


__all__ = ("FramePublisher", "FrameReader", "send_command")
