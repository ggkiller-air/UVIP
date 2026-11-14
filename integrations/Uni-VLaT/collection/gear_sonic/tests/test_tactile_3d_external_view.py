from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import tempfile
import unittest

import numpy as np

from gear_sonic.scripts.tactile_3d_opencv_viewer import (
    PANEL_WIDTH,
    _overlay,
    _wrap_text,
)
from gear_sonic.tactile_3d.external_view import (
    FramePublisher,
    FrameReader,
    HEADER,
    send_command,
)


class _FakeCv2:
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 0

    @staticmethod
    def getTextSize(value, _font, scale, _thickness):
        return ((round(len(value) * 10 * scale), round(18 * scale)), 0)

    @staticmethod
    def putText(*_args, **_kwargs):
        return None


class ExternalViewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.frame = self.root / "frames.mmap"
        self.commands = self.root / "commands.sock"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_round_trip_returns_only_complete_new_frames(self) -> None:
        reader = FrameReader(self.frame)
        self.assertIsNone(reader.read_latest())
        with FramePublisher(self.frame, self.commands, 8, 6) as publisher:
            image = np.arange(6 * 8 * 4, dtype=np.uint8).reshape(6, 8, 4)
            metadata = {"dataset": "desk", "frame": 7, "playing": True}
            publisher.publish(image, metadata)
            result = reader.read_latest()
            self.assertIsNotNone(result)
            actual, actual_metadata = result
            np.testing.assert_array_equal(actual, image)
            self.assertEqual(actual_metadata, metadata)
            self.assertIsNone(reader.read_latest())

            publisher.publish(np.zeros((6, 8, 3), dtype=np.uint8), {"frame": 8})
            result = reader.read_latest()
            self.assertEqual(result[0].shape, (6, 8, 3))
            self.assertEqual(result[1]["frame"], 8)
        reader.close()
        self.assertFalse(self.frame.exists())
        self.assertFalse(self.commands.exists())

    def test_reader_rejects_in_progress_sequence(self) -> None:
        reader = FrameReader(self.frame)
        with FramePublisher(self.frame, self.commands, 2, 2) as publisher:
            publisher.publish(np.zeros((2, 2, 4), dtype=np.uint8), {"frame": 0})
            self.assertIsNotNone(reader.read_latest())
            assert publisher._map is not None
            header = list(HEADER.unpack_from(publisher._map, 0))
            header[1] += 1
            HEADER.pack_into(publisher._map, 0, *header)
            self.assertIsNone(reader.read_latest())
        reader.close()

    def test_command_round_trip_and_validation(self) -> None:
        with FramePublisher(self.frame, self.commands, 4, 3) as publisher:
            self.assertTrue(send_command(self.commands, "play_pause"))
            self.assertTrue(send_command(self.commands, "frame", -1))
            self.assertTrue(send_command(self.commands, "seek", 11))
            self.assertEqual(
                publisher.poll_commands(),
                [("play_pause", None), ("frame", -1), ("seek", 11)],
            )
            client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                client.sendto(b"not-json", os.fspath(self.commands))
                client.sendto(
                    json.dumps({"command": "quit", "value": 1}).encode(),
                    os.fspath(self.commands),
                )
            finally:
                client.close()
            self.assertEqual(publisher.poll_commands(), [])

        self.assertFalse(send_command(self.commands, "quit"))
        with self.assertRaises(ValueError):
            send_command(self.commands, "frame", 0)
        with self.assertRaises(ValueError):
            send_command(self.commands, "unknown")

    def test_rejects_invalid_images_metadata_dimensions_and_symlinks(self) -> None:
        with self.assertRaises(ValueError):
            FramePublisher(self.frame, self.commands, 0, 4)
        with FramePublisher(self.frame, self.commands, 4, 3) as publisher:
            with self.assertRaises(ValueError):
                publisher.publish(np.zeros((3, 5, 4), dtype=np.uint8), {})
            with self.assertRaises(ValueError):
                publisher.publish(np.zeros((3, 4, 4), dtype=np.float32), {})
            with self.assertRaises(ValueError):
                publisher.publish(
                    np.zeros((3, 4, 4), dtype=np.uint8),
                    {"text": "x" * (20 * 1024)},
                )

        target = self.root / "target"
        target.write_bytes(b"")
        self.frame.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            FrameReader(self.frame).read_latest()

    def test_side_panel_never_modifies_or_covers_the_render(self) -> None:
        image = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
        composed = _overlay(
            _FakeCv2,
            image,
            {
                "dataset": "desk_sweep_merged_clean",
                "episode": 3,
                "frame": 7,
                "frame_count": 20,
                "time": 0.14,
                "duration": 0.4,
                "playing": True,
                "status": "Ready",
                "task": "Use your forearm to sweep all objects across the divider.",
            },
        )
        self.assertEqual(composed.shape, (48, 64 + PANEL_WIDTH, 3))
        np.testing.assert_array_equal(composed[:, :64], image)
        self.assertTrue(np.all(composed[:, 64:] == np.asarray((18, 22, 28))))

    def test_side_panel_wraps_text_by_pixel_width(self) -> None:
        maximum = 90
        lines = _wrap_text(
            _FakeCv2,
            "one two three four five six seven eight",
            maximum,
            0.5,
        )
        self.assertGreater(len(lines), 1)
        for line in lines:
            width = _FakeCv2.getTextSize(line, 0, 0.5, 1)[0][0]
            self.assertLessEqual(width, maximum)


if __name__ == "__main__":
    unittest.main()
