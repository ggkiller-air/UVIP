#!/usr/bin/env python3
"""Local single-sleeve diagnostic; no robot, network publishing, or recording."""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import serial

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jq_tactile_skin.protocol import FrameParser, SampleAssembler
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gear_sonic/scripts'))
from visualize_tactile import _render_region


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', required=True)
    ap.add_argument('--baud', type=int, default=921600)
    args = ap.parse_args()
    parser, assembler = FrameParser(), SampleAssembler()
    order = np.r_[128:256, 0:128]  # Existing sleeve viewer's channel layout.
    title = 'JuQiao sleeve - local USB test'
    raw = np.zeros(256, dtype=np.float32)
    baseline = None
    calibration = []
    calibrating = False
    last = 0.0
    start = report = time.monotonic()
    count = previous = 0
    hz = 0.0
    name = 'Waiting for data'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    fullscreen = True
    cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    try:
        with serial.Serial(args.port, args.baud, timeout=0.02, exclusive=True) as ser:
            print(f'Opened {args.port}, {args.baud} baud; RAW mode, no baseline subtraction.', flush=True)
            while True:
                chunk = ser.read(min(ser.in_waiting or 1, 65536))
                for packet in parser.feed(chunk):
                    sample = assembler.add_packet(packet, time.time())
                    if sample is None:
                        continue
                    raw = np.frombuffer(sample.raw, dtype=np.uint8).astype(np.float32)
                    name = sample.sensor_name
                    count += 1
                    last = time.monotonic()
                    if calibrating:
                        calibration.append(raw.copy())
                        if len(calibration) >= 100:
                            baseline = np.mean(calibration, axis=0)
                            calibrating = False
                            print('100-frame baseline ready (display only).', flush=True)
                now = time.monotonic()
                if now - report >= 2:
                    hz = (count - previous) / (now - report)
                    print(f'{name}: frames={count}, rate={hz:.1f}Hz, age={now-last if last else -1:.2f}s, raw_min={raw.min():.0f}, raw_max={raw.max():.0f}', flush=True)
                    previous, report = count, now
                values = raw if baseline is None else np.clip(raw - baseline, 0, 255)
                grid = values[order].reshape(16, 16).astype(np.uint8)
                vmax = max(int(grid.max()), 1)
                heat = _render_region(grid, cell_px=32, vmax=vmax)
                canvas = np.full((655, 740, 3), 25, dtype=np.uint8)
                canvas[80:592, 114:626] = heat
                stale = not last or now-last > 0.5
                mode = 'RAW 0..255' if baseline is None else 'BASELINE SUBTRACTED 0..255'
                lines = [f'{name} | {mode} | AUTO scale 0..{vmax}',
                         f'{"STALE / NO DATA" if stale else "LIVE"} | {hz:.1f} Hz | frames {count} | max {values.max():.0f}',
                         'c: zero (release first); r: raw; f: fullscreen; q/Esc: quit',
                         f'Calibrating {len(calibration)}/100' if calibrating else '16x16 display; wire channels 129..256 then 1..128']
                for line, y in zip(lines, (26, 56, 620, 645)):
                    cv2.putText(canvas, line, (12,y), cv2.FONT_HERSHEY_SIMPLEX, .53, (225,225,225), 1, cv2.LINE_AA)
                cv2.imshow(title, canvas)
                key = cv2.waitKey(15) & 255
                if key in (27, ord('q')) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord('c'):
                    calibration, calibrating = [], True
                if key == ord('r'):
                    baseline, calibrating = None, False
                if key == ord('f'):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
