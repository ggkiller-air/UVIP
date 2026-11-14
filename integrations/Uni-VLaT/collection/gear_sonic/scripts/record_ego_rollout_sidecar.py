"""Read-only stereo recording, with local clocks and source timestamps.

AVI segments use nominal 30 FPS; index.jsonl is authoritative for timing.
Only newly received camera messages are saved (never cached stale frames).
"""
import argparse
import json
import signal
import time
from pathlib import Path

import cv2
from gear_sonic.camera.composed_camera import ComposedCameraClientSensor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--host', default='192.168.123.164')
    p.add_argument('--port', type=int, default=5555)
    p.add_argument('--duration', type=float, default=0, help='0 records until SIGINT/SIGTERM')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    names = ('ego_view_left', 'ego_view_right')
    (args.output / 'manifest.json').write_text(json.dumps(dict(
        host=args.host, port=args.port, streams=names, nominal_video_fps=30,
        timing='index.jsonl local monotonic and wall clocks; source timestamps preserved',
        semantics='Independent RGB camera subscription; MJPG video encoded as BGR',
    ), indent=2))
    stop = False

    def shutdown(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    client = ComposedCameraClientSensor(server_ip=args.host, port=args.port)
    writers = {}
    count = 0
    start = time.monotonic()
    try:
        with (args.output / 'index.jsonl').open('a', buffering=1) as index:
            while not stop and (not args.duration or time.monotonic()-start < args.duration):
                previous = client.idx
                data = client.read(blocking=False)
                if not data or client.idx == previous:
                    time.sleep(.003)
                    continue
                if not all(name in data['images'] for name in names):
                    continue
                mono, wall = time.monotonic_ns(), time.time_ns()
                segment, frame = divmod(count, 300)
                if frame == 0:
                    for writer in writers.values():
                        writer.release()
                    writers = {}
                    for name in names:
                        h, w = data['images'][name].shape[:2]
                        writer = cv2.VideoWriter(str(args.output / f'{name}_{segment:06d}.avi'),
                                                 cv2.VideoWriter_fourcc(*'MJPG'), 30, (w, h))
                        if not writer.isOpened():
                            raise RuntimeError(f'Cannot open video writer: {name}')
                        writers[name] = writer
                for name in names:
                    writers[name].write(cv2.cvtColor(data['images'][name], cv2.COLOR_RGB2BGR))
                index.write(json.dumps(dict(segment=segment, frame=frame,
                    monotonic_time_ns=mono, wall_time_ns=wall,
                    source_timestamps=data.get('timestamps', {})))+'\n')
                count += 1
    finally:
        for writer in writers.values():
            writer.release()
        client.close()
        (args.output / 'STOPPED.json').write_text(json.dumps(dict(
            frames=count, wall_time_ns=time.time_ns())))
        print(f'Saved {count} stereo frames', flush=True)


if __name__ == '__main__':
    main()
