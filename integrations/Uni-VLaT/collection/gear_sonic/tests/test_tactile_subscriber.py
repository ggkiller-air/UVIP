import msgpack
import numpy as np
import zmq

from gear_sonic.scripts.run_vla_inference import prepare_observation_from_sensors
from gear_sonic.utils.inference.tactile_subscriber import TACTILE_DEVICES, TactileSubscriber
from gear_sonic.utils.inference.vla_utils import blend_action_frame


class FakeSocket:
    def __init__(self):
        self.messages = []
        self.closed = False

    def recv_multipart(self, _flags):
        if not self.messages:
            raise zmq.Again()
        return self.messages.pop(0)

    def close(self, linger=0):
        assert linger == 0
        self.closed = True


def message(device: str, value: int):
    return [
        f"tactile.{device}".encode(),
        msgpack.packb({"host_time": 1.0}),
        np.full(256, value, dtype=np.uint8).tobytes(),
    ]


def timed_message(device: str, value: int, host_time: float):
    return [
        f"tactile.{device}".encode(),
        msgpack.packb({"host_time": host_time, "device": device}),
        np.full(256, value, dtype=np.uint8).tobytes(),
    ]


def test_requires_all_three_fresh_devices():
    now = [10.0]
    socket = FakeSocket()
    subscriber = TactileSubscriber(socket=socket, max_age_sec=0.1, clock=lambda: now[0])

    socket.messages.extend(message(device, i) for i, device in enumerate(TACTILE_DEVICES))
    frames = subscriber.read()
    assert frames is not None
    for i, device in enumerate(TACTILE_DEVICES):
        np.testing.assert_array_equal(frames[device], np.full(256, i, dtype=np.uint8))

    now[0] += 0.11
    assert subscriber.read() is None
    assert subscriber.status() == "stale tactile streams: vest, left_arm, right_arm"


def test_drains_to_latest_valid_frame_and_ignores_malformed_messages():
    socket = FakeSocket()
    subscriber = TactileSubscriber(socket=socket, clock=lambda: 1.0)
    socket.messages.extend(
        [
            message("vest", 1),
            message("vest", 9),
            [b"tactile.left_arm", b"invalid", bytes(256)],
            message("left_arm", 2),
            message("right_arm", 3),
        ]
    )

    frames = subscriber.read()
    assert frames is not None
    assert np.all(frames["vest"] == 9)
    assert np.all(frames["left_arm"] == 2)
    assert np.all(frames["right_arm"] == 3)

    subscriber.close()
    assert socket.closed


def test_trace_metadata_records_source_age_and_freshness():
    now = [20.0]
    socket = FakeSocket()
    subscriber = TactileSubscriber(socket=socket, clock=lambda: now[0])
    socket.messages.extend(
        timed_message(device, i, 100.0 + i)
        for i, device in enumerate(TACTILE_DEVICES)
    )
    assert subscriber.read() is not None
    first = subscriber.trace_metadata()
    assert all(first["devices"][device]["is_new_since_previous_read"] for device in TACTILE_DEVICES)
    assert first["devices"]["left_arm"]["source_header"]["host_time"] == 101.0
    assert first["devices"]["vest"]["age_sec"] == 0.0

    now[0] += 0.01
    assert subscriber.read() is not None
    second = subscriber.trace_metadata()
    assert not any(
        second["devices"][device]["is_new_since_previous_read"]
        for device in TACTILE_DEVICES
    )
    assert np.isclose(second["devices"]["right_arm"]["age_sec"], 0.01)


def test_ema_processes_every_queued_source_sample():
    socket = FakeSocket()
    subscriber = TactileSubscriber(socket=socket, clock=lambda: 1.0, ema_tau_sec=0.1)
    for device in TACTILE_DEVICES:
        socket.messages.append(timed_message(device, 0, 10.0))
        socket.messages.append(timed_message(device, 100, 10.02))

    frames = subscriber.read()
    assert frames is not None
    for device in TACTILE_DEVICES:
        np.testing.assert_array_equal(frames[device], np.full(256, 18, dtype=np.uint8))
    assert subscriber.trace_metadata()["ema_tau_sec"] == 0.1


def test_history_uses_publisher_time_at_training_cadence():
    socket = FakeSocket()
    subscriber = TactileSubscriber(socket=socket, clock=lambda: 1.0)
    for step in range(7):
        source_time = 10.0 + 0.01 * step
        for device_offset, device in enumerate(TACTILE_DEVICES):
            socket.messages.append(timed_message(device, 10 * step + device_offset, source_time))

    history = subscriber.read_history(length=4, sample_period_sec=0.02)
    assert history is not None
    for device_offset, device in enumerate(TACTILE_DEVICES):
        assert history[device].shape == (4, 256)
        np.testing.assert_array_equal(
            history[device][:, 0],
            np.array([device_offset, 20 + device_offset, 40 + device_offset, 60 + device_offset]),
        )
    metadata = subscriber.trace_metadata()["history"]
    assert metadata["mode"] == "publisher_source_time_causal"
    assert np.isclose(metadata["devices"]["vest"]["selected_span_sec"], 0.06)


def test_history_waits_until_full_training_span_is_available():
    socket = FakeSocket()
    subscriber = TactileSubscriber(socket=socket, clock=lambda: 1.0)
    for step in range(3):
        for device in TACTILE_DEVICES:
            socket.messages.append(timed_message(device, step, 10.0 + 0.01 * step))

    assert subscriber.read_history(length=4, sample_period_sec=0.02) is None
    assert subscriber.status().startswith("warming tactile history:")


def test_action_chunk_blend_reaches_new_frame_exactly():
    previous = np.array([0.0, 2.0], dtype=np.float32)
    current = np.array([10.0, 6.0], dtype=np.float32)
    np.testing.assert_allclose(blend_action_frame(previous, current, 0, 5), [2.0, 2.8])
    np.testing.assert_allclose(blend_action_frame(previous, current, 4, 5), current)


class StaticSource:
    def __init__(self, value):
        self.value = value

    def read(self):
        return self.value

    def get_msg(self):
        return self.value


class StaticHistorySource(StaticSource):
    def read_history(self, length, sample_period_sec):
        assert length == 4
        assert sample_period_sec == 0.02
        return {
            device: np.repeat(value[np.newaxis, :], length, axis=0)
            for device, value in self.value.items()
        }


class FakeRobotModel:
    groups = {
        "left_leg": np.arange(0, 6),
        "right_leg": np.arange(6, 12),
        "waist": np.arange(12, 15),
        "left_arm": np.arange(15, 22),
        "right_arm": np.arange(22, 29),
        "left_hand": np.arange(29, 36),
        "right_hand": np.arange(36, 43),
    }
    num_joints = 43

    def get_configuration_from_actuated_joints(self, **_kwargs):
        return np.arange(self.num_joints, dtype=np.float32)

    def get_joint_group_indices(self, group):
        return self.groups[group]


def test_observation_builder_forwards_current_stereo_state_and_tactile():
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    camera = StaticSource(
        {
            "images": {"ego_view_left": image, "ego_view_right": image.copy()},
            "timestamps": {"ego_view_left": 1.0, "ego_view_right": 1.0},
        }
    )
    state = StaticSource(
        {
            "body_q": np.zeros(29, dtype=np.float32),
            "left_hand_q": np.zeros(7, dtype=np.float32),
            "right_hand_q": np.zeros(7, dtype=np.float32),
            "base_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        }
    )
    tactile = StaticSource(
        {device: np.full(256, i, dtype=np.uint8) for i, device in enumerate(TACTILE_DEVICES)}
    )

    observation = prepare_observation_from_sensors(
        camera,
        state,
        FakeRobotModel(),
        "move the bucket",
        tactile_subscriber=tactile,
    )

    assert observation is not None
    assert set(observation["video"]) == {"ego_view_left", "ego_view_right"}
    assert observation["video"]["ego_view_left"].shape == (1, 1, 12, 16, 3)
    assert tuple(observation["state"]) == (
        "left_arm",
        "right_arm",
        "waist",
        "left_leg",
        "right_leg",
        "left_hand",
        "right_hand",
        "projected_gravity",
    )
    assert all(observation["tactile"][device].shape == (1, 1, 256) for device in TACTILE_DEVICES)


def test_observation_builder_forwards_explicit_source_time_history():
    camera, state = _static_observation_sources()
    tactile = StaticHistorySource(
        {device: np.full(256, i, dtype=np.uint8) for i, device in enumerate(TACTILE_DEVICES)}
    )
    observation = prepare_observation_from_sensors(
        camera,
        state,
        FakeRobotModel(),
        "walk on back contact",
        tactile_subscriber=tactile,
        tactile_history_length=4,
        tactile_history_period_sec=0.02,
    )

    assert observation is not None
    assert all(observation["tactile"][device].shape == (1, 4, 256) for device in TACTILE_DEVICES)


def _static_observation_sources():
    image = np.zeros((12, 16, 3), dtype=np.uint8)
    camera = StaticSource(
        {
            "images": {"ego_view_left": image, "ego_view_right": image.copy()},
            "timestamps": {"ego_view_left": 1.0, "ego_view_right": 1.0},
        }
    )
    state = StaticSource(
        {
            "body_q": np.zeros(29, dtype=np.float32),
            "left_hand_q": np.zeros(7, dtype=np.float32),
            "right_hand_q": np.zeros(7, dtype=np.float32),
            "base_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        }
    )
    return camera, state


def test_observation_builder_can_synthesize_strict_zero_tactile():
    camera, state = _static_observation_sources()
    observation = prepare_observation_from_sensors(
        camera,
        state,
        FakeRobotModel(),
        "move the bucket",
        use_tactile=False,
        zero_tactile_observation=True,
    )

    assert observation is not None
    assert set(observation["tactile"]) == set(TACTILE_DEVICES)
    for device in TACTILE_DEVICES:
        value = observation["tactile"][device]
        assert value.shape == (1, 1, 256)
        assert value.dtype == np.uint8
        assert not value.any()


def test_observation_builder_rejects_live_and_zero_tactile_together():
    camera, state = _static_observation_sources()
    try:
        prepare_observation_from_sensors(
            camera,
            state,
            FakeRobotModel(),
            "move the bucket",
            use_tactile=True,
            zero_tactile_observation=True,
        )
    except ValueError as exc:
        assert "mutually exclusive" in str(exc)
    else:
        raise AssertionError("conflicting tactile modes were accepted")
