"""Single-task, language-free L1 fusion with the native Ball Sorting sensors."""
from pathlib import Path
import hashlib


from adavip.manifeel.full_sensor_schema import IMAGE_KEYS
from adavip.manifeel.l1_dropout import L1DropoutObsEncoder, L1DropoutWorkspace
from adavip.manifeel.language_conditioning_dataset import LanguageConditioningDataset


class BallSensorEncoder(L1DropoutObsEncoder):
    """Use L1's fused 256D sensor state directly as the diffusion condition."""

    def forward(self, observations, presence=None):
        tokens = self.encode_sensor_tokens(observations)
        flags = None if presence is None else presence[:, :6]
        return self.fuse_state_tokens(tokens, flags)

    def language_embedding(self, observations):
        """Full-input diagnostics use sensor state alone."""
        return None

    def condition_state(self, state, language=None):
        return state

    def encode_tokens(self, observations):
        return self.encode_sensor_tokens(observations)

    def fuse_tokens(self, tokens, presence):
        return self.fuse_state_tokens(tokens, presence[:, :6])


class BallSensorDataset(LanguageConditioningDataset):
    """Cache the single task's original arrays in shared read-only memory."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.task_embeddings or len(self.groups) != 1:
            raise ValueError("Expected one task and no text embeddings")
        arrays = {key: self.groups[0]["data"][key][:] for key in (*IMAGE_KEYS, "state", "action")}
        for array in arrays.values():
            array.flags.writeable = False
        self.groups = [{"data": arrays}]


class BallSensorWorkspace(L1DropoutWorkspace):
    """Retain L1 training, omitting language and the state-removal intervention."""

    def _validate_input_protocol(self):
        if (self.cfg.policy.obs_encoder.variant != "sensor_only"
                or self.cfg.policy.full_input_probability != .95
                or list(self.cfg.policy.mask_weights) != [1, 1, 1, 1, 1, 0, 0, 1, 1]):
            raise ValueError("Unexpected sensor-only dropout configuration")

    def _source_fingerprint(self):
        digest = hashlib.sha256(super()._source_fingerprint().encode())
        digest.update(Path(__file__).read_bytes())
        return digest.hexdigest()
