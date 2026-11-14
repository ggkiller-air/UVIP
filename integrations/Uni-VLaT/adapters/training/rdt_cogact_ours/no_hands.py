"""Action padding for a G1 without physical hands."""
import numpy as np

def neutralize_hand_placeholders(state, action):
    assert state.ndim == action.ndim == 2
    assert state.shape[1] == 46 and action.shape[1] == 78
    assert np.isfinite(state).all() and np.isfinite(action).all()
    counts = {'state_nonzero_values': int(np.count_nonzero(state[:,29:43])),
              'action_nonzero_values': int(np.count_nonzero(action[:,64:]))}
    state = state.copy(); action = action.copy()
    state[:,29:43] = 0; action[:,64:] = 0
    return state, action, counts
