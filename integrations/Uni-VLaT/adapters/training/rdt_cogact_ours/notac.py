"""NoTac contract and proprioception path. No tactile tokens or auxiliary heads."""
from torch import nn
from .vendor.embodiment_conditioned_mlp import SmallMLP


def is_notac(c):
    return c.get('method') == 'notac'


def validate_method(c):
    if is_notac(c):
        assert c['use_tactile'] is False and c['temporal'] is False
        assert c['predictor_source'] is None and c['prediction_targets'] == {}
        assert c['tactile_history_offsets'] == [] and c['future_offsets'] == []
        assert all(c['lambda_'+k] == 0 for k in ('tactile','state','vision'))
    else:
        assert c['method'] == 'ours'
        assert c['prediction_targets'] == dict(tactile='absolute',state='absolute',vision='absolute')
        assert (c['lambda_tactile'],c['lambda_state'],c['lambda_vision']) == (.05,.005,.005)


class StateOnly(nn.Module):
    """Same state MLP dimensions as OURS; deliberately no teacher/predictors."""
    def __init__(self, trunk_dim, state_dim=1024, hidden_dim=512, **unused):
        super().__init__()
        self.state = SmallMLP(46,hidden_dim,state_dim)
        self.state_to_trunk = nn.Linear(state_dim,trunk_dim)

    def forward(self, state):
        return self.state_to_trunk(self.state(state))[:,None]


def audit_notac(model):
    forbidden=('tactile','temporal','teacher','predictor','input_gate','slot_position')
    bad=[n for n in model.state_dict() if any(k in n for k in forbidden)]
    assert not bad, ('NoTac contains forbidden parameters',bad)
    return dict(tactile_tokens=0,auxiliary_heads=0,teacher_encoders=0,
                loss='action_only',forbidden_parameter_names=bad)
