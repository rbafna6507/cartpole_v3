"""Copy the validated immutable scalar state without recursive deep copies."""
from dataclasses import asdict, fields
from .protocol import State

_FIELDS=tuple(field.name for field in fields(State))


def state_payload(state):
    if type(state) is not State:return asdict(state)
    return {name:getattr(state,name) for name in _FIELDS}
