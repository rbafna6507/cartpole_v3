"""Source-explicit SI contracts shared by replay and future rig/simulation backends.

Timestamps belong to Session.clock_id. Validation is a software integration guard,
not a physical safety authority. Importing this module has no device side effects.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Protocol

UNITS = {'position': 'm', 'velocity': 'm/s', 'acceleration': 'm/s^2',
         'brake_direction': '1', 'angle': 'rad', 'angular_velocity': 'rad/s'}
SOURCES = frozenset({'magnetic', 'magnetic_filtered', 'step', 'vision', 'fused', 'simulation'})


class ValidationError(ValueError):
    """Malformed or inconsistent SDK data."""


class SelectionError(ValidationError):
    """An explicitly requested channel is unavailable or unusable."""


def _name(value: str, label: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValidationError(f'{label} must be a nonempty string without outer whitespace')


def _integer(value: int, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValidationError(f'{label} must be a nonnegative integer')


def _finite(value: float, label: str) -> None:
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValidationError(f'{label} must be a finite number (not bool)')


def _choice(value: str, choices, label: str) -> None:
    if not isinstance(value, str) or value not in choices:
        raise ValidationError(f'unknown {label}: {value!r}')


@dataclass(frozen=True, slots=True)
class Topology:
    cart: str = 'cart'
    joints: tuple[str, ...] = ('pole',)

    def __post_init__(self):
        _name(self.cart, 'cart')
        if type(self.joints) is not tuple:
            raise ValidationError('joints must be an immutable tuple')
        for joint in self.joints:
            _name(joint, 'joint')
        names = (self.cart, *self.joints)
        if len(set(names)) != len(names):
            raise ValidationError('entity names must be unique')


@dataclass(frozen=True, slots=True)
class Session:
    session_id: str
    clock_id: str
    topology: Topology = Topology()
    policy_runtime: PolicyRuntime | None = None

    def __post_init__(self):
        _name(self.session_id, 'session_id')
        _name(self.clock_id, 'clock_id')
        if not isinstance(self.topology, Topology):
            raise ValidationError('topology must be Topology')
        if self.policy_runtime is not None and not isinstance(self.policy_runtime, PolicyRuntime):
            raise ValidationError('policy_runtime must be PolicyRuntime or None')


@dataclass(frozen=True, slots=True)
class Channel:
    entity: str
    quantity: str
    source: str
    frame_id: str

    def __post_init__(self):
        _name(self.entity, 'entity')
        _choice(self.quantity, UNITS, 'quantity')
        _choice(self.source, SOURCES, 'source')
        _name(self.frame_id, 'frame_id')


@dataclass(frozen=True, slots=True)
class Sample:
    entity: str
    quantity: str
    source: str
    value: float | None
    unit: str
    frame_id: str
    method: str
    validity: str
    reason: str | None
    kind: str
    acquired_ns: int | None
    effective_ns: int | None
    received_ns: int | None

    def __post_init__(self):
        Channel(self.entity, self.quantity, self.source, self.frame_id)
        if self.unit != UNITS[self.quantity]:
            raise ValidationError(f'{self.quantity} requires unit {UNITS[self.quantity]}')
        _name(self.method, 'method')
        _choice(self.validity, ('valid', 'invalid', 'unknown'), 'validity')
        _choice(self.kind, ('measured', 'estimated', 'predicted'), 'kind')
        if self.value is not None:
            _finite(self.value, 'value')
        elif self.validity == 'valid':
            raise ValidationError('valid samples require a value')
        if self.reason is not None:
            _name(self.reason, 'reason')
        if self.validity != 'valid' and self.reason is None:
            raise ValidationError('invalid/unknown samples require a reason')
        for name in ('acquired_ns', 'effective_ns', 'received_ns'):
            value = getattr(self, name)
            if value is not None:
                _integer(value, name)
        if (self.acquired_ns is not None and self.received_ns is not None
                and self.acquired_ns > self.received_ns):
            raise ValidationError('acquisition cannot follow receipt')

    @property
    def channel(self) -> Channel:
        return Channel(self.entity, self.quantity, self.source, self.frame_id)


@dataclass(frozen=True, slots=True)
class Observation:
    session_id: str
    clock_id: str
    sequence: int
    available_ns: int
    availability_basis: str
    samples: tuple[Sample, ...]

    def __post_init__(self):
        _name(self.session_id, 'session_id')
        _name(self.clock_id, 'clock_id')
        _integer(self.sequence, 'sequence')
        _integer(self.available_ns, 'available_ns')
        _name(self.availability_basis, 'availability_basis')
        if type(self.samples) is not tuple or not all(isinstance(s, Sample) for s in self.samples):
            raise ValidationError('samples must be an immutable tuple of Sample')
        channels = [s.channel for s in self.samples]
        if len(set(channels)) != len(channels):
            raise ValidationError('duplicate observation channels')
        for sample in self.samples:
            for name in ('acquired_ns', 'received_ns'):
                value = getattr(sample, name)
                if value is not None and value > self.available_ns:
                    raise ValidationError(f'{name} cannot follow observation availability')
            if (sample.effective_ns is not None and sample.effective_ns > self.available_ns
                    and sample.kind != 'predicted'):
                raise ValidationError('future effective time requires predicted kind')


def validate_observation(session: Session, observation: Observation) -> None:
    if not isinstance(session, Session) or not isinstance(observation, Observation):
        raise ValidationError('expected Session and Observation')
    if (observation.session_id, observation.clock_id) != (session.session_id, session.clock_id):
        raise ValidationError('observation session or clock does not match session')
    for sample in observation.samples:
        if sample.entity == session.topology.cart:
            quantities = ('position', 'velocity', 'acceleration', 'brake_direction')
        elif sample.entity in session.topology.joints:
            quantities = ('angle', 'angular_velocity')
        else:
            raise ValidationError(f'unknown entity {sample.entity!r}')
        if sample.quantity not in quantities:
            raise ValidationError(f'{sample.quantity} is incompatible with entity {sample.entity!r}')


def select_channels(observation: Observation, channels: Iterable[Channel], *,
                    now_ns: int, max_age_ns: int) -> tuple[Sample, ...]:
    """Select exact channels; effective age, not arrival recency, determines freshness."""
    _integer(now_ns, 'now_ns')
    _integer(max_age_ns, 'max_age_ns')
    if not isinstance(observation, Observation):
        raise ValidationError('expected Observation')
    requested = tuple(channels)
    if not all(isinstance(c, Channel) for c in requested) or len(set(requested)) != len(requested):
        raise ValidationError('channels must contain distinct Channel requests')
    if observation.available_ns > now_ns:
        raise SelectionError('observation is not yet available')
    lookup = {s.channel: s for s in observation.samples}
    result = []
    for channel in requested:
        sample = lookup.get(channel)
        if sample is None:
            raise SelectionError(f'missing channel {channel}')
        if sample.validity != 'valid':
            raise SelectionError(f'{channel}: {sample.validity}: {sample.reason}')
        if sample.effective_ns is None:
            raise SelectionError(f'{channel}: effective time unknown')
        age = now_ns - sample.effective_ns
        if age < 0 or age > max_age_ns:
            raise SelectionError(f'{channel}: future or stale effective time')
        result.append(sample)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Acceleration:
    acceleration_m_s2: float

    def __post_init__(self):
        _finite(self.acceleration_m_s2, 'acceleration_m_s2')


@dataclass(frozen=True, slots=True)
class ActionRequest:
    session_id: str
    clock_id: str
    sequence: int
    observation_sequence: int
    issued_at_ns: int
    expires_at_ns: int
    acceleration_m_s2: float

    def __post_init__(self):
        _name(self.session_id, 'session_id')
        _name(self.clock_id, 'clock_id')
        for name in ('sequence', 'observation_sequence', 'issued_at_ns', 'expires_at_ns'):
            _integer(getattr(self, name), name)
        _finite(self.acceleration_m_s2, 'acceleration_m_s2')
        if self.expires_at_ns <= self.issued_at_ns:
            raise ValidationError('expiry must be after issue time')


@dataclass(frozen=True, slots=True)
class ActionLimits:
    max_abs_acceleration: float
    max_ttl_ns: int
    max_observation_age_ns: int

    def __post_init__(self):
        _finite(self.max_abs_acceleration, 'max_abs_acceleration')
        _integer(self.max_ttl_ns, 'max_ttl_ns')
        _integer(self.max_observation_age_ns, 'max_observation_age_ns')
        if self.max_abs_acceleration <= 0 or self.max_ttl_ns == 0:
            raise ValidationError('maximum acceleration and TTL must be positive')


@dataclass(frozen=True, slots=True)
class RailLimits:
    """Prepared cart bounds in metres in the observation's centered x frame.

    Soft bounds trigger predictive braking; hard bounds trip the executor.
    Neither is permission to deliberately drive to the physical switch.
    """
    soft_min_position_m: float
    soft_max_position_m: float
    hard_min_position_m: float
    hard_max_position_m: float
    measured_min_position_m: float | None = None
    measured_max_position_m: float | None = None
    max_velocity_m_s: float | None = None
    max_drive_acceleration_m_s2: float | None = None
    max_brake_acceleration_m_s2: float | None = None
    max_jerk_m_s3: float | None = None

    def __post_init__(self):
        for name in ('soft_min_position_m', 'soft_max_position_m',
                     'hard_min_position_m', 'hard_max_position_m'):
            _finite(getattr(self, name), name)
        if not (self.hard_min_position_m <= self.soft_min_position_m <
                self.soft_max_position_m <= self.hard_max_position_m):
            raise ValidationError('rail bounds require hard_min <= soft_min < soft_max <= hard_max')
        for name in ('measured_min_position_m', 'measured_max_position_m'):
            if getattr(self, name) is not None:
                _finite(getattr(self, name), name)
        if ((self.measured_min_position_m is None) != (self.measured_max_position_m is None)):
            raise ValidationError('both measured rail endpoints must be declared together')
        if self.measured_min_position_m is not None and not (
                self.measured_min_position_m <= self.hard_min_position_m and
                self.hard_max_position_m <= self.measured_max_position_m):
            raise ValidationError('hard bounds must lie within measured rail endpoints')
        for name in ('max_velocity_m_s', 'max_drive_acceleration_m_s2',
                     'max_brake_acceleration_m_s2', 'max_jerk_m_s3'):
            value = getattr(self, name)
            if value is not None:
                _finite(value, name)
                if value <= 0:
                    raise ValidationError(name+' must be positive when declared')


@dataclass(frozen=True, slots=True)
class PolicyRuntime:
    """Trusted runner's policy interface; nominal period is not a scheduling promise.

    max_input_gap_ns is the controller's recommended stop threshold, independent
    of individual sample freshness. Missing fields mean unspecified, never zero.
    """
    nominal_period_ns: int
    max_input_gap_ns: int
    action_timeout_ns: int | None = None
    action_limits: ActionLimits | None = None
    none_action_behavior: str = 'unspecified'
    version: int = 1
    rail_limits: RailLimits | None = None

    def __post_init__(self):
        for name in ('nominal_period_ns', 'max_input_gap_ns'):
            _integer(getattr(self, name), name)
        if self.nominal_period_ns == 0 or self.max_input_gap_ns < self.nominal_period_ns:
            raise ValidationError('positive nominal period and gap >= period required')
        if self.action_timeout_ns is not None:
            _integer(self.action_timeout_ns, 'action_timeout_ns')
            if self.action_timeout_ns == 0:
                raise ValidationError('action timeout must be positive when declared')
        if self.action_limits is not None and not isinstance(self.action_limits, ActionLimits):
            raise ValidationError('action_limits must be ActionLimits or None')
        if self.rail_limits is not None and not isinstance(self.rail_limits, RailLimits):
            raise ValidationError('rail_limits must be RailLimits or None')
        _choice(self.none_action_behavior, ('stop_trial', 'no_request', 'unspecified'), 'None action behavior')
        if type(self.version) is not int or self.version != 1:
            raise ValidationError('unsupported policy runtime version')


def validate_action(request: ActionRequest, observation: Observation, limits: ActionLimits, *,
                    now_ns: int, previous_sequence: int | None = None) -> None:
    """Validate one request against its observation and a trusted runner's limits."""
    if not isinstance(request, ActionRequest) or not isinstance(observation, Observation) or not isinstance(limits, ActionLimits):
        raise ValidationError('expected ActionRequest, Observation and ActionLimits')
    _integer(now_ns, 'now_ns')
    if previous_sequence is not None:
        _integer(previous_sequence, 'previous_sequence')
        if request.sequence <= previous_sequence:
            raise ValidationError('action sequence must increase')
    if (request.session_id, request.clock_id, request.observation_sequence) != (
            observation.session_id, observation.clock_id, observation.sequence):
        raise ValidationError('action does not match observation session, clock or sequence')
    if not observation.available_ns <= request.issued_at_ns <= now_ns < request.expires_at_ns:
        raise ValidationError('observation unavailable, issue time in future, or action expired')
    if request.expires_at_ns - request.issued_at_ns > limits.max_ttl_ns:
        raise ValidationError('action lifetime exceeds limit')
    if now_ns - observation.available_ns > limits.max_observation_age_ns:
        raise ValidationError('observation too old for action')
    if abs(request.acceleration_m_s2) > limits.max_abs_acceleration:
        raise ValidationError('acceleration magnitude exceeds limit')


class Policy(Protocol):
    def reset(self, session: Session) -> None:
        """Start state for a new session."""
        ...

    def act(self, observation: Observation) -> Acceleration | None:
        """Return an intent or abstain; session.policy_runtime declares None behavior."""
        ...
