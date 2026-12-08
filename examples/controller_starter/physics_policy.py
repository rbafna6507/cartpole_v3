"""Offline physics controller using actual firmware swing/capture/balance equations.

Build the native binding first; this file never connects to a rig. The same
explicit observation adapter accepts magnetic-step samples, but host scheduling
and physical transfer are experimental and require separate validation.
"""
from cartpole_sdk import Acceleration, ValidationError
from cartpole_sdk.developer import ObservationAdapter, ObservationClock
from cartpole_sdk.control.native_controller import NativeController
from cartpole_sdk.control.parameters import ControllerParameters
from cartpole_sdk.sim.profiles import load_profile


class Controller:
    def __init__(self):
        self.adapter = ObservationAdapter(angle_source='filtered')
        self.clock = ObservationClock()
        self.parameters = ControllerParameters(**load_profile()['experiment']['executor_parameters'])
        self.native = NativeController(self.parameters)

    def reset(self, session):
        self.adapter.reset(session)
        self.clock.reset(session)
        limits = None if session.policy_runtime is None else session.policy_runtime.action_limits
        self.acceleration_limit = 25.0 if limits is None else min(25.0, limits.max_abs_acceleration)
        self.native.reset()
        self.balancing = False
        self.fault_reason = None

    def act(self, observation):
        if self.fault_reason is not None:
            return None
        try:
            x, velocity, angle, rate, acceleration, brake = self.adapter.select(observation)
            dt = self.clock.advance(observation)
            demand, self.balancing = self.native.advance(
                angle.value, rate.value, x.value, velocity.value,
                acceleration.value, dt, balancing=self.balancing)
            return Acceleration(max(-self.acceleration_limit, min(self.acceleration_limit, demand)))
        except (ValidationError, ValueError) as exc:
            self.fault_reason = str(exc)
            return None


def create_policy():
    return Controller()
