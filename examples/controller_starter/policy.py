"""Upload this file unchanged after local simulation/replay. Illustrative damping only."""
from cartpole_sdk import Acceleration, ValidationError
from cartpole_sdk.developer import ObservationAdapter, ObservationClock


class Controller:
    def __init__(self):
        # Explicitly support these two source contracts. Never relabel observations.
        self.adapter = ObservationAdapter(angle_source='filtered',
                                          sources=('simulation', 'magnetic-step'))
        self.clock = ObservationClock()

    def reset(self, session):
        self.adapter.reset(session)
        self.clock.reset(session)
        limits = None if session.policy_runtime is None else session.policy_runtime.action_limits
        self.acceleration_limit = 0.25 if limits is None else min(0.25, limits.max_abs_acceleration)
        self.fault_reason = None

    def act(self, observation):
        if self.fault_reason is not None:
            return None
        try:
            x, velocity, angle, rate, acceleration, brake = self.adapter.select(observation)
            self.clock.advance(observation)
            return Acceleration(max(-self.acceleration_limit, min(self.acceleration_limit, -2. * velocity.value)))
        except ValidationError as exc:
            self.fault_reason = str(exc)
            return None


def create_policy():
    return Controller()
