# Policy timing and the hosted rig

The hosted portal calls uploaded controllers at **100 Hz: nominally one input
every 10 ms**. This is separate from the firmware's executor rate, encoder
acquisition rate, and the built-in physics controller. `magnetic-step` names
encoder/step channels; it does not imply 250 Hz or a particular encoder type.

## Discover the contract at reset

SDK 0.2.1 workers attach `session.policy_runtime`, a validated `PolicyRuntime`:

| Field | Meaning |
| --- | --- |
| `version` | Runtime metadata schema, currently 1 |
| `nominal_period_ns` | Configured policy-input interval; 10,000,000 for this portal |
| `max_input_gap_ns` | Recommended controller gap guard; 20,000,000 at 100 Hz |
| `action_timeout_ns` | Complete policy response budget, including IPC; normally 10,000,000 for uploads |
| `action_limits` | Trusted `ActionLimits`: acceleration ceiling, action TTL and observation age; `None` if undeclared |
| `rail_limits` | Prepared soft/hard/measured cart bounds and external-mode motion limits; `None` if unavailable |
| `none_action_behavior` | `stop_trial` in the portal; `no_request` in the local simulation backend |

The response deadline and nominal input period are different constraints. A
10 ms deadline does not provide 10 ms of Python computation after transport
overhead. These values describe software limits, not a real-time scheduling
guarantee. Ordinary timing variation or a skipped sample does not change a
channel's identity. Reject invalid/stale samples and excessive gaps, using the
original observation timestamps and sequence.

Older sessions have `policy_runtime=None`; do not infer a rate from their source
name. The starter clock explicitly defaults to 100 Hz and a 20 ms gap in that
case. A known legacy deployment can pass different fallback values to its clock.
The direct worker's `--rate` still supports explicitly configured faster rates;
numeric actor-v1 artifacts remain fixed at their declared 100 Hz.

## A portable reset/act controller

```python
from cartpole_sdk import Acceleration, ValidationError
from cartpole_sdk.developer import ObservationAdapter, ObservationClock

class Controller:
    def __init__(self):
        self.adapter = ObservationAdapter(angle_source='filtered')
        self.clock = ObservationClock()

    def reset(self, session):
        self.adapter.reset(session)
        self.clock.reset(session)
        self.fault_reason = None

    def act(self, observation):
        if self.fault_reason is not None:
            return None
        try:
            x, velocity, angle, rate, acceleration, brake = self.adapter.select(observation)
            dt = self.clock.advance(observation)  # actual elapsed seconds
            limits = self.clock.runtime.action_limits
            cap = 0.25 if limits is None else min(0.25, limits.max_abs_acceleration)
            return Acceleration(max(-cap, min(cap, -0.1 * velocity.value)))
        except ValidationError as error:
            self.fault_reason = str(error)
            return None

def create_policy():
    return Controller()
```

Use `dt` for integrators/observers; use the advertised nominal interval only for
initialization. A controller requiring a particular model rate should explicitly
validate it in `reset()` before the worker can ARM. Do not silently rescale a
trained actor's time base.

**`None` ends a portal trial.** It does not hold a prior action or skip an update.
`Acceleration(0.0)` is an active zero-acceleration request subject to all the same
limits. The bare `Rig.step(None)` API only observes and does not renew a lease;
the portal adds the stop-trial policy. If a policy returns `None` with a string
`fault_reason`, the sandbox forwards up to 256 printable characters into the
private run result as `policy_reason`. No unrestricted traceback is exposed.

## Recordings and existing actors

New timing-bearing recordings use JSONL version 2; the reader still accepts
version 1. Legacy sessions are serialized with their original three fields,
preserving old runtime fixtures. Upgrade the SDK to read new recordings:

```sh
git pull
uv sync --locked --extra sim
```

Numeric artifacts pin the SDK's inference sources. Upgrading those files requires
an explicit new binding; the loader continues rejecting mismatches. The bundled
actors have migration receipts and old/new numerical parity checks. To migrate
another actor, preserve its matching source checkout and write a new artifact:

```sh
uv run --locked python -m cartpole_sdk.learning.rebind old-actor.json \
  --source-sdk /path/to/old-checkout/src/cartpole_sdk \
  --output runs/rebound-actor.json
```

This command verifies every old inference hash, retains all non-binding fields
and emits a receipt. It does not prove output parity or hardware performance.
Run simulation/replay and compare behavior before physical evaluation. Existing
structured/exported Python artifacts likewise remain bound to their archived
SDK and should be re-exported from verified provenance; never delete hash checks.


## Rail endpoints and enforced acceleration

Read `session.policy_runtime.rail_limits` at reset. All positions use metres in
the centered cart observation frame, with positive x toward the right rail end.
These values come from the stopped executor snapshot, not the October simulator
profile or constants supplied by a policy. If missing, they are unknown.

- `soft_min_position_m` / `soft_max_position_m`: the predictive braking boundary
  (`rail - rail_margin`). Braking can start sooner, based on velocity,
  acceleration and jerk-limited stopping distance.
- `hard_min_position_m` / `hard_max_position_m`: crossing this boundary
  (`rail - rail_fault_margin`) trips the firmware.
- `measured_min_position_m` / `measured_max_position_m`: homing switch endpoints,
  when a measured span is available. They are not usable control targets.
- `max_velocity_m_s`, `max_drive_acceleration_m_s2`,
  `max_brake_acceleration_m_s2`, `max_jerk_m_s3`: the prepared external-mode
  motion limits. The firmware applies velocity, jerk and predictive braking
  shaping; requested acceleration is not necessarily achieved acceleration.

For the inspected rig snapshot, nominal `rail=0.250 m` gives soft bounds
approximately ±0.235 m and hard bounds ±0.240 m; homing measured about ±0.30285 m.
Its external-mode limits were 1 m/s, 10 m/s² and 100 m/s³. These are an example,
not defaults to hardcode: preparation reads them again for each run. The local
MuJoCo backend declares its model joint bounds, without claiming firmware
predictive braking or physical switch protection.

The portal's configured 25 m/s² upper allowance is also capped by
`max(amax_s, amax_b)` from the actual executor. The effective value is in
`session.policy_runtime.action_limits.max_abs_acceleration`. The sandbox and
worker enforce it; the SDK's direct `Rig.step` also checks the prepared
executor ceiling before writing an action. Oversized actions stop the trial
with a bounded diagnostic, rather than relying on the board to reject them.
The firmware's own checks remain active.

An uploaded policy recently requested 10.3205 and 13.1589 m/s² while that
executor limit was 10 m/s². Both stopped on `executor error: value`, without
a rail fault. The SDK had advertised 25 m/s² and missed the lower prepared
limit. Regression tests now cover that exact rejection before transport.

A policy should explicitly limit its demand to the advertised action bound
and plan to remain comfortably inside the soft range. Use the existing
`cartpole_sdk.control.motion.stopping_distance` with the declared braking and
jerk limits when designing a boundary guard; `v²/(2a)` alone omits jerk delay.
Train/retest with those same limits. A position-only clip, zero acceleration,
or a runtime metadata update does not prove that a learned policy can stop
in time or transfer successfully from simulation to this rig.
