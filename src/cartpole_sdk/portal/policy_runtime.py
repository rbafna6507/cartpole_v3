"""Policy metadata derived from the prepared bridge, never an upload field."""
from dataclasses import replace
from cartpole_sdk.contracts import ActionLimits, PolicyRuntime, RailLimits


def declare_runtime(bridge, *, max_acceleration, action_timeout_s=.01):
    rig = getattr(bridge, 'rig', None)
    env = getattr(bridge, 'env', None)
    if rig is not None:
        rate = rig.rate_hz
        if type(rate) is not int or rate <= 0:
            raise ValueError('positive prepared rig rate required')
        period = round(1e9 / rate)
        limits = getattr(rig, 'action_limits', None)
        parameters = getattr(bridge, 'parameters_snapshot', None)
        if parameters:
            max_acceleration = min(max_acceleration, max(parameters['amax_s'], parameters['amax_b']))
    elif (env is not None and hasattr(getattr(env, 'config', None), 'control_steps')
          and hasattr(env.config, 'physics_dt_ns')):
        period = env.config.control_steps * env.config.physics_dt_ns
        limits = getattr(env.backend, 'action_limits', None)
    else:
        return  # Trusted custom backends can explicitly declare their own metadata.
    if limits is not None:
        limits = ActionLimits(min(limits.max_abs_acceleration, max_acceleration),
                              limits.max_ttl_ns, limits.max_observation_age_ns)
    bridge.session = replace(bridge.session, policy_runtime=PolicyRuntime(
        nominal_period_ns=period, max_input_gap_ns=max(2*period, 20_000_000),
        action_timeout_ns=round(action_timeout_s*1e9), action_limits=limits,
        none_action_behavior='stop_trial', rail_limits=_rail_limits(bridge)))


def _rail_limits(bridge):
    """Derive from stopped preparation, never from upload fields or model defaults."""
    values = getattr(bridge, 'parameters_snapshot', None)
    if not values:
        runtime = getattr(getattr(bridge, 'session', None), 'policy_runtime', None)
        return None if runtime is None else runtime.rail_limits
    from cartpole_sdk.rig.parameters import float32
    soft = float32(float32(values['rail']) - float32(values['rail_margin']))
    hard = float32(float32(values['rail']) - float32(values['rail_fault_margin']))
    info = getattr(bridge, 'preparation_board_info', None) or {}
    span = info.get('measured_span_steps')
    measured = (span//2)/26666.6666667 if type(span) is int and span > 0 else None
    external_acceleration = max(values['amax_s'], values['amax_b'])
    return RailLimits(-soft, soft, -hard, hard,
        None if measured is None else -measured, measured,
        max_velocity_m_s=min(values['vmax'], max(values['vmax_s'], values['vmax_b'])),
        max_drive_acceleration_m_s2=external_acceleration,
        max_brake_acceleration_m_s2=external_acceleration,
        max_jerk_m_s3=values['jmax'])
