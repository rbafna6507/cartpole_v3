"""Runtime metadata and timestamp timing across portal, replay and older sessions."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest
from cartpole_sdk import ActionLimits, PolicyRuntime, Session, ValidationError
from cartpole_sdk.developer import ObservationClock
from cartpole_sdk.recording import _session, read_recording, session_payload, write_recording
from cartpole_sdk.portal.policy_runtime import declare_runtime
from cartpole_sdk.portal.sandbox import PolicyChannel
from cartpole_sdk.policies.rig_observation import rig_channels
from test_developer_starter import observation
from test_starter_damping import shifted


@pytest.mark.parametrize('rate',[100,250,500,1000])
def test_prepared_worker_advertises_actual_rate_and_bounded_limits(rate):
    bridge=SimpleNamespace(rig=SimpleNamespace(rate_hz=rate,action_limits=ActionLimits(25.,50_000_000,20_000_000)),session=Session('test','clock'))
    declare_runtime(bridge,max_acceleration=8.,action_timeout_s=.01)
    runtime=bridge.session.policy_runtime
    assert runtime.nominal_period_ns==round(1e9/rate)
    assert runtime.action_timeout_ns==10_000_000
    assert runtime.action_limits==ActionLimits(8.,50_000_000,20_000_000)
    assert runtime.none_action_behavior=='stop_trial'


def test_runtime_roundtrips_and_legacy_payload_stays_three_fields(tmp_path):
    legacy=Session('test','clock')
    payload=session_payload(legacy)
    assert set(payload)=={'session_id','clock_id','topology'}
    assert _session(json.loads(json.dumps(payload)))==legacy
    declared=replace(legacy,policy_runtime=PolicyRuntime(10_000_000,20_000_000,10_000_000,ActionLimits(25.,50_000_000,20_000_000),'stop_trial'))
    assert _session(json.loads(json.dumps(session_payload(declared))))==declared
    for session,version in [(legacy,1),(declared,2)]:
        path=tmp_path/str(version)
        write_recording(path,session,[observation(rig_channels(angle_source='filtered'))])
        assert json.loads(path.read_text().splitlines()[0])['version']==version
        assert read_recording(path)[0]==session


@pytest.mark.parametrize('change',[
    {'nominal_period_ns':0},{'nominal_period_ns':True},{'max_input_gap_ns':1},
    {'action_timeout_ns':0},{'action_timeout_ns':False},{'version':2},
    {'none_action_behavior':'hold_last_action'},{'action_limits':{}},
])
def test_invalid_runtime_metadata_is_rejected(change):
    fields=asdict(PolicyRuntime(10_000_000,20_000_000));fields.update(change)
    with pytest.raises(ValidationError):PolicyRuntime(**fields)


def test_unknown_metadata_fields_are_rejected():
    payload=json.loads(json.dumps(session_payload(Session('test','clock',policy_runtime=PolicyRuntime(10_000_000,20_000_000)))))
    payload['policy_runtime']['untrusted_limit_override']=25
    with pytest.raises(ValueError):_session(payload)


@pytest.mark.parametrize('period',[10_000_000,4_000_000,2_000_000])
def test_clock_uses_elapsed_time_accepts_jitter_and_one_missing_input(period):
    clock=ObservationClock();clock.reset(Session('test','clock',policy_runtime=PolicyRuntime(period,20_000_000)))
    first=observation(rig_channels(angle_source='filtered'))
    assert clock.advance(first)==period/1e9
    assert clock.advance(shifted(first,1,period+1_000_000))==(period+1_000_000)/1e9
    assert clock.advance(shifted(first,4,period+1_000_000+2*period))==2*period/1e9
    with pytest.raises(ValidationError,match='increase'):clock.advance(shifted(first,4,period+1_000_000+2*period))
    clock.reset(Session('test','clock'));assert clock.advance(first)==.01


def test_clock_rejects_backwards_time_and_excessive_gaps():
    first=observation(rig_channels(angle_source='filtered'))
    clock=ObservationClock();clock.reset(Session('test','clock'));clock.advance(first)
    for bad in [shifted(first,1,0),shifted(first,1,-1),shifted(first,0,10_000_000),shifted(first,1,20_000_001)]:
        with pytest.raises(ValidationError):clock.advance(bad)


def test_reset_ipc_preserves_runtime_and_bounded_stop_reason():
    code='''import json,sys
reset=json.loads(input());assert reset['session']['policy_runtime']['nominal_period_ns']==10000000
print(json.dumps({'type':'reset_ack','nonce':reset['nonce']}),flush=True)
message=json.loads(input());print(json.dumps({'type':'action','sequence':message['sequence'],'acceleration':None,'reason':'observation gap exceeds runtime limit'}),flush=True)
'''
    process=subprocess.Popen([sys.executable,'-u','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    with PolicyChannel(process,action_timeout=.5,startup_timeout=2,wall_seconds=5) as channel:
        channel.reset(Session('test','clock',policy_runtime=PolicyRuntime(10_000_000,20_000_000)))
        channel.begin_run()
        assert channel.act(observation(rig_channels(angle_source='filtered'))) is None
        assert channel.last_policy_reason=='observation gap exceeds runtime limit'


def test_prepared_runtime_exposes_live_bounds_and_external_motion_limits():
    from cartpole_sdk.control.parameters import ControllerParameters
    p=asdict(ControllerParameters());p.update(rail=.25,rail_margin=.015,rail_fault_margin=.01,
        vmax=1.5,vmax_s=1.,vmax_b=1.,amax_s=6.,amax_b=10.,jmax=100.)
    bridge=SimpleNamespace(rig=SimpleNamespace(rate_hz=100,action_limits=ActionLimits(25.,50_000_000,20_000_000)),
        session=Session('test','clock'),parameters_snapshot=p,preparation_board_info={'measured_span_steps':16152})
    declare_runtime(bridge,max_acceleration=25.)
    rail=bridge.session.policy_runtime.rail_limits
    assert rail.soft_min_position_m==pytest.approx(-.235)
    assert rail.hard_max_position_m==pytest.approx(.240)
    assert rail.measured_max_position_m==pytest.approx(.30285)
    assert rail.max_velocity_m_s==1.
    assert rail.max_drive_acceleration_m_s2==10.
    assert rail.max_brake_acceleration_m_s2==10.
    assert rail.max_jerk_m_s3==100.
    assert bridge.session.policy_runtime.action_limits.max_abs_acceleration==10.
    payload=json.loads(json.dumps(session_payload(bridge.session)))
    assert _session(payload)==bridge.session
    payload['policy_runtime']['rail_limits']['hard_max_position_m']=.2
    with pytest.raises(ValidationError):_session(payload)


def test_runtime_without_rail_field_from_earlier_timing_release_is_readable():
    value=session_payload(Session('test','clock',policy_runtime=PolicyRuntime(10_000_000,20_000_000)))
    value['topology']['joints']=list(value['topology']['joints'])
    value['policy_runtime'].pop('rail_limits')
    assert _session(value).policy_runtime.rail_limits is None


@pytest.mark.parametrize('change',[{'soft_min_position_m':float('nan')},{'soft_max_position_m':.3},
    {'hard_min_position_m':True},{'measured_min_position_m':-.3},
    {'max_velocity_m_s':0.},{'max_brake_acceleration_m_s2':-1.},{'max_jerk_m_s3':float('inf')}])
def test_invalid_rail_limits_are_rejected(change):
    from cartpole_sdk import RailLimits
    fields=dict(soft_min_position_m=-.235,soft_max_position_m=.235,hard_min_position_m=-.24,hard_max_position_m=.24)
    fields.update(change)
    with pytest.raises(ValidationError):RailLimits(**fields)


def test_sandbox_rejects_current_executor_ceiling_with_actionable_reason():
    from cartpole_sdk.portal.sandbox import SandboxError
    code="""import json,sys
reset=json.loads(input());print(json.dumps({'type':'reset_ack','nonce':reset['nonce']}),flush=True)
message=json.loads(input());print(json.dumps({'type':'action','sequence':message['sequence'],'acceleration':10.320522777403957}),flush=True)
"""
    process=subprocess.Popen([sys.executable,'-u','-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    with PolicyChannel(process,action_timeout=.5,startup_timeout=2,max_acceleration=10.,wall_seconds=5) as channel:
        channel.reset(Session('test','clock'));channel.begin_run()
        with pytest.raises(SandboxError,match='10 m/s'):
            channel.act(observation(rig_channels(angle_source='filtered')))
