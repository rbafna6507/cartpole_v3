from hashlib import sha256
from pathlib import Path
import json
import shutil
import pytest
from cartpole_sdk import ValidationError
from cartpole_sdk.learning.rebind import rebind_numeric_actor
from cartpole_sdk.policies.neural import RUNTIME_FILES, load_neural_policy
from cartpole_sdk.policies.rig_observation import rig_channels

ROOT=Path(__file__).resolve().parents[1]


def test_explicit_rebind_preserves_every_nonbinding_field(tmp_path):
    source=ROOT/'src/cartpole_sdk'
    actor,receipt=rebind_numeric_actor(ROOT/'policies/working.json',source_sdk=source)
    before=json.loads((ROOT/'policies/working.json').read_text())
    assert {k:v for k,v in actor.items() if k not in ('runtime_sha256','content_sha256')}=={k:v for k,v in before.items() if k not in ('runtime_sha256','content_sha256')}
    assert receipt['weights_and_behavior_fields_unchanged']
    assert receipt['hardware_accepted'] is False
    path=tmp_path/'actor.json';path.write_text(json.dumps(actor))
    load_neural_policy(path,channels=rig_channels(angle_source=actor['angle_source']))


def test_wrong_archived_source_cannot_be_rebound(tmp_path):
    source=tmp_path/'source'
    for name in RUNTIME_FILES:
        p=source/name;p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'src/cartpole_sdk'/name,p)
    (source/'contracts.py').write_text('tampered')
    with pytest.raises(ValidationError,match='archived runtime differs'):
        rebind_numeric_actor(ROOT/'policies/working.json',source_sdk=source)


def test_tampered_weights_cannot_be_rebound(tmp_path):
    actor=json.loads((ROOT/'policies/working.json').read_text())
    actor['layers'][0]['weights'][0][0]+=1
    path=tmp_path/'actor.json';path.write_text(json.dumps(actor))
    with pytest.raises(ValidationError,match='content hash'):
        rebind_numeric_actor(path,source_sdk=ROOT/'src/cartpole_sdk')
