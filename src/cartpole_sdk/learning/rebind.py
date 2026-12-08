"""Explicit numeric-actor SDK migration. Never bypass the inference loader's pins.

Verify every original runtime file from a supplied archived SDK, preserve all
non-binding actor fields, and bind a NEW artifact to the installed SDK. A receipt
does not establish numerical parity or physical qualification; test those too.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import json
from cartpole_sdk.contracts import ValidationError
from cartpole_sdk.policies.neural import MAX_BYTES, RUNTIME_FILES, LEGACY_RUNTIME_FILES, _digest, validate_actor
from cartpole_sdk.recording import strict_json_loads


def rebind_numeric_actor(path, *, source_sdk, target_sdk=None):
    path=Path(path);raw=path.read_bytes()
    if len(raw)>MAX_BYTES:raise ValidationError('numeric actor exceeds size limit')
    original=validate_actor(strict_json_loads(raw.decode('utf-8')))
    expected=original.get('runtime_sha256')
    if not isinstance(expected,dict) or set(expected) not in (set(RUNTIME_FILES),set(LEGACY_RUNTIME_FILES)):
        raise ValidationError('actor lacks complete runtime provenance')
    source=Path(source_sdk)
    for name in expected:
        if sha256((source/name).read_bytes()).hexdigest()!=expected[name]:
            raise ValidationError('archived runtime differs from actor provenance: '+name)
    target=Path(target_sdk) if target_sdk is not None else Path(__file__).resolve().parents[1]
    current={name:sha256((target/name).read_bytes()).hexdigest() for name in RUNTIME_FILES}
    updated=dict(original,runtime_sha256=current)
    updated.pop('content_sha256');updated['content_sha256']=_digest(updated)
    validate_actor(updated)
    behavior=lambda value:{k:v for k,v in value.items() if k not in ('runtime_sha256','content_sha256')}
    if behavior(original)!=behavior(updated):raise ValidationError('migration changed actor behavior fields')
    receipt=dict(schema='cartpole-runtime-rebind-v1',original_file_sha256=sha256(raw).hexdigest(),
        original_content_sha256=original['content_sha256'],updated_content_sha256=updated['content_sha256'],
        changed_runtime_files=[n for n in RUNTIME_FILES if current[n]!=expected.get(n)],
        previous_runtime_sha256=expected,updated_runtime_sha256=current,
        behavior_sha256=_digest(behavior(original)),weights_and_behavior_fields_unchanged=True,
        numerical_parity_verified=False,hardware_accepted=False)
    return updated,receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actor',type=Path)
    parser.add_argument('--source-sdk',type=Path,required=True,help='archived src/cartpole_sdk matching the old actor hashes')
    parser.add_argument('--output',type=Path,required=True,help='new artifact; an existing file is never overwritten')
    args=parser.parse_args()
    receipt_path=args.output.with_suffix(args.output.suffix+'.runtime-rebind.json')
    if args.output.exists() or receipt_path.exists():raise SystemExit('output or receipt already exists')
    updated,receipt=rebind_numeric_actor(args.actor,source_sdk=args.source_sdk)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(updated,stream,separators=(',',':'));stream.write('\n')
    receipt['updated_file_sha256']=sha256(args.output.read_bytes()).hexdigest()
    with receipt_path.open('x') as stream:json.dump(receipt,stream,indent=2);stream.write('\n')
    print(json.dumps({'artifact':str(args.output),'receipt':str(receipt_path),'hardware_accepted':False}))


if __name__=='__main__':main()
