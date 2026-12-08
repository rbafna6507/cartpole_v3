"""Validated read-only disturbance telemetry; fixed presets are board-owned."""
from dataclasses import dataclass
import math
from .protocol import ProtocolError, uint32

@dataclass(frozen=True, slots=True)
class DisturbanceStatus:
    sequence: int
    pattern: int
    phase: int
    refs: int
    left_mm: float
    right_mm: float
    max_mm: float
    received_ns: int

def parse_disturbance(payload, received_ns):
    parts=payload.split(' ')
    if len(parts)!=11 or parts[:2]!=['V2','D'] or parts[3]!='1':
        raise ProtocolError('invalid disturbance telemetry')
    try:
        if not uint32(parts[2]):raise ProtocolError('invalid disturbance session')
        sequence=uint32(parts[4]);pattern=uint32(parts[5]);phase=uint32(parts[6]);refs=uint32(parts[7])
        left,right,maximum=map(float,parts[8:])
    except (ValueError,TypeError) as exc:raise ProtocolError('invalid disturbance values') from exc
    if pattern>3 or phase>7 or refs>3 or not all(math.isfinite(v) for v in (left,right,maximum)) or not 10<=maximum<=200 or not -250<=left<=maximum+250 or not -250<=right<=maximum+250 or (refs&1 and not 0<=left<=maximum) or (refs&2 and not 0<=right<=maximum):
        raise ProtocolError('disturbance telemetry outside travel bounds')
    return DisturbanceStatus(sequence,pattern,phase,refs,left,right,maximum,received_ns)
