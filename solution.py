"""AutoScript entry point for the challenge. Retain one field if it can be verified."""
from pathlib import Path
import json
import math
import sys
import time

from autoscript_core.common import ApiException

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from zone_solution import reset
    from zones_solution import run as run_once
    from microscope import blanker, move_nm, set_mag
    from eucentric import _return_alpha
    from probe_lock import TargetLost
    from rocking import NoDiffraction
    from zones_refine import UnreliableZone
finally:
    sys.path.pop(0)


def _abandon_reason(exc):
    """An explicit acquisition failure can invalidate the current field."""
    if isinstance(exc, ApiException) and "crystal region too large" in str(exc).lower():
        return "renderer limit"
    if isinstance(exc, (UnreliableZone, NoDiffraction)):
        if not any(s in str(exc).lower() for s in ("readback", "stage did not follow")):
            return "unverified orientation"
    if isinstance(exc, TargetLost):
        if not any(key in str(exc).lower() for key in
                   ("footprint", "readback", "limit", "illumination", "stigmation",
                    "stage changed", "tilt out of range", "invalid tracking", "unexpected verification")):
            return "lost registration"
    if type(exc) is ValueError and str(exc) in ("Lost particle", "Original target not verified at final angle"):
        return "lost registration"
    return None


def _protect(m):
    """A failed run must not leave a condensed beam or an unrenderable view."""
    blanker(m).blank()
    m.detectors.screen.insert()
    reset(m)
    set_mag(m, 94000)


def _leave_field(m):
    """Move to a fresh survey after abandoning an unverified target."""
    stage = m.specimen.stage
    start = stage.position
    a0,b0 = start.a,start.b
    # Retain beta. Return alpha at the measured height with the beam blanked.
    steps = max(1, math.ceil(abs(math.degrees(a0))))
    for i in range(1, steps+1):
        _return_alpha(stage, a0*(1.-i/steps))
    here = stage.position
    if abs(here.b-b0)>1.e-6:
        raise RuntimeError("Beta changed during the return to survey")
    # Two 46 kx survey widths toward the grid interior. Use stage readbacks
    # only. No hidden specimen coordinates or assumptions about material.
    step = 2*512*2.5231
    x0,y0 = here.x,here.y
    if abs(here.x) >= abs(here.y):
        move_nm(m, -math.copysign(step, here.x), 0.)
    else:
        move_nm(m, 0., -math.copysign(step, here.y))
    end = stage.position
    if math.hypot(end.x-x0,end.y-y0) < .75*step*1e-9:
        raise RuntimeError("Stage did not reach a fresh survey field")


def _publish(out, attempt, result):
    """Publish exactly one detector array and its matching metadata, without re-encoding."""
    raw = attempt/"hrtem.npy"
    if list(map(Path,result["images"])) != [raw] or attempt.resolve().parent!=out.resolve():
        raise ValueError("Missing recorded HRTEM exposure")
    files = [attempt/"frame.json", raw]
    for source in files:
        dest=out/source.name
        if not source.is_file() or source.is_symlink() or source.resolve().parent!=attempt.resolve():
            raise ValueError("Invalid exposure files")
        if dest.exists() or dest.is_symlink() or dest.resolve().parent!=out.resolve():
            raise FileExistsError(dest)
    for source in files:
        source.rename(out/source.name)
    return dict(result,images=[str(out/"hrtem.npy")])


def _output_directory(directory):
    """Allow repeated evaluations without replacing earlier acquisitions."""
    out=Path(directory)
    out.mkdir(parents=True,exist_ok=True)
    paths=[out/name for name in ("attempts.json","attempt-1","attempt-2","hrtem.npy","frame.json")]
    if not any(p.exists() or p.is_symlink() for p in paths):
        return out
    n=2
    while True:
        dest=out/("run-%03d" % n)
        try:
            dest.mkdir()
        except FileExistsError:
            n+=1
        else:
            return dest


def run(microscope, sample, out_dir):
    """Run the same image-driven controller on at most two distinct fields."""
    out = _output_directory(out_dir)
    log = out/"attempts.json"
    records = []
    for i in (1,2):
        attempt = out/("attempt-%d" % i)
        attempt.mkdir()
        record = dict(directory=attempt.name,started=time.time())
        records.append(record)
        log.write_text(json.dumps(records,indent=2))
        try:
            result = run_once(microscope,sample,attempt)
        except Exception as exc:
            _protect(microscope)
            reason = _abandon_reason(exc)
            record.update(status="stopped",error=repr(exc),reason=reason,ended=time.time())
            log.write_text(json.dumps(records,indent=2))
            if i!=1 or reason is None or (attempt/"hrtem.npy").exists():
                raise
            print("Abandon current field (%s). Start an independent survey." % reason,flush=True)
            _leave_field(microscope)
        else:
            final = _publish(out,attempt,result)
            record.update(status="saved",ended=time.time())
            log.write_text(json.dumps(records,indent=2))
            return dict(final,attempts=records)
