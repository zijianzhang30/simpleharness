"""Opt-in RoboDojo adapter on the shared-v1 loop."""
from hashlib import sha256

from simpleharness.adapters.robodojo.dojo_grip import GripController
from simpleharness.core.episode import GUIDE, LIMITS, ROOT, adapter_digest, loop, plain, program, worker

GRIP_GUIDE = GUIDE + """
X5 gap is unmeasured. Each arm reports command (requested), applied_command (rate-limited),
gap_estimate_m, holding_estimate (True suggests obstruction, False suggests empty or open,
None is inconclusive) and suspected_slip. After closing, wait 1-2 steps if uncertain.
Check RGB before loading. Even estimated_contact requires verified=True for carry, turn
and release. For estimated_empty, regrasp. A new suspected_slip interrupts this Cell.
On the next turn inspect both hands and the object in RGB. Preserve any remaining support.
Once safe, use robo.gripper(arm,1) to reopen an affected hand and regrasp, even if both
hands slipped. robo.release is for handovers and requires a supporting opposite hand.
Recheck contact before loading.
"""


def grip_program():
    """Stop the rest of a Cell on a slip while preserving its motion in memory."""
    script = program()
    marker = 'memory.append(result)'
    if script.count(marker) != 2:  # act and motion
        raise RuntimeError('Unexpected motion history hooks in Cell worker')
    hook = '''
def _record_motion(result):
    memory.append(result)
    if (getattr(result, 'stopped', None) or '').endswith('_suspected_slip'):
        raise RuntimeError(result.stopped + '. Motion stopped. Inspect both hands before recovery.')
'''
    return hook + script.replace(marker, '_record_motion(result)')


def grip_digest():
    paths = ['simpleharness/adapters/robodojo/dojo_grip.py', 'simpleharness/adapters/robodojo/policy.py',
             'simpleharness/adapters/robodojo/grip_model.py']
    digest = sha256(adapter_digest('robodojo').encode())
    for path in paths:
        digest.update(b'\0' + (ROOT/path).read_bytes())
    return digest.hexdigest()


def run(source, instruction, reply, record, *, backend=None, spawn=worker):
    ctrl = GripController(source, backend)
    caps = dict(arms=['left','right'], sync=True, depth=False, grip_measured=False,
                grip_estimated=True, slip_recovery='next_turn', feedback_resolution='native_step')
    digest = grip_digest()
    result = loop(ctrl, 'robodojo', instruction, reply, record, grip_program(), GRIP_GUIDE,
                  *LIMITS['robodojo'], caps, 'hexashell-v2' if backend is None else 'injected',
                  spawn=spawn)
    return dict(result, adapter_sha256=digest, camera_source=ctrl.vision.source,
                table=plain(ctrl.table))
