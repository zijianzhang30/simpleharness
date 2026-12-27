"""Shared measured feedback for single- and dual-arm sessions."""
from simpleharness.manipulation import grip_status, translate


STABLE_GAP_M = .001


def check_opening(value):
    """The public dual-arm API uses normalized commands, never native actuator values."""
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError('Gripper commands must be in [0,1]: 0 closed, 1 open')


def check_preview(preview):
    if type(preview) is not bool:
        raise ValueError('Use preview=True to check or preview=False to execute')


class Feedback:
    def __init__(self, empty_m=.004, drop_m=.012, *, track_closure=False):
        self.empty_m, self.drop_m = empty_m, drop_m
        self.last_event = None
        self.lost = {}
        # Only adapters that report a completed or settled close opt in.
        self.track_closure = track_closure
        self.reference = {}
        self.recheck = set()

    def _status(self, arm, hand, previous):
        status = grip_status(hand, self.empty_m, previous, self.drop_m)
        if status == 'possible_contact' and arm in self.reference:
            # A sequence of short strokes must not reset the slip threshold.
            return grip_status(hand, self.empty_m, self.reference[arm], self.drop_m)
        return status

    def signals(self, hands, before=None):
        return {a:self.lost.get(a, self._status(a, h, (before or {}).get(a)))
                for a,h in hands.items()}

    def guard_opening(self, goals, commands, hands=None, unsettled=()):
        """A suspect support cannot justify opening the other hand, even via raw act."""
        for arm,goal in goals.items():
            current = commands.get(arm)
            if goal <= (0. if current is None else current)+1e-6:
                continue
            # Leave an actually empty hand free to reopen for recovery.
            if hands and grip_status(hands[arm], self.empty_m) == 'empty_or_lost':
                continue
            if any(a != arm for a in self.lost):
                raise ValueError('Grip loss on the other arm. Regrasp before releasing support')
            if any(a != arm for a in self.recheck) or any(a != arm for a in unsettled):
                raise ValueError('Other gripper still closing or unstable. Recheck support before opening')

    def support(self, hands, required, verified=False):
        if not required:
            return
        signals = self.signals(hands)
        failures = []
        for arm in required:
            status = signals[arm]
            if arm in self.recheck:
                failures.append(f'{arm} support unstable after motion error')
                continue
            if status == 'unknown' and hands[arm].squeezing and verified is True:
                continue
            if status != 'possible_contact':
                failures.append(f'{arm} support {status}')
        if failures:
            raise ValueError(', '.join(failures) + '. Inspect the grasp before loading')

    def loss(self, hands, before, required=()):
        initial = self.signals(before)
        for arm,h in hands.items():
            status = self._status(arm, h, before[arm])
            if status in ('empty_or_lost','gap_decreased') and (
                    arm in required or initial[arm]=='possible_contact'):
                return arm+'_'+status
        return None

    def update(self, step, hands, before, stopped=None):
        # Re-reading a smaller but nonzero gap cannot re-establish support.
        # Require a measured opening followed by a new squeeze.
        for arm,h in hands.items():
            if not before or arm not in before:
                continue
            prev = before[arm]
            status = self._status(arm, h, prev)
            if self.track_closure:
                held = grip_status(prev, self.empty_m) == 'possible_contact'
                if status == 'possible_contact':
                    self.reference.setdefault(arm, prev if held else h)
                    # Continued narrowing after a failed motion is ambiguous. Do
                    # not latch loss, but require a fresh stable measurement.
                    if held and stopped and prev.gap_m - h.gap_m > STABLE_GAP_M:
                        self.recheck.add(arm)
                    elif not held or abs(prev.gap_m - h.gap_m) <= STABLE_GAP_M:
                        self.recheck.discard(arm)
                elif not h.squeezing or status in ('gap_decreased', 'empty_or_lost'):
                    self.reference.pop(arm, None)
                    self.recheck.discard(arm)
            if (status=='possible_contact' and prev.squeezing is False and prev.measured
                    and prev.gap_m is not None and prev.gap_m>self.empty_m):
                self.lost.pop(arm,None)
            elif status in ('gap_decreased','empty_or_lost') and (
                    arm in self.lost or grip_status(prev,self.empty_m)=='possible_contact'):
                self.lost[arm] = status
        signals = self.signals(hands,before)
        problems = {a:v for a,v in signals.items() if v in ('empty_or_lost','gap_decreased')}
        if stopped:
            problems['motion'] = stopped
        if problems:
            self.last_event = dict(step=step,signals=problems)
        return signals

    def state(self, hands):
        state = dict(grip=self.signals(hands),last_event=self.last_event)
        if self.recheck:
            state['support_recheck'] = sorted(self.recheck)
        return state

    @staticmethod
    def carry(hands, center, separation):
        if set(hands) != {'left','right'}:
            raise ValueError('Requires two independent hands')
        ordered = {a:hands[a] for a in ('left','right')}
        return {a:(p,None) for a,p in translate(ordered,center,separation).items()}
