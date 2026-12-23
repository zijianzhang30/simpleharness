"""Infer X5 grip from public, rate-limited commands. No object or simulator state."""
from dataclasses import dataclass
from math import isfinite

from simpleharness.manipulation.aligned import Controller
from simpleharness.feedback import Feedback
from simpleharness.manipulation import Hand
from .robodojo_motion import RoboDojo
from simpleharness.manipulation.x5 import ARMS


@dataclass
class GripTracker:
    """One update per native step. Distances are metres, commands are normalized."""
    previous: float | None = None
    reference: float | None = None
    slipped: bool = False
    status: str = 'unknown'

    def observe(self, target, applied, drop_m=.012, loaded=False):
        if not all(isfinite(x) and 0 <= x <= 1 for x in (target, applied)):
            raise ValueError('Invalid X5 gripper signal')
        # Two 54 mm strokes. The X5 controller clips requested position to
        # finger position +/- 0.2. Only undo clipping when it is observable.
        # Pad offset and closed/jammed thresholds follow the RoboDojo rig
        # calibration in HexaShell (world.py and motion/rig.py).
        error = applied - target
        offset = .2 if error > 1e-5 else -.2 if error < -1e-5 else 0.
        opening = min(1., max(0., applied + offset))
        gap = max(0., .108 * opening - .0193)
        holding = None
        if target > .05:
            self.reference = self.previous = None
            self.status = 'not_squeezing'
            if applied > .05:
                self.slipped = False
            if target >= .95 and applied >= .95:
                holding = False
        else:
            empty = applied <= .01
            blocked = error > .01 and applied < .78
            stable = self.previous is not None and abs(applied - self.previous) <= .02
            self.previous = applied if blocked else None
            if (loaded and empty) or (self.reference is not None and
                                      (empty or self.reference - gap > drop_m)):
                self.slipped, self.reference = True, None
            if empty:
                self.status, holding = 'estimated_empty', False
            elif not self.slipped and blocked and (stable or self.reference is not None):
                if self.reference is None:
                    self.reference = gap
                self.status, holding = 'estimated_contact', True
            else:
                self.status = 'unknown'
        if self.slipped:
            self.status = 'suspected_slip'
            holding = None
        return dict(applied_command=applied, gap_estimate_m=gap, holding_estimate=holding,
                    suspected_slip=self.slipped)


class GripSession(RoboDojo):
    """Preserve the requested goal even when an idle hand's applied value differs."""
    targets = None

    def _send(self, plan, i):
        targets = {a:float(plan.commands[a][i]) for a in ARMS}
        super()._send(plan, i)
        self.targets = targets


class GripFeedback(Feedback):
    def __init__(self):
        super().__init__()
        self.trackers = {a:GripTracker() for a in ARMS}
        self.required = ()
        # Estimates stop the current Cell. Keep them separate from the measured
        # loss latch in Feedback, which would block opening *either* empty hand.
        self.reported = set()
        self.awaiting_observation = False

    def signals(self, hands, before=None):
        return {a:t.status for a,t in self.trackers.items()}

    def support(self, hands, required, verified=False):
        for arm in required:
            status = self.trackers[arm].status
            if verified is not True or status not in ('estimated_contact', 'unknown'):
                raise ValueError(f'{arm} support {status}. Check RGB and regrasp if needed')
        self.required = required

    def loss(self, hands, before, required=()):
        for arm,t in self.trackers.items():
            if t.slipped and arm not in self.reported:
                return arm+'_suspected_slip'
        return None

    def update(self, step, hands, before, stopped=None):
        self.required = ()
        signals = self.signals(hands)
        self.reported = {a for a,s in signals.items() if s == 'suspected_slip'}
        self.awaiting_observation = bool(stopped and stopped.endswith('_suspected_slip'))
        if stopped:
            self.last_event = dict(step=step, signals=dict(signals, motion=stopped))
        return signals


class GripController(Controller):
    def __init__(self, source, backend=None):
        super().__init__(source, 'robodojo', backend)

    def enrich(self, packet, deadline):
        # Only the episode loop calls this, after capturing the next RGB packet.
        # State reads, previews and caught worker exceptions cannot resume motion.
        if self.feedback.awaiting_observation:
            packet['slip_stop'] = sorted(self.feedback.reported)
            self.feedback.awaiting_observation = False

    def execute(self, plan, preview, **kwargs):
        if not preview and self.feedback.awaiting_observation:
            raise ValueError('Suspected slip. Wait for the next turn to inspect both hands')
        return super().execute(plan, preview, **kwargs)

    def refresh(self):
        first = self.frame is None
        previous = self.frame
        super().refresh()
        if previous == self.frame:
            return
        if first:
            self.feedback = GripFeedback()
        for arm, state in self.arms.items():
            applied = state['command']
            target = applied if first else self.source.targets[arm]
            # Keep gap=None and Hand.measured=False. Only the estimate fields
            # carry information derived from the X5 control law.
            self.hands[arm] = Hand(state['xyz'], None, target <= .05, measured=False)
            tracker = self.feedback.trackers[arm]
            estimate = tracker.observe(target, applied, self.feedback.drop_m,
                                       loaded=arm in self.feedback.required)
            state.update(command=target, **estimate)
