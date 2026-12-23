"""Shared measured feedback for single- and dual-arm sessions."""
from simpleharness.manipulation import grip_status, translate


class Feedback:
    def __init__(self, empty_m=.004, drop_m=.012):
        self.empty_m, self.drop_m = empty_m, drop_m
        self.last_event = None
        self.lost = {}

    def signals(self, hands, before=None):
        return {a:self.lost.get(a,grip_status(h,self.empty_m,(before or {}).get(a),self.drop_m))
                for a,h in hands.items()}

    def guard_opening(self, goals, commands):
        """A suspect support cannot justify opening the other hand, even via raw act."""
        for arm,goal in goals.items():
            if not any(a != arm for a in self.lost):
                continue
            current = commands.get(arm)
            if goal > (0. if current is None else current)+1e-6:
                raise ValueError('Grip loss on the other arm. Regrasp before releasing support')

    def support(self, hands, required, verified=False):
        for arm in required:
            status = self.signals(hands)[arm]
            if status == 'unknown' and hands[arm].squeezing and verified is True:
                continue
            if status != 'possible_contact':
                raise ValueError(f'{arm} support {status}. Inspect the grasp before loading')

    def loss(self, hands, before, required=()):
        initial = self.signals(before)
        for arm,h in hands.items():
            status = grip_status(h,self.empty_m,before[arm],self.drop_m)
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
            status = grip_status(h,self.empty_m,prev,self.drop_m)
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
        return dict(grip=self.signals(hands),last_event=self.last_event)

    @staticmethod
    def carry(hands, center, separation):
        if set(hands) != {'left','right'}:
            raise ValueError('Requires two independent hands')
        ordered = {a:hands[a] for a in ('left','right')}
        return {a:(p,None) for a,p in translate(ordered,center,separation).items()}
