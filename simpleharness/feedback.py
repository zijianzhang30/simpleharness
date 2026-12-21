"""Shared measured feedback for single- and dual-arm sessions."""
from .manipulation import grip_status, translate


class Feedback:
    def __init__(self, empty_m=.004, drop_m=.012):
        self.empty_m, self.drop_m = empty_m, drop_m
        self.last_event = None

    def signals(self, hands, before=None):
        return {a:grip_status(h,self.empty_m,(before or {}).get(a),self.drop_m)
                for a,h in hands.items()}

    def support(self, hands, required, verified=False):
        for arm in required:
            status = grip_status(hands[arm],self.empty_m)
            if status == 'unknown' and hands[arm].squeezing and verified is True:
                continue
            if status != 'possible_contact':
                raise ValueError(f'{arm} support {status}. Inspect the grasp before loading')

    def loss(self, hands, before, required=()):
        initial = self.signals(before)
        for arm,status in self.signals(hands,before).items():
            if status in ('empty_or_lost','gap_decreased') and (
                    arm in required or initial[arm]=='possible_contact'):
                return arm+'_'+status
        return None

    def update(self, step, hands, before, stopped=None):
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
