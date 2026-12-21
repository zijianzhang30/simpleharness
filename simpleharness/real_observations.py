"""Read-only LLM4Robot hardware observations. No controller, network or motion API."""
from math import isfinite

from .calibrated_views import Views
from .feedback import Feedback
from .manipulation import Hand
from .r5_kinematics import matrix


class RealObservations:
    def __init__(self, *, max_age_s, max_skew_s, empty_m, drop_m):
        if not all(isfinite(v) and v>0 for v in (max_age_s,max_skew_s,empty_m,drop_m)):
            raise ValueError('Supply measured sensor timing and calibrated grip thresholds')
        self.max_age,self.max_skew = max_age_s,max_skew_s
        self.feedback = Feedback(empty_m,drop_m)
        self.previous,self.last_time = None,None

    def read(self, arms, views, *, time_s, now_s):
        if set(arms) != {'left','right'}:
            raise ValueError('Need both arms')
        images = Views(views,now_s=now_s,max_age_s=self.max_age,max_skew_s=self.max_skew)
        if (not isfinite(time_s) or not 0<=now_s-time_s<=self.max_age
                or self.last_time is not None and time_s<=self.last_time
                or any(abs(v.time_s-time_s)>self.max_skew for v in views.values())):
            raise ValueError('Stale or unsynchronized robot readings')
        hands,public = {},{}
        for a in ('left','right'):
            data = arms[a]
            r = matrix(data['quat_wxyz'])
            goal = data.get('command')
            if goal is not None and not 0<=goal<=1:
                raise ValueError('Expected normalized gripper command')
            gap = data.get('measured_gap_m')
            hand = Hand(data['xyz'],gap,None if goal is None else goal<=.05,measured=gap is not None)
            hands[a] = hand
            public[a] = dict(xyz=hand.position,quat_wxyz=data['quat_wxyz'],R=r.tolist(),
                             gap=gap,command=goal)
        grip = self.feedback.update(time_s,hands,self.previous)
        self.last_time,self.previous = time_s,hands
        return dict(public,time_s=time_s,grip=grip,last_event=self.feedback.last_event,
                    read_only=True,benchmark='llm4robot-real'),images
