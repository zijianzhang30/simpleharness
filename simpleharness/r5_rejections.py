"""Summarize repeated endpoint rejections without making or blocking commands."""
import math


class RejectionHistory:
    """Group unsuccessful target points relative to the latest request in metres."""

    def __init__(self):
        self.attempts = []

    def observe(self, op, args, feedback):
        # Any applied command can change the scene or reachability, even when
        # the target was missed. Never carry a warning across that boundary.
        if feedback['status'] != 'rejected' or feedback['steps_used']:
            self.attempts.clear()
            return None
        if op != 'move' or '[goal_ik_not_found]' not in feedback['message']:
            return None
        arm, xyz, _ = args
        if (not isinstance(xyz, (tuple, list)) or len(xyz) != 3
                or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xyz)):
            return None
        self.attempts.append((arm,tuple(xyz),feedback['command_s']))
        nearby = [(math.dist(p,xyz),seconds) for a,p,seconds in self.attempts
                  if a == arm and math.dist(p,xyz) <= .030]
        if len(nearby)<3:
            return None
        return dict(arm=arm, attempts=len(nearby),
                    farthest_mm=round(max(d for d,_ in nearby)*1000,2),
                    command_s=round(sum(s for _,s in nearby),3))


def describe(group):
    return (f" {group['attempts']} rejected {group['arm']} targets within 30 mm of "
            f"this point since the last applied action ({group['command_s']:.1f}s in commands). "
            "Recheck the scene and both arms' poses before repeating this approach.")
