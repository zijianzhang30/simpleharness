"""Optional gap planning for a wider grasp surface next to a narrower part."""
import numpy as np

# Nominal simulation width. A hardware adapter must use its own calibration.
MAX_WIDTH = .070

GUIDE = """
When a grasp spans adjacent parts, full closure may pinch both. Use
robo.pinch(arm,width,avoid,offset=0.,clearance=.0005,execute=False) to
preview a selective closing command. Width and avoid are the estimated
OUTER target width and narrower protected width along the closing direction
in metres. Offset bounds lateral centering error. Clearance is per side.
Use RGB-D estimates at the contact site, update them after regrasping.
The dict gives passed, gap_m and normalized opening. Repeat with execute=True
only after centering. Inspect measured_gap_m, status and the wrist image.
An obstructed closure or gap alone cannot identify the part held. Correct
alignment if no width interval remains. This model assumes parallel jaws
and centered parts; it does not sense contact force or compensate slip.
"""


def window(width,avoid,offset=0.,clearance=.0005):
    width,avoid,offset,clearance = map(float,(width,avoid,offset,clearance))
    if (not np.isfinite([width,avoid,offset,clearance]).all() or
            min(width,avoid,clearance)<=0 or offset<0):
        raise ValueError('expected positive finite widths and clearance, nonnegative offset')
    # Even the nearer pad must leave room around the protected surface.
    low = avoid+2*(clearance+offset)
    high = width-2*offset
    if width+2*offset>MAX_WIDTH:
        return dict(passed=False,reason='outside_jaw_span')
    if low>=high:
        return dict(passed=False,reason='no_selective_gap')
    return dict(passed=True,gap_m=low,opening=low/MAX_WIDTH,headroom_m=high-low)


def bind_pinch(robo):
    def pinch(arm,width,avoid,offset=0.,clearance=.0005,*,execute=False):
        if arm not in ('left','right') or type(execute) is not bool:
            raise ValueError('expected an arm name and a boolean execute flag')
        result = window(width,avoid,offset,clearance)
        if not execute or not result['passed']:
            return result
        if robo.state()['opening'][arm] <= result['opening']:
            return dict(result,passed=False,reason='not_a_closing_motion')
        receipt = robo.gripper(arm,result['opening'])
        gap = MAX_WIDTH*robo.state()['opening'][arm]
        return dict(result,status=receipt.status,measured_gap_m=gap,
                    below_requested=bool(gap<result['gap_m']))
    robo.pinch = pinch
