"""Reacquire a coaxial grip after a loaded stroke using fresh public observations."""
import numpy as np


GUIDE = """
For end-on turns with an independently supported workpiece, save closing
directions (world vectors) before running out of wrist travel. To reset and
turn again, preview robo.regrasp_turn(arm,locate,closings,deg,depth,gap,
release,rise=0.,clear=.012,bias=(0,0,0),tolerance=.002,execute=False).
Supply a read-only locate() function that remeasures and returns (grip_xyz,
outward_axis) or None each call. The TCP is depth metres OUTWARD of grip_xyz
plus world bias. gap and release are closed and open jaw widths in METRES.
Choose gap with pinch. Checks the open reset, approach and next stroke. With
execute=True it opens, resets, remeasures, approaches, rechecks alignment,
closes, remeasures and turns once. Inspect ok, phase, reason and stroke.
A failure may leave a hand open. Reobserve before repeating. No grasp identity,
scene clearance or object angle guarantee. Only use with a stable other grip.
robo.refine_axis(points,pivot,axis,radius,span) fits exposed round sections
of an Nx3 depth patch between span=(near,far) metres BEHIND pivot along
-axis. Returns (point,axis) or None. Corrects lateral offset and tilt only.
Measure axial position separately. Never pass an old frame as a fresh one.
"""


def _vector(v, normalize=False):
    a = np.asarray(v, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('expected finite world vector')
    if normalize:
        length = np.linalg.norm(a)
        if length < 1e-8:
            raise ValueError('expected a direction')
        a = a / length
    return a


def refine_axis(points, pivot, axis, radius, span):
    """Regress circle centers along the visible length, rejecting inconsistent fits."""
    p = np.asarray(points, dtype=float)
    center, a = _vector(pivot), _vector(axis, True)
    near, far = span
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite([near, far, radius]).all()
            or not (0 < radius and 0 <= near < far and far-near >= 4*radius)):
        raise ValueError('expected Nx3 patch, positive radius and increasing span')
    u = _vector(np.cross(a, np.eye(3)[np.argmin(abs(a))]), True)
    basis = np.column_stack((a, u, np.cross(a, u)))
    local = (p[np.isfinite(p).all(axis=1)] - center) @ basis
    local = local[np.linalg.norm(local[:, 1:], axis=1) <= 3*radius]
    samples = []
    step = (far-near)/10
    for d in np.linspace(near, far, 11):
        xy = local[abs(local[:, 0]+d) <= .28*step, 1:]
        if len(xy) < 12:
            continue
        origin = xy.mean(axis=0)
        xy = xy-origin
        fit, _, rank, _ = np.linalg.lstsq(
            np.column_stack((2*xy, np.ones(len(xy)))), (xy**2).sum(axis=1), rcond=None)
        r = np.sqrt(max(0., fit[2]+fit[:2]@fit[:2]))
        residual = abs(np.linalg.norm(xy-fit[:2], axis=1)-r)
        if (rank == 3 and abs(r-radius) < .22*radius
                and np.median(residual) < .09*radius and np.ptp(xy, axis=0).max() >= radius):
            samples.append([-d, *(origin+fit[:2])])
    if len(samples) < 5:
        return None
    rows = np.array(samples)
    for _ in range(2):
        if len(rows) < 5 or np.ptp(rows[:, 0]) < .45*(far-near):
            return None
        design = np.column_stack((np.ones(len(rows)), rows[:, 0]))
        offset, slope = fit = np.linalg.lstsq(design, rows[:, 1:], rcond=None)[0]
        error = np.linalg.norm(rows[:, 1:] - design@fit, axis=1)
        rows = rows[error < .15*radius]
    if (len(rows) < 5 or np.ptp(rows[:, 0]) < .45*(far-near)
            or np.linalg.norm(slope) > .25 or np.linalg.norm(offset) > 2*radius):
        return None
    return center + basis[:, 1:]@offset, _vector(a + basis[:, 1:]@slope, True)


def regrasp_turn(robo, arm, locate, closings, deg, depth, gap, release, rise=0.,
                 clear=.012, bias=(0, 0, 0), tolerance=.002, *, execute=False):
    """One reset and loaded stroke. Never add unloaded wrist travel to progress."""
    other = {'left': 'right', 'right': 'left'}[arm]
    bias = _vector(bias)
    directions = [_vector(v, True) for v in closings]
    if (type(execute) is not bool or not callable(locate) or not directions
            or not np.isfinite([deg, depth, gap, release, rise, clear, tolerance]).all()
            or not (0 < abs(deg) < 180 and 0 < gap < release <= .070
                    and min(depth, clear, tolerance) > 0)):
        raise ValueError('invalid regrasp parameters')
    start = robo.state()
    held = start['opening'][other]
    result = dict(ok=False, passed=False, phase='preview')

    def stop(reason):
        return dict(result, reason=reason)

    def measure():
        pair = locate()
        if pair is None:
            return None
        return _vector(pair[0]), _vector(pair[1], True)

    def stable():
        v = robo.state()['opening'][other]
        return .03 < v < .97 and abs(v-held) <= .045

    def candidates(line, retreat):
        center, axis = line
        target = center + depth*axis + bias
        poses = [(target, robo.orient(-axis, v)) for v in directions
                 if abs(axis@v) < .95]
        rows = robo.turn_options(arm, poses, center, axis, deg, rise, tolerance)
        for row in rows:
            p, q = poses[row['index']]
            reset = (p + clear*axis, q)
            if retreat and not robo.pair().check(**{arm:reset}).passed:
                continue
            return (reset if retreat else (p, q)), row
        return None

    if not stable():
        return stop('anchor_gap')
    if not gap < .070*start['opening'][arm] < release:
        return stop('initial_gap')
    line = measure()
    if line is None:
        return stop('unseen')
    option = candidates(line, True)
    if option is None:
        return stop('no_reset')
    _, plan = option
    limit = start.get('max_decisions', 60)
    if start['decisions']+4+plan['segments'] > limit:
        return stop('decision_budget')
    result.update(passed=True, plan=plan)
    if not execute:
        return result
    result['phase'] = 'release'
    t = robo.gripper(arm, release/.070)
    if t.status != 'completed' or .070*robo.state()['opening'][arm] < release-.001:
        return stop('release_failed')
    if not stable():
        return stop('anchor_gap')
    result['phase'] = 'reset'
    line = measure()
    if line is None:
        return stop('unseen')
    option = candidates(line, True)
    if option is None:
        return stop('no_reset')
    reset, plan = option
    if robo.state()['decisions']+3+plan['segments'] > limit:
        return stop('decision_budget')
    t = robo.move(arm, *reset)
    if not t.ok:
        return stop(t.status)
    if not stable():
        return stop('anchor_gap')
    if .070*robo.state()['opening'][arm] < release-.002:
        return stop('jaw_change')
    line = measure()
    if line is None:
        return stop('unseen')
    option = candidates(line, False)
    if option is None:
        return stop('no_approach')
    pose, plan = option
    if robo.state()['decisions']+2+plan['segments'] > limit:
        return stop('decision_budget')
    result.update(phase='approach', plan=plan)
    t = robo.move(arm, *pose)
    if not t.ok:
        return stop(t.status)
    if not stable():
        return stop('anchor_gap')
    line = measure()
    if line is None:
        return stop('unseen')
    center, axis = line
    wrist = robo.reach(arm)
    error = wrist.pos + depth*wrist.r[:, 0] - center
    result['alignment_m'] = float(np.linalg.norm(error))
    if result['alignment_m'] > tolerance or -wrist.r[:, 0]@axis < .99:
        return stop('alignment')
    if .070*robo.state()['opening'][arm] < release-.002:
        return stop('jaw_change')
    result['phase'] = 'close'
    t = robo.gripper(arm, gap/.070)
    measured = .070*robo.state()['opening'][arm]
    result['measured_gap_m'] = measured
    if t.status != 'completed' or not gap+.0005 < measured < release-.0005:
        return stop('no_load')
    if not stable():
        return stop('anchor_gap')
    line = measure()
    if line is None:
        return stop('unseen')
    wrist = robo.reach(arm)
    if (np.linalg.norm(wrist.pos + depth*wrist.r[:, 0] - line[0]) > 2*tolerance
            or -wrist.r[:, 0]@line[1] < .99):
        return stop('loaded_alignment')
    result['phase'] = 'turn'
    stroke = robo.turn(arm, *line, deg, rise=rise, tolerance=tolerance, execute=True)
    result.update(stroke=stroke, ok=stroke['ok'])
    if not stroke['ok']:
        return stop(stroke['reason'])
    result['phase'] = 'done'
    return result


def bind_regrasp(robo):
    robo.refine_axis = refine_axis
    robo.regrasp_turn = lambda *args, **kwargs: regrasp_turn(robo, *args, **kwargs)
