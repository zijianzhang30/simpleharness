"""Post-action object estimates using the same depth and TCPs as the R5 worker."""
import numpy as np

from simpleharness.perception.geometry import Camera
from .r5_pivot import watch


GUIDE = """
Track object motion early. Register the applicable depth monitor from your
measurements. It runs automatically after dispatched actions. Inspect the
dict t.tracking and packet.tracking before continuing. If contact changes,
take a fresh view, correct the geometry and use smaller increments.

For rectangular parts moving together, BEFORE moving register
robo.track_edges([xmin,xmax,ymin,ymax], [z1,z2], short_side, band=.006).
Use world metres, an XY region covering the motion, side MID-height Z per
part (not the top), and estimated shorter horizontal dimension of the
initially aligned parts. Keep height bands separate. Returns the tracking
dict. 'yaw_deg' lists estimated rotation since registration in input order.
'spread_deg' measures disagreement. Check both parts separately. Straight
visible edges only. Occlusion and turns over 45 deg may alias. If 'unknown',
re-observe and register again; previous cumulative estimates are lost.

For an elongated part, just AFTER closing the holding hand, BEFORE lifting,
call robo.track_grasp(arm, feature_xyz, radius=.008, recess=.010). Select a
visible far feature at least 30 mm from the pinch. It fits swing about the
closing axis with a tube of sampled depth points. 'pivot_deg' is relative
to rigid carry. 'center' and 'rotation' predict updated world feature XYZ
and the rotation from capture only when visual=='supported'. Use them to
re-estimate the working axis and contact target, verify in images. Unknown
does not mean zero motion. Cannot detect axial slip or confirm a grasp.
A new gripper command on the holding arm ends tracking. Each registration
replaces the previous monitor. robo.stop_tracking() clears it.
"""


class Depth:
    def __init__(self, depth, step, meta):
        self.step = step
        self.depth = np.asarray(depth)
        h, w = self.depth.shape
        pose = np.asarray(meta['extrinsic_matrix']) @ np.diag([1, -1, -1, 1])
        self.calibration = Camera(meta['intrinsic_matrix'], pose, w, h)

    def xyz(self):
        y, x = np.nonzero(np.isfinite(self.depth) & (self.depth > 0))
        rays = np.c_[x, y, np.ones_like(x)] @ np.linalg.inv(self.calibration.intrinsics).T
        pose = self.calibration.camera_to_world
        return rays * self.depth[y, x, None] @ pose[:3, :3].T + pose[:3, 3]


def side(points):
    """Fit the most supported 3 mm strip, then measure its visible extent."""
    p = np.asarray(points, dtype=float)
    p = p[np.isfinite(p).all(1), :2]
    p = p[::max(2, (len(p)+4095)//4096)]
    if len(p) < 50:
        return None
    p = p - np.median(p, axis=0)

    def score(degrees):
        theta = np.deg2rad(degrees)
        projected = p @ np.array([-np.sin(theta), np.cos(theta)])
        bins = np.floor(projected / .001).astype(int)
        stride = int(np.ptp(bins)) + 5
        ids = bins - bins.min() + np.arange(len(theta)) * stride
        counts = np.bincount(ids.ravel(), minlength=stride*len(theta)).reshape(len(theta), stride)
        hist = counts[:, :-2] + counts[:, 1:-1] + counts[:, 2:]
        j, k = np.unravel_index(hist.argmax(), hist.shape)
        mask = abs(bins[:, j] - (k + bins.min() + 1)) <= 1
        along = p[mask] @ np.array([np.cos(theta[j]), np.sin(theta[j])])
        return float(degrees[j]), float(np.ptp(np.percentile(along, [1, 99]))), int(mask.sum())

    coarse, _, _ = score(np.arange(0, 180, 2.))
    angle, length, count = score(np.arange(coarse-2, coarse+2.1, .25))
    if length < .035 or count < .12*len(p):
        return None
    return angle % 180, round(length, 3)


class Edges:
    def __init__(self, bounds, levels, short_side, band):
        rect = np.asarray(bounds, dtype=float)
        z = np.asarray(levels, dtype=float)
        if (rect.shape != (4,) or not np.isfinite(rect).all()
                or not np.all((np.diff(rect.reshape(2, 2)) > 0) & (np.diff(rect.reshape(2, 2)) <= 2))):
            raise ValueError('expected [xmin,xmax,ymin,ymax] within a 2 m span')
        if (z.ndim != 1 or not 1 <= len(z) <= 6 or not np.isfinite(z).all()
                or not .001 <= band <= .05 or np.any(np.diff(np.sort(z)) < 2*band)
                or not .035 <= short_side <= 2):
            raise ValueError('use separate height bands and metric dimensions')
        self.bounds, self.levels, self.band = rect, z, band
        self.cutoff = short_side + .015
        self.reference = None
        self.yaw = [0.] * len(z)

    def update(self, frame):
        x0, x1, y0, y1 = self.bounds
        p = frame.xyz().reshape(-1, 3)
        x, y = p[:, :2].T
        p = p[(x>x0) & (x<x1) & (y>y0) & (y<y1)]
        hits = [side(p[abs(p[:, 2]-z) < self.band]) for z in self.levels]
        if self.reference is None:
            if None in hits:
                raise ValueError('no clear side in one or more bands; check bounds and heights')
            self.reference = [a - (90 if l > self.cutoff else 0) for a, l in hits]
        for i, hit in enumerate(hits):
            if hit is None or self.yaw[i] is None:
                self.yaw[i] = None
                continue
            angle, length = hit
            long = length > self.cutoff
            period = 180 if long else 90
            delta = angle - (90 if long else 0) - self.reference[i] - self.yaw[i]
            self.yaw[i] += (delta + period/2) % period - period/2
        known = None not in self.yaw
        spread = max(self.yaw)-min(self.yaw) if known else None
        return dict(mode='edges', visual='estimated' if known else 'unknown',
                    yaw_deg=list(self.yaw), spread_deg=spread,
                    visible_m=[v[1] if v else None for v in hits],
                    review=not known or spread >= 15)


class Tracker:
    def __init__(self, meta, depth, state):
        self.meta, self.depth, self.state = meta, depth, state
        self.clear()

    def clear(self):
        self.edges = self.grasp = self.arm = None
        self.latest = dict(mode='off')
        return self.latest

    def frame(self):
        return Depth(self.depth(), self.state()['step'], self.meta)

    def register(self, op, args):
        if op == 'stop_tracking':
            return self.clear()
        if op == 'track_edges':
            edges = Edges(*args)
            initial = edges.update(self.frame())
            self.clear()
            self.edges = edges
        elif op == 'track_grasp':
            arm, center, radius, recess = args
            grasp = watch(self.state, arm, center, self.frame(), radius=radius, recess=recess)
            self.clear()
            self.grasp, self.arm = grasp, arm
            initial = dict(mode='grasp', arm=arm, visual='reference')
        else:
            raise ValueError('unknown tracker')
        self.latest = initial
        return initial

    def after(self, op, args, value):
        if value['status'] == 'rejected':
            return self.latest
        if self.grasp and op == 'gripper' and args[0] == self.arm:
            return self.clear()
        if not value['steps_used']:
            return self.latest
        try:
            if self.edges:
                self.latest = self.edges.update(self.frame())
            elif self.grasp:
                v = self.grasp(self.frame())
                self.latest = dict(mode='grasp', arm=self.arm, visual=v['visual'],
                                   pivot_deg=v['pivot_deg'], matched=v['matched'],
                                   review=v['pivot_deg'] is None or abs(v['pivot_deg']) >= 5)
                if v['center'] is not None:
                    self.latest.update(center=v['center'].tolist(), rotation=v['rotation'].tolist())
        except Exception as exc:
            # Losing a sensor must never lose the receipt for an executed command.
            self.clear()
            self.latest = dict(mode='off', visual='unknown', review=True, error=type(exc).__name__)
        return self.latest
