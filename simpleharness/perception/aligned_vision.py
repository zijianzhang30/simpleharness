"""RGB observations shared by the two policy adapters. No object poses or simulator depth."""
import numpy as np
from scipy.signal import correlate

from .calibrated_views import fit_fixed
from simpleharness.adapters.llm4robot.r5_coord import regions
from .self_calibration import Landmark
from .stereo import locate, rays


def project_region(cam, pixels, z):
    rc = np.asarray(pixels, float)
    if not rc.size:
        return np.empty((0,3))
    if (rc.ndim != 2 or rc.shape[1] != 2 or not np.isfinite(rc).all()
            or (rc < 0).any() or (rc >= (cam.height,cam.width)).any() or not np.isfinite(z)):
        raise ValueError('Expected visible row,column pairs and a known height')
    origin = cam.camera_to_world[:3,3]
    directions = rays(cam,rc)
    if (abs(directions[:,2]) < 1e-7).any():
        raise ValueError('Ray parallel to plane')
    scale = (z-origin[2])/directions[:,2]
    if (scale <= 0).any():
        raise ValueError('Plane behind camera')
    return origin + scale[:,None]*directions


def match_patch(gray, patch, at, radius=36):
    r = len(patch)//2
    lo = np.maximum(at-radius-r, 0)
    hi = at+radius+r+1
    window = gray[lo[0]:hi[0],lo[1]:hi[1]]
    kernel = np.ones_like(patch)
    def sums(a):
        return correlate(a, kernel, mode='valid')
    energy = sums(window**2)-sums(window)**2/patch.size
    scores = correlate(window,patch-patch.mean(),mode='valid') / np.sqrt(
        np.maximum(energy,1.) * patch.var()*patch.size)
    peak = np.unravel_index(scores.argmax(),scores.shape)
    score = float(scores[peak])
    rr,cc = np.indices(scores.shape)
    scores[(rr-peak[0])**2+(cc-peak[1])**2 <= r*r] = -1
    if score < .78 or score-scores.max() < .07:
        return None
    return lo+peak+r, score


class LoadWatch:
    """Compare a visible object feature with rigid motion predicted from measured TCP poses."""
    def __init__(self, image, pixel, xyz, tcp):
        self.anchor = np.rint(pixel).astype(int)
        row,col = self.anchor
        if (self.anchor < 6).any() or (self.anchor+6 >= image.shape[:2]).any():
            raise ValueError('Patch crosses border')
        self.patch = image[row-6:row+7,col-6:col+7].mean(axis=2)
        if self.patch.std() < 5:
            raise ValueError('Insufficient texture')
        self.offset = np.asarray(tcp['R']).T @ (np.asarray(xyz)-tcp['xyz'])
        self.at = self.anchor

    def check(self, image, camera, tcp):
        predicted = np.asarray(tcp['xyz']) + np.asarray(tcp['R']) @ self.offset
        try:
            rc = np.array(camera.check_pixel(camera.project(predicted)[:2]))
        except ValueError:
            return dict(status='unknown',reason='outside_view')
        # Keep the original patch and search locally to avoid drifting to another object.
        if np.max(abs(rc-self.at)) > 36:
            return dict(status='unknown',reason='motion_too_large')
        match = match_patch(image.mean(axis=2), self.patch, self.at)
        if match is None:
            return dict(status='unknown',reason='ambiguous_or_lost')
        self.at,score = match
        error = float(np.linalg.norm(self.at-rc))
        motion = float(np.linalg.norm(rc-self.anchor))
        status = 'inconsistent' if error > 6 else 'consistent' if motion >= 10 else 'unknown'
        return dict(status=status,pixel=self.at,score=score,error_px=error,expected_motion_px=motion)


class Vision:
    def __init__(self, source):
        self.source = source
        self.fixed = None
        self.samples = ([], [])
        self.points = {}
        self.regions = {}
        self.watches = {}

    def update(self, step, images, cameras):
        self.step = step
        self.images, self.cameras = images, dict(cameras)
        if self.fixed is not None:
            if images['head'].shape[:2] != (self.fixed.height,self.fixed.width):
                raise ValueError('Fixed camera resolution changed')
            self.cameras['head'] = self.fixed

    def landmark(self, xyz, pixel, check):
        rc = np.asarray(pixel,float)
        if rc.shape != (2,) or not np.isfinite(rc).all():
            raise ValueError('Expected head pixel')
        if any(np.linalg.norm(xyz-p.xyz)<.005 for group in self.samples for p in group):
            raise ValueError('Use independent TCP positions')
        self.samples[int(bool(check))].append(Landmark(tuple(xyz),tuple(rc+.5),
                                                        self.images['head'].shape[:2]))
        return list(map(len,self.samples))

    def fit_head(self):
        camera, fit = fit_fixed(*self.samples)
        self.cameras['head'] = self.fixed = camera
        self.points.clear()
        self.regions.clear()
        self.watches.clear()
        self.source = 'held_out_tcp_fit'
        return dict(train=fit.fit_count, check_errors_px=fit.check_errors_px)

    def locate(self, source, pixel, z=None, pair=None):
        return locate(self.images,self.cameras,source,pixel,z=z,pair=pair)

    def watch(self, arm, tcp, pixel, z=None, pair=None):
        self.watches.pop(arm,None)
        if pixel is None:
            return dict(status='off')
        if tcp['command'] > .05:
            raise ValueError('Seed a visible object feature after squeezing')
        location = self.locate('head',pixel,z,pair)
        if location['xyz'] is None:
            return dict(status='unknown',reason=location['reason'])
        self.watches[arm] = LoadWatch(self.images['head'],pixel,location['xyz'],tcp)
        return dict(status='seeded',step=self.step,method=location['method'])

    def check_loads(self, arms):
        results = {}
        for arm,watch in list(self.watches.items()):
            if arms[arm]['command'] > .05:
                del self.watches[arm]
                continue
            result = watch.check(self.images['head'],self.cameras['head'],arms[arm])
            results[arm] = dict(result,step=self.step)
            if result.get('reason') or result['status']=='inconsistent':
                del self.watches[arm]
        return results

    def track(self, name, pixel=None, z=None):
        """Follow an isolated texture in the fixed head image. Reseed after loss."""
        gray = self.images['head'].mean(axis=2)
        r = 6
        if pixel is not None:
            at = np.rint(self.cameras['head'].check_pixel(pixel)).astype(int)
            if (at<r).any() or (at+r>=gray.shape).any():
                raise ValueError('Patch crosses border')
            patch = gray[at[0]-r:at[0]+r+1, at[1]-r:at[1]+r+1].copy()
            if patch.std() < 5:
                raise ValueError('Insufficient texture')
            score = 1.
        else:
            if name not in self.points:
                raise ValueError('Seed a visible head pixel first')
            step,patch,at,score = self.points[name]
            if step != self.step:
                match = match_patch(gray,patch,at)
                if match is None:
                    del self.points[name]
                    return dict(pixel=None, xyz=None, reason='ambiguous_or_lost')
                at,score = match
        self.points[name] = self.step,patch,at,score
        return dict(pixel=at,score=score,step=self.step,**self.locate('head',at,z))

    def region(self, name, pixels, z, camera='head'):
        """Integrate successive edge estimates only across observed, distinct frames."""
        last, prior, total = self.regions.get(name,(None,None,None))
        if last == self.step:
            raise ValueError('Already measured on this step')
        cloud = project_region(self.cameras[camera],pixels,z)
        info = regions({name:cloud},{name:prior})[name]
        if info.yaw_deg is None:
            total = None
        elif info.dyaw_deg is None:
            total = 0.
        else:
            total += info.dyaw_deg
        self.regions[name] = self.step,info,total
        return dict(info,step=self.step,net_deg=total)
