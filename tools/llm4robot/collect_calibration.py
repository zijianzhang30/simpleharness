"""Dedicated simulated R5 empty-hand calibration sweep. No model or task score."""
import json
import numpy as np

from simpleharness.adapters.llm4robot.r5 import public
from simpleharness.adapters.llm4robot.r5_contact import Reach, orient

# Offsets from each inferred base. Last three views per arm are held out.
VIEWS = (
    (0., .25, .15, 10), (.13, .32, .23, 35), (-.07, .37, .15, 20),
    (.14, .415, .14, 45), (.05, .28, .29, 30), (-.06, .30, .22, 55),
    (.09, .39, .245, 40), (.035, .44, .16, 25), (-.04, .26, .19, 50),
)


def collect(args, toolkit, backend, workspace, prompt, images, deadline):
    if not args.smoke or args.task != 'L3-03':
        raise ValueError("Only available as a dedicated simulated L3-03 smoke run")
    robo = toolkit.robo
    root = args.output/'sweep'
    root.mkdir()
    meta = robo.camera_meta('overview')
    if any(meta['distortion']):
        raise ValueError('Requires aligned rectified depth')
    np.save(root/'intrinsics.npy', np.asarray(meta['intrinsic_matrix']))
    count = 0
    with (root/'views.jsonl').open('x') as log:
        def capture(arm):
            state = public(robo.state())
            name = f"{state['decisions']:03d}"
            np.save(root/(name+'.npy'), robo.depth('overview'))
            return dict(name=name, tcp=state['tcp'][arm], opening=state['opening'][arm])

        for arm, sign in [('right', 1), ('left', -1)]:
            reach = Reach(public(robo.state()), arm)
            for i, (x,y,z,deg) in enumerate(VIEWS):
                angle = np.deg2rad(deg)
                q = orient([0,-np.cos(angle),-np.sin(angle)],[1,0,0])
                p = reach.base + [sign*x, -y, z]
                row = dict(arm=arm, index=i, split='fit' if i<6 else 'check')
                t = robo.move_to(p.tolist(), arm, q.tolist())
                if t.reached:
                    before = capture(arm)
                    robo.gripper(arm, 1. if before['opening'] < .5 else 0.)
                    after = capture(arm)
                    row.update(frames=[before,after])
                    count += 1
                else:
                    row.update(skipped=t.status)
                print(json.dumps(row), file=log, flush=True)
    if not count:
        raise RuntimeError('No camera observations captured')
    return dict(status='engineering_check', runtime='r5_calibration', pairs=count)
