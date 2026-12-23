"""Task-independent endpoint previews. No dispatch or access to scores."""
import numpy as np
if __package__:
    from .r5_motion import route
    from .r5_contact import Reach, matrix, orient, quaternion, rotation, unit
else:
    from r5_motion import route
    from r5_contact import Reach, matrix, orient, quaternion, rotation, unit


def axial(reach, center, axis, closing, deg=15., rise=0., clearance=.04,
          recess=.012, symmetry=2):
    """Preview a coaxial pinch from outside an object at a measured position."""
    p = np.asarray(center, dtype=float)
    if (p.shape != (3,) or not np.isfinite([*p, deg, rise, clearance, recess]).all()
            or not 0 < recess < .018 or clearance <= 0
            or not isinstance(symmetry, int) or not 1 <= symmetry <= 24):
        raise ValueError('invalid center, clearance, finger recess or rotational symmetry')
    axis = unit(axis)
    wrist = matrix(orient(-axis, closing))
    options = []
    for k in range(symmetry):
        roll = k * 360. / symmetry
        r = rotation(axis, np.deg2rad(roll)) @ wrist
        q = quaternion(r)
        contact = p + recess * axis
        poses = [(contact + clearance * axis, q), (contact, q),
                 (contact + rise * axis, quaternion(rotation(axis, np.deg2rad(deg)) @ r))]
        preview = route(reach, poses)
        if not preview['feasible'] or max(preview['legs'][1:]) > 1.25:
            continue
        options.append(dict(pre=poses[0], contact=poses[1], turn=poses[2], roll=roll, **preview))
    return sorted(options, key=lambda a: a['travel'] + .08 / (.05 + a['margin']))


def bind_route(robo):
    robo.route = lambda arm, poses: route(robo.reach(arm), poses)
    robo.axial = lambda arm, *args, **kwargs: axial(robo.reach(arm), *args, **kwargs)
