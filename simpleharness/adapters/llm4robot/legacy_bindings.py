"""Optional bindings for earlier R5 experiments. Omitted from general workers."""
import sys


def install(robo):
    if 'r5_contact' in sys.modules:
        from r5_contact import bind_contact
        bind_contact(robo)
    if 'r5_route' in sys.modules:
        from r5_route import bind_route
        bind_route(robo)
    if 'r5_grip' in sys.modules:
        from r5_grip import follow
        def check_follow(points, before, frame, t, **kw):
            if t.grip_step != frame.step:
                raise ValueError('the action and the observation must refer to the same step')
            return follow(points, before, robo.state(), frame, t.grip, **kw)
        robo.follow = check_follow
    if 'r5_bimanual' in sys.modules:
        from r5_bimanual import bind_precision
        bind_precision(robo)
        from r5_layers import visible_layers
        robo.layers = visible_layers
        from r5_shaft import shaft_grasps
        robo.shaft_grasps = lambda *a, **kw: shaft_grasps(robo.state(), *a, **kw)
        from r5_push import push_options
        robo.push_options = lambda *a, **kw: push_options(robo.state(), *a, **kw)
    if 'r5_clearance' in sys.modules:
        from r5_clearance import bind_clearance, geometry
        bind_clearance(robo, geometry)
        from r5_fit import inliers
        from r5_clearance import clear_grasps
        def grasp_options(masked_xyz, axis, arm='right'):
            patch = inliers(masked_xyz, axis)
            return clear_grasps(geometry, robo.state(), patch, axis, arm)
        robo.shaft_grasps = grasp_options
        from r5_pivot import watch
        robo.watch = lambda *a, **kw: watch(robo.state, *a, **kw)
        from r5_approach import approaches
        robo.approaches = lambda *a, **kw: approaches(geometry, robo.state(), *a, **kw)
