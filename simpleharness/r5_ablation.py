"""Nested R5 tool sets with a common model, native capabilities and camera input."""
import os


STAGES = tuple('ABCDEFGHI')
LINKS = STAGES[1:]
COORD = STAGES[2:]
TRACK = STAGES[4:]
CONSTRAINT = STAGES[5:]
TURN = STAGES[6:]
POSTURE = STAGES[7:]


def stage():
    value = os.environ.get('R5_STAGE', '')
    if value and value not in STAGES:
        raise ValueError('R5_STAGE must be A, B, C, D, E, F, G, H or I')
    if value and any(os.environ.get('R5_'+flag)=='1'
                     for flag in ('PRECISION','CONTACT','JOINT','DUAL','GRIP','COORD')):
        raise ValueError('Choose one R5_STAGE without other feature switches')
    return value


def modules(level):
    result = ['geometry','heightmap']
    if level != 'A':
        result += ['r5_kinematics','r5_links']
    if level in COORD:
        result += ['r5_motion','r5_dual','r5_coord','r5_workspace']
    if level == 'D':
        result.append('r5_sweep')
    if level in CONSTRAINT:
        result.append('r5_constraint')
    if level in TURN:
        result.append('r5_turn')
    if level in POSTURE:
        result.extend(['r5_sweep','r5_posture','r5_pinch'])
    if level=='I':
        result.append('r5_regrasp')
    return result


def bindings(level, path):
    import json
    if level == 'A':
        return 'def install(robo):\n    pass\n'
    body = json.loads((path/'r5_body.json').read_text())
    program = f"""def install(robo):
    from r5_links import bind_links
    body = {body!r}
    bind_links(robo, body)
"""
    if level in COORD:
        geometry = json.loads((path/'r5_hand.json').read_text())
        program += f"""    from r5_motion import bind_general
    from r5_dual import bind_dual
    from r5_coord import bind_coord
    from r5_workspace import bind_workspace
    geometry = {geometry!r}
    bind_general(robo,geometry)
    bind_dual(robo,geometry)
    bind_coord(robo,geometry)
    bind_workspace(robo)
"""
    if level in POSTURE:
        program += '''    from r5_posture import Posture
    from r5_pinch import bind_pinch
    bind_pinch(robo)
    geometry['body'] = body
    robo.posture = lambda *a,**kw: Posture(body,geometry,robo.state()).check(*a,**kw)
'''
    if level=='D':
        program += '    from r5_sweep import bind_sweep\n    bind_sweep(robo,body,geometry)\n'
    if level in TRACK:
        program += '''    robo.track_edges = lambda bounds, levels, short_side, band=.006: request('track_edges',bounds,levels,short_side,band)
    robo.track_grasp = lambda arm, feature_xyz, radius=.008, recess=.010: request('track_grasp',arm,feature_xyz,radius,recess)
    robo.stop_tracking = lambda: request('stop_tracking')
'''
    if level in CONSTRAINT:
        program += "    from r5_constraint import bind_constraint\n    bind_constraint(robo,geometry,lambda item: request('constraint_event',item))\n"
    if level in TURN:
        program += "    from r5_turn import bind_turn\n    bind_turn(robo,geometry,lambda item: request('constraint_event',item))\n"
    if level=='I':
        program += "    from r5_regrasp import bind_regrasp\n    bind_regrasp(robo)\n"
    return program


def guide(level, base):
    text = base.format(sync_tool=(
        'robo.sync((left_xyz,left_quat),(right_xyz,right_quat)) moves both arms only '
        'when sync_available in the packet is true.')) + """
The state also includes joints_rad per arm. A pose is (xyz,quat_wxyz) in world
metres. TCP local +X points forward, jaws close along Y. Tips extend about
18 mm beyond TCP. t.command_s and t.remaining_s are wall seconds.
End every Python reply with # END_CELL on its own line. FINISH still stops.
"""
    if level!='A':
        from .r5_links import GUIDE
        text += GUIDE
    if level in COORD:
        from .r5_workspace import GUIDE
        text += GUIDE
    if level=='D':
        from .r5_sweep import GUIDE
        text += GUIDE
    if level in TRACK:
        from .r5_objects import GUIDE
        text += GUIDE
    if level in CONSTRAINT:
        from .r5_constraint import GUIDE
        text += GUIDE
    if level in TURN:
        from .r5_turn import GUIDE
        text += GUIDE
    if level in POSTURE:
        from .r5_posture import GUIDE
        from .r5_pinch import GUIDE as pinch_guide
        text += GUIDE + pinch_guide
    if level=='I':
        from .r5_regrasp import GUIDE
        text += GUIDE
    return text
