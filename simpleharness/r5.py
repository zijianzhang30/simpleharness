"""R5 adapter for SimpleHarness Cells. All simulation calls stay on the native host."""
import base64
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import select
import subprocess
from time import perf_counter

import numpy as np

from . import r5_ablation

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-6.2-sol"
BASE_PROMPT = """Control the simulated R5 robot to complete the instruction. Reply ONLY with one
plain Python Cell per turn, no markdown, or FINISH to stop. The simulator scores.
Variables persist. np, math, robo, memory (list of transitions) are ready. Print useful
results. Work from camera evidence and measured state only. Up to 40 Cells, 60 motion
decisions, 900 seconds. Combine compatible operations in a Cell, check t.ok before a
dependent move. Observe after contact. Never assume a grasp from TCP arrival.
robo.state() returns a dict: tcp[arm] has xyz and quat_wxyz, opening[arm] is normalized.
robo.move(arm, xyz, quat=None) plans an absolute TCP pose in world metres; keep current
orientation if omitted. Quaternion order WXYZ. robo.gripper(arm, opening) uses 0 closed,
1 open. Both return t with .ok (measured arrival), .status, .steps_used, .message.
A blocked closure can mean contact. Check opening and images. Replan from actual pose.
{sync_tool}
Each turn supplies current images in camera order. f=robo.observe('overview') takes a
fresh native RGB-D frame. f.rgb uint8 HxWx3, f.depth metres, f.pixel_to_3d(row,col)
returns surface XYZ in world metres. f.xyz() returns a dense HxWx3 array (NaN if unseen).
f.heightmap((x,y),n=41,cell_m=.01) gives visible max Z with .z and .xy(row,col).
f.calibration.project(xyz) returns row,col,depth. Pixels zero-based, top left.
Auto views are resized. Use native dimensions in the packet for pixel queries.
Actions and observations persist across Cells. Use short guarded segments, check the
object effect and correct errors. Stay within the remaining budget. No external tools."""


PROMPT = BASE_PROMPT.format(sync_tool="Only for L3-03, robo.sync((left_xyz,left_quat),(right_xyz,right_quat)) moves both arms.")
GENERAL = BASE_PROMPT.format(sync_tool=(
    'robo.sync((left_xyz,left_quat),(right_xyz,right_quat)) moves both arms only '
    'when sync_available in the packet is true.')) + """
TCP local +X is forward, jaws close along local Y. Tips extend about 18 mm
along +X. robo.axes(quat) gives world axes as columns. robo.orient(forward,
closing) gives a WXYZ quaternion. A pose is (xyz,quat) in world coordinates.
r=robo.reach(arm) snapshots pos, r (rotation matrix) and joints. r.check(xyz,
quat=None) gives IK joints or None. r.arc(center,axis,deg,rise=0.,spin=True)
returns a pose after rotating around a world line and translating along it.
robo.route(arm,poses) checks endpoints and estimates travel from joint changes.
robo.preview(left=None,right=None,obstacles=None,margin=.003) checks one or
two proposed poses together. Omitted hands stay put. Returns passed, reachable
by proposed arm, hand_gap_m and observed_gap_m. Optional obstacles are Nx3
world points you select from depth, excluding hands and intended contact.
Observed gaps are capped at margin. Empty mapping means no surface check.
Uses current openings. Checks exclude swept paths, full arms, payloads and
unseen surfaces. Previews never move anything.
robo.transform(points,source_pose,destination_pose) maps world points moving
rigidly with a frame. robo.support(points,frame,tolerance=.003) counts distinct
rays where proposed Nx3 world points agree with measured depth (matched) or
are in front of it (cleared). Occlusion and missing depth are inconclusive.
t.grip gives opening and gap signals after a full closure. A steady opening
does not prove a hold. t.command_s and t.remaining_s are wall seconds.
End every Python reply with # END_CELL on its own line. FINISH still stops.
"""


DUAL_REFERENCE = """
Bimanual API. p=robo.pair() snapshots p.left and p.right as world poses.
Refresh p after motion. p.check(left=None,right=None,obstacles=None,margin=.003)
is robo.preview on this snapshot, efficient for comparing candidates. Results
allow ['passed'] or .passed. p.relative(left=None,right=None) returns the left
pose in right coordinates. p.arc(center,axis,deg,shift=(0,0,0),spin=True,
left=None,right=None) transforms both supplied poses or current TCPs about
a shared world line then shifts in world metres. spin=False keeps wrist
orientations fixed. p.coupled(arm,target,other=None) applies the change from
that arm's measured pose to target also to the other arm's pose (or supplied
world pose). Both return (left_pose,right_pose). These are geometric previews.
robo.dual(left=None,right=None) executes one checked move or, for two targets,
one native sync only when sync_available. Otherwise choose one hand at a time.
All move, sync and dual calls check endpoint IK and 3 mm inter-hand clearance
again on fresh state. t.status=='precheck_failed' means no action sent. Read
t.precheck['reasons'] and t.precheck['hand_gap_m']. Change the arrangement
before retrying. After dispatch t.pair_error gives relative TCP error as a
dict with m and deg. Check object motion separately, especially after contact.
"""


COORD_REFERENCE = """
robo.matches(left,right,first=None,shift=(0,0,0),openings=None,margin=.003,limit=8)
compares LISTS of possible left and right grasp poses before committing either
hand (up to 16384 combinations). Give poses in the current scene. With first
'left' or 'right' also check that hand alone against the parked hand, then
translate BOTH proposed contacts by shift (world XYZ metres) to preview future
access after carrying. openings optionally maps arm to predicted normalized
jaw opening at the joint configuration. The result has .count feasible pairs,
.left_counts and .right_counts giving partner counts per input, .eligible
counts before pairing, and .options ranked by first-arm partner count, gap
(capped at 20 mm), then joint travel. Each option has input indices .i and .j
and shifted .left and .right poses. Only endpoint IK and hand gap are tested.
Try alternate contact positions and directions if partner counts vanish.
Recheck from actual observations after moving. Nothing here executes a move.
robo.regions(groups,previous=None) takes a dict mapping names to visible Nx3
world points you select. Use separate groups for parts that may slip. On the
next observation select each group anew with the same names, pass the last
result as previous. Each result[name] has .n occupied XY cells, .center and
.delta in metres, .yaw_deg from visible perpendicular edges in the XY plane,
.dyaw_deg since previous. None means insufficient evidence. Angles repeat
every 90 degrees, so use intervals under 45 degrees. Occlusion, round shapes
and changed masks can mislead. Verify both arms' effects on all relevant parts.
"""


CONTACT = """
R5 precision tools. TCP local +X points forward, fingers close on local Y, tips extend
about 18 mm beyond TCP along +X. robo.orient(forward,closing) returns WXYZ from two
world direction vectors. robo.axes(quat) returns a 3x3 matrix with axes in columns.
r=robo.reach(arm) snapshots the current arm. r.pos, r.r, r.base, r.joints are arrays.
r.check(xyz,quat=None) returns preview joints or None. Test with 'is None'. Use
r.candidates(xyz,forward,closing,cone=30,limit=4) for a ranked list of feasible WXYZ
with approach tilts within cone degrees and either jaw sign. Preview checks endpoint
joint limits only. Native planner may still reject for collision or path. Change
approach direction, staging point or object presentation after repeated failures.
r.arc(center_xyz,axis,deg,rise=0.,spin=True) returns (xyz,quat) for a rotation about
a world line with axial translation rise in m. Re-snapshot after moving. Use
robo.move(arm,*target) to execute. robo.rectangle(masked_xyz) fits a single flat
patch from Nx3 points selected by you, returns center_xy, full_xy_lengths (long first),
long_axis_angle_deg modulo 180. Re-measure after each contact. End with valid Python.
"""
GUIDANCE = {
    'L3-02': """Grasp the bare shaft near its tail with right to leave space for left.
Lift and present it with room between wrists, aim its free threaded end toward
left base. Re-localize from depth. Approach nut along shaft toward tail with left +X
for wrist roll. Preview pregrasp and contact together, match jaws to flats. Confirm
both holds before short counterclockwise turns about the shaft with outward feed.
""",
    'L3-03': """For L3-03 only, robo.pair(center_xy,deg,shift=(0.,0.)) executes a sync
short arc of both TCPs about world Z with fixed wrist orientations plus xy translation.
It checks both endpoint IKs first. Measure stack footprint in a top surface Z slice.
Use closed fingertips on opposite sides near diagonally opposite corners, low enough
to push the lower book too, apply a couple in one rotation direction. Use short arcs,
then reposition around the next corners before wrists cross or reach limits. Track
actual unwrapped object angle, not TCP travel. Reserve time to translate into target.
"""
}


PRECISION = """
For a shaft held rigidly in right, robo.present(grip_xyz,grip_quat,nut_xyz,axis,
closing,turn_deg=15.,pre=.055,inset=.010,rise=0.) previews moving right to a NEW
pose. Supply the CURRENT observed world nut center, outward shaft axis and jaw
direction normal to a flat. It predicts the new nut pose and checks joint bounds
for right and three left endpoints across hex jaw rolls. No motion. Returns list
of plans sorted by cost or [] if none. Each plan has 'right','pre','contact',
'turn' as (xyz,quat) and 'margin' in radians. After moving right, robo.reanchor(plan)
returns corrected left 'pre','contact','turn' from actual right. Re-observe for slip
before left approach. Check each motion and both holds. Previews cannot guarantee
paths. Keep each Cell short and syntactically complete.
"""


TOOL_REFERENCE = """
Geometry previews use the current measured state. None executes a motion.
robo.route(arm,poses) accepts a list of (xyz,quat) and returns feasible, legs
(max joint change per leg in radians), travel (sum), margin or failed index.
Prefer short routes that leave joint and time margin for the next operation.
robo.axial(arm,center,axis,closing,deg=15.,rise=0.,clearance=.04,recess=.012,
symmetry=2) returns reachable coaxial pinch options sorted by travel and margin.
Axis points out towards the approaching arm. Closing is a jaw direction normal
to a flat. Symmetry counts equivalent rolls per revolution. Recess is distance
from TCP to object along finger direction. Each plan gives pre, contact, turn
as (xyz,quat), plus legs, travel, margin. Empty list if no preview.
robo.shaft_grasps(masked_xyz,axis,arm='right') fits a near-horizontal cylinder
from an Nx3 bare surface patch, returns center, radius, error and options with
above, pinch, lift pose tuples. The supplied axis is a world direction.
robo.presentations(center,axis,closing,turn_deg=15.,rise=0.) previews alternative
right poses for a rigidly held object with an axial feature at the given current
world center. Plans have right, pre, contact, turn pose tuples (latter three
for left), predicted feature center under 'nut', predicted axis and margin.
robo.reanchor(plan) updates left poses from right TCP feedback assuming no slip.
robo.push_options(center_xy,lengths,angle,tip_z,deg,shift=(0.,0.)) previews
paired poses for a planar rectangle. Keys: above, outside, start, end, exit.
robo.layers(xyz,center_xy,radius,top_z,lower_z) measures two visible areas in m².
t.command_s is the last command wall time. t.remaining_s is the remaining
policy time. Use measured motion costs to budget later operations.
"""


HAND_REFERENCE = """
R5 wrist cameras protrude along local +Z. For coordinated work use the geometry
tools to keep the other hand's workspace free. In robo.shaft_grasps the signed
axis points toward the end to keep accessible. Options compare both finger
orders and rank unobstructed ones first. mount_extent_m is the corresponding
furthest mount projection along that axis from the grasp. Smaller is better.
Select a bare patch with a wide visible arc. Outliers are filtered. Narrow or
inconsistent sections may raise ValueError. Re-select the patch if needed.
robo.axial and robo.presentations filter both hand assemblies (mounts, fingers,
palms) at pre/contact/turn with current gaps. clearance_m is the minimum estimate.
robo.clearance(arm,xyz,quat) returns inter-hand clearance in metres at an endpoint,
nonpositive means predicted overlap. These checks ignore scene obstacles.
Near a support surface use robo.approaches(arm,center,axis,closing,obstacles,
deg=15.,rise=0.,clearance=.03,recess=.010,symmetry=2,limit=6) before moving.
It samples angled as well as straight approaches with the requested jaw alignment.
Pass Nx3 world points measured from depth on surrounding obstacles (such as
surfaces below the target), excluding the workpiece and hands. Same result
keys as axial plus tilt in degrees. It checks the current hand opening at all
three poses. For pinch only set deg=0. No preview covers full arms or paths.
An object may pivot in the holding jaws during the OTHER arm's motion even
when the gap is steady. For an elongated held object save
track=robo.watch(holder_arm,center,robo.observe(),points=None,radius=.011,recess=.010)
before motion. Center is a feature xyz in world metres. Points are an optional
Nx3 patch of the held object, otherwise sampled in a tube of given radius
from pinch toward feature. After motion use v=track(robo.observe()) to check
alignment before contact. If v['visual']=='supported', v['center'] and
v['rotation'] estimate the new center and world rotation since capture.
Unknown means re-observe. Verify using images. Does not detect translation
within the jaws, object identity or a successful grasp.
After repeated nearby rejections (t.rejection_context if present), stop the loop
and change the arrangement. Re-measure after motion. Long motions may take
minutes. Reserve time for contact, and end each reply immediately at # END_CELL.
"""


def cell_source(text):
    """Honor an explicit top-level delimiter. Never guess or retry broken code."""
    import tokenize
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and tok.start[1]==0 and tok.string.rstrip()=='# END_CELL':
                return ''.join(text.splitlines(keepends=True)[:tok.start[0]])
    except (tokenize.TokenError, IndentationError):
        pass
    return text


def public(obj):
    return {k: v for k, v in asdict(obj).items() if k not in ('terminated', 'truncated', 'ok', 'task')}


def dispatch(robot, name, args):
    if name == 'state':
        return public(robot.state())
    if name=='camera_meta' and args==['overview'] and os.environ.get('R5_OVERVIEW'):
        from .r5_calibration import fitted_meta
        return fitted_meta(os.environ['R5_OVERVIEW'],robot.depth('overview').shape)
    if name in ('image', 'depth', 'camera_meta'):
        return getattr(robot, name)(*args)
    if name == 'move':
        arm, xyz, quat = args
        result = robot.move_to(xyz, arm, quat)
    elif name == 'gripper':
        result = robot.gripper(*args)
    elif name == 'sync':
        result = robot.move_synchronized(*args)
    else:
        raise ValueError('Unknown call')
    return dict(public(result), ok=result.reached)


def pictures(robot, cameras):
    from PIL import Image
    data, sizes = [], {}
    for name in cameras:
        image = Image.fromarray(robot.image(name))
        sizes[name] = [image.height, image.width]
        image.thumbnail((896, 672) if name == 'overview' else (512, 384))
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=90)
        data.append(base64.b64encode(buf.getvalue()).decode())
    return sizes, data


def coord_mode():
    return r5_ablation.stage() in r5_ablation.COORD or os.environ.get('R5_COORD') == '1'


def dual_mode():
    return coord_mode() or os.environ.get('R5_DUAL') == '1'


def general_mode():
    enabled = bool(r5_ablation.stage()) or os.environ.get('R5_GENERAL') == '1' or dual_mode()
    if enabled and any(os.environ.get(name) == '1' for name in
                       ('R5_CONTACT', 'R5_PRECISION', 'R5_JOINT')):
        raise ValueError('R5_GENERAL cannot be combined with legacy strategy tools')
    return enabled


def worker_modules():
    if r5_ablation.stage():
        return r5_ablation.modules(r5_ablation.stage())
    modules = ['geometry', 'heightmap']
    if general_mode():
        modules.extend(['r5_kinematics', 'r5_motion'])
        if dual_mode():
            modules.append('r5_dual')
        if coord_mode():
            modules.append('r5_coord')
        return modules
    precision = os.environ.get('R5_PRECISION') == '1'
    feedback = os.environ.get('R5_GRIP') == '1'
    zero = os.environ.get('R5_ZERO_SHOT') == '1'
    joint = zero and os.environ.get('R5_JOINT') == '1'
    if os.environ.get('R5_CONTACT') == '1' or precision or feedback or zero:
        modules.extend(['r5_kinematics', 'r5_motion', 'r5_contact'])
    if feedback or joint:
        modules.append('r5_grip')
    if precision:
        modules.extend(['r5_bimanual', 'r5_layers', 'r5_push', 'r5_shaft'])
    if zero:
        modules.append('r5_route')
    if joint:
        modules.extend(['r5_clearance', 'r5_approach', 'r5_pivot', 'r5_fit'])
    return modules


def worker_program():
    # Ship only selected sources by value. No host filesystem is visible.
    modules = worker_modules()
    program = "import sys, types\n"
    for name in modules:
        source = (ROOT/'simpleharness'/f'{name}.py').read_text()
        program += f"m=sys.modules['{name}']=types.ModuleType('{name}')\nexec({source!r},m.__dict__)\n"
    if r5_ablation.stage():
        program += r5_ablation.bindings(r5_ablation.stage(), ROOT/'simpleharness')
        return program + (ROOT/'tools/llm4robot/worker.py').read_text()
    if general_mode() or 'r5_clearance' in modules:
        geometry = json.loads((ROOT/'simpleharness/r5_hand.json').read_text())
    if general_mode():
        program += f"from r5_motion import bind_general\ndef install(robo):\n    geometry = {geometry!r}\n    bind_general(robo, geometry)\n"
        if dual_mode():
            program += "    from r5_dual import bind_dual\n    bind_dual(robo, geometry)\n"
        if coord_mode():
            program += "    from r5_coord import bind_coord\n    bind_coord(robo, geometry)\n"
    else:
        if 'r5_clearance' in modules:
            program += f"sys.modules['r5_clearance'].geometry = {geometry!r}\n"
        program += (ROOT/'tools/llm4robot/legacy_bindings.py').read_text()
    return program + (ROOT/'tools/llm4robot/worker.py').read_text()


def worker(program=None):
    image = (Path(os.environ['R5_REFERENCE'])/'hexa/worker-image-id.txt').read_text().strip()
    command = ['docker', 'run', '-i', '--rm', '--network=none', '--pull=never', '--read-only',
               '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
               '--pids-limit=24', '--memory=1g', '--cpus=1', '-e', 'OPENBLAS_NUM_THREADS=1']
    if program is None:
        program = worker_program()
    return subprocess.Popen(command + [image, 'python', '-IBu', '-c', program],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)


def send(stream, value):
    raw = memoryview((json.dumps(value, allow_nan=False)+'\n').encode())
    while raw:
        raw = raw[stream.write(raw):]


def receive(stream, deadline, limit):
    buf = bytearray()
    while len(buf) <= limit:
        remaining = deadline - perf_counter()
        if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
            raise TimeoutError('Policy deadline')
        block = os.read(stream.fileno(), 65536)
        if not block:
            raise EOFError('Disconnected')
        buf.extend(block)
        if len(buf) > limit:
            raise ValueError('Message too large')
        if buf.endswith(b'\n'):
            return json.loads(buf)
    raise ValueError('Message too large')


def policy_guide(task, precision, zero_shot, joint, contact, monitor):
    if r5_ablation.stage():
        return r5_ablation.guide(r5_ablation.stage(), BASE_PROMPT)
    if general_mode():
        return GENERAL + (DUAL_REFERENCE if dual_mode() else '') + (COORD_REFERENCE if coord_mode() else '')
    guide = PROMPT + (CONTACT if contact else '')
    if zero_shot:
        guide += TOOL_REFERENCE
        if joint:
            guide += HAND_REFERENCE
    elif contact:
        guide += GUIDANCE.get(task, '')
    if precision and not zero_shot and task == 'L3-02':
        guide += PRECISION + '''
For pickup choose a clean surface patch of the bare shaft near the grip, without
nut or support. Fit from native depth f.xyz()[mask] using
h=robo.shaft_grasps(masked_xyz,axis) with approximate shaft axis pointing toward nut.
Returns center, radius, error (median radial residual), options. Each option gives
'above','pinch','lift' poses (xyz,quat) for right. Preview only. Use above then pinch,
close, then try a short vertical lift before a lateral transfer. A blocked closure may
be expected if the measured gap matches the diameter. Inspect any rejection; avoid
releasing a likely hold before considering a short vertical escape.
Use robo.presentations(nut_xyz,axis,closing) after lifting to automatically search
joint poses based on the CURRENT measured grasp. Returns plans as above with extra
predicted 'nut' and 'axis'. Prefer a wide stance, right wrist out toward its own base.
Keep the shaft stabilized. Budget is tight: one physical step can take 4 wall seconds.
Try one direct reachable grasp from above with jaws straddling the bare shaft, then
a short lift. Read depth after lifting as the shaft may swing. Avoid long detours.
'''
    if precision and not zero_shot and task == 'L3-03':
        guide += '''
Use robo.push_options(center_xy,lengths,angle,tip_z,deg,shift=(0.,0.),gap=.014)
to preview a sequence around a measured rectangle. lengths=[long,short], angle is
long axis in degrees. tip_z is actual finger tip height around the lower book's
mid-height, deg a signed push angle (try 20-30). Returns a list of plans or [].
Each has 'above','outside','start','end','exit' pose pairs with fixed wrists.
Move both to above, lower clear of the object with robo.sync(*plan['outside']),
then approach horizontally with sync start. Sync end pushes the stack. Check t.ok
at each stage. Re-measure. If sync above is rejected, stage separately with e.g.
robo.move('left',*plan['above'][0]); change wrist tilt or side after failure.
Repeated short pushes from current contact via robo.pair can save repositioning.
Preview is endpoint IK only. Check both books stay aligned after every push.
robo.layers(f.xyz(),center_xy,radius,top_z,lower_z) returns visible area (m²) of
top and lower planes in a disk. Measure reference at start. If extra visible lower
area exceeds 10% of initial top area, inspect for slip or occlusion and shorten
pushes. Keep fingertips near the lower book side, avoid hitting the top on descent.
Do not assume turning the top alone means the whole stack turned.
'''
    if precision:
        guide += '''
Finish each valid Python reply with # END_CELL on a line of its own. Text following
this delimiter is ignored. Avoid long code and repeated filler. FINISH still stops.
'''
    if monitor:
        guide += '''
After each motion t.grip maps monitored arms to normalized opening and signal.
After gripper(arm,0), near_closed suggests an empty pinch, residual_gap possible
contact. A subsequent gap_shrank or gap_grew on EITHER hand means stop the
sequence and inspect for slip. similar_gap alone cannot verify a hold. Check
object motion from depth before transfer. A nonzero gripper command resets
tracking on that arm. Uncertain or missing evidence requires observation.
Before a short test lift save s=robo.state() and an Nx3 visible object patch P
away from fingers. After the lift t, call robo.follow(P,s,robo.observe(),t,arm='right').
Inspect visual (followed, stationary, possible_pivot or unknown), signal and consistent.
A possible_pivot suggests swing around the fingers. Re-measure the axis. Only
consistent=True supports a rigid carry. Otherwise re-observe before proceeding.
Occlusion and object rotation in the grasp can make this test inconclusive.
'''
    return guide


def policy_turns():
    turns = int(os.environ.get('R5_POLICY_TURNS', '40'))
    if turns < 1:
        raise ValueError('R5_POLICY_TURNS must be positive')
    return turns


def run_policy(args, toolkit, backend, workspace, prompt, images, deadline):
    assert args.model == MODEL and args.reasoning == 'high' and args.max_decisions in (60, 120)
    start = perf_counter()
    budget = int(os.environ.get('R5_POLICY_SECONDS','900'))
    max_turns = policy_turns()
    if not 1 <= budget <= 4800:
        raise ValueError('Invalid R5_POLICY_SECONDS')
    end = min(deadline - 15, start + budget)
    robot = toolkit.robo
    cameras = list(backend.cameras)
    recent, output, turns = [], '', 0
    precision = os.environ.get('R5_PRECISION') == '1'
    level = r5_ablation.stage()
    general = general_mode()
    dual = dual_mode()
    sync_available = args.task == 'L3-03'
    if dual:
        from .r5_dual import prepare, residual
        geometry = json.loads((ROOT/'simpleharness/r5_hand.json').read_text())
    if level in r5_ablation.LINKS:
        from .r5_links import describe_links
        body = json.loads((ROOT/'simpleharness/r5_body.json').read_text())
    if level in r5_ablation.POSTURE:
        geometry['body'] = body
    if level in r5_ablation.COORD:
        from .r5_workspace import shared_summary
    if level=='D':
        from .r5_sweep import preview_path, feedback
    zero_shot = general or os.environ.get('R5_ZERO_SHOT') == '1'
    joint = zero_shot and os.environ.get('R5_JOINT') == '1'
    if zero_shot and not (precision or general):
        raise ValueError('zero-shot tool profile requires R5_PRECISION=1')
    if zero_shot:
        from .r5_rejections import RejectionHistory, describe
        rejected = RejectionHistory()
    contact = general or precision or os.environ.get('R5_CONTACT') == '1' or os.environ.get('R5_GRIP') == '1'
    monitor = None
    if level=='D' or (not level and (general or os.environ.get('R5_GRIP') == '1')):
        from .r5_grip import GripMonitor
        monitor = GripMonitor()
    if (precision or general) and not os.environ.get('R5_OVERVIEW'):
        raise ValueError('selected profile requires a fitted overview camera')
    tracker = None
    if os.environ.get('R5_OVERVIEW'):
        meta = dispatch(robot, 'camera_meta', ['overview'])
        if level in r5_ablation.TRACK:
            from .r5_objects import Tracker
            tracker = Tracker(meta, lambda: robot.depth('overview'), lambda: public(robot.state()))
    guide = policy_guide(args.task, precision, zero_shot, joint, contact, monitor)
    guide = guide.replace("Up to 40 Cells", f"Up to {max_turns} Cells")
    guide = guide.replace("60 motion", f"{args.max_decisions} motion")
    guide = guide.replace("900 seconds.", f"{budget} seconds.")
    proc = worker()
    stop = 'turn_limit'
    log = (args.output/'cells.jsonl').open('x')
    def record(**event):
        print(json.dumps(event), file=log, flush=True)
    def result(reason):
        return dict(status='finished', runtime='simpleharness', stop_reason=reason,
                    contact=contact, precision=precision, grip_feedback=bool(monitor),
                    zero_shot=zero_shot, task_guidance=bool(not zero_shot and contact and args.task in GUIDANCE),
                    rejection_context=zero_shot, hand_clearance=general or joint, pivot_tracking=joint,
                    object_tracking=bool(tracker), ablation=level, general=general, dual_api=dual, coord_api=coord_mode(), worker_modules=worker_modules(),
                    fitted_overview=bool(os.environ.get("R5_OVERVIEW")),
                    cells=turns, policy_turns=max_turns, max_decisions=args.max_decisions,
                    policy_budget_s=budget, policy_s=perf_counter()-start)
    try:
        send(proc.stdin, 'print("ready")')
        if receive(proc.stdout, min(end, perf_counter()+25), 4096) != dict(op='done', output='ready\n'):
            raise RuntimeError('Isolated Cell worker unavailable')
        with os.fdopen(4,'rb',0) as src, os.fdopen(5,'wb',0) as dst:
            for turn in range(max_turns):
                if backend.episode_over():
                    return result('native_end')
                sizes, data = pictures(robot, cameras)
                packet = dict(state=dict(public(robot.state()), max_decisions=args.max_decisions),
                              transitions=recent[-5:], output=output,
                              camera_order=cameras, native_hw=sizes, turns_left=max_turns-turn,
                              seconds_left=round(end-perf_counter(),2))
                if general:
                    # The native backend restricts synchronous dispatch to one task.
                    packet['sync_available'] = sync_available
                if turn == 0:
                    if not general:
                        packet['task'] = args.task
                    packet['instruction'] = backend.instruction
                if level in r5_ablation.LINKS:
                    packet['robot_geometry'] = describe_links(body,packet['state'])
                if level in r5_ablation.COORD:
                    packet['shared_workspace'] = shared_summary(packet['state'])
                if tracker:
                    packet['tracking'] = tracker.latest
                if level in r5_ablation.CONSTRAINT:
                    from .r5_constraint import hint
                    advice = hint(packet['state'])
                    if advice and level in r5_ablation.TURN:
                        advice = ('Both jaws partly closed. Check actual contact. For relative rotation, '
                                  'preview robo.turn before executing. Reobserve after each stroke.')
                    if advice:
                        packet['motion_advice'] = advice
                record(observation=packet)
                send(dst, dict(packet=packet, images=data, model=args.model, prompt=guide if not turn else ''))
                response = receive(src, end, 100000)
                code = response['code'].strip()
                if code == 'FINISH':
                    return result('finish')
                if code.startswith('```') and code.endswith('```'):
                    code = '\n'.join(code.splitlines()[1:-1])
                if precision or general:
                    code = cell_source(code)
                turns += 1
                (workspace/f'cell_{turns:03}.py').write_text(code)
                send(proc.stdin, code)
                while True:
                    req = receive(proc.stdout, end, 100000)
                    op = req['op']
                    if op == 'done':
                        output = req['output'][-4000:]
                        break
                    try:
                        sent = perf_counter()
                        if tracker and op in ('track_edges', 'track_grasp', 'stop_tracking'):
                            value = tracker.register(op, req['args'])
                            record(cell=turns, tracking_setup=dict(op=op, args=req['args'], result=value))
                            send(proc.stdin, dict(value=value))
                            continue
                        if level in r5_ablation.CONSTRAINT and op=='constraint_event':
                            record(cell=turns, constraint_event=req['args'][0])
                            send(proc.stdin, dict(value=True))
                            continue
                        checked = dual and op in ('move','sync')
                        if checked:
                            before = public(robot.state())
                            targets, info = prepare(geometry, before, op,
                                                    req['args'], sync_available)
                            if level=='D' and info['passed']:
                                info['path'] = preview_path(body,geometry,before,targets,op,req['args'])
                            record(cell=turns, precheck=dict(op=op, args=req['args'], **info))
                            if not info['passed']:
                                # No native action, no simulated step and no synthetic contact.
                                value = dict(status='precheck_failed', ok=False, reached=False,
                                             precheck=info, pair_error=None, steps_used=0, grip={},
                                             message='No action sent. '+', '.join(info['reasons']),
                                             command_s=round(perf_counter()-sent,3),
                                             remaining_s=round(max(0.,end-perf_counter()),3))
                                if tracker:
                                    value['tracking'] = tracker.latest
                                recent.append(dict(op=op,args=req['args'],**value))
                                send(proc.stdin,dict(value=value))
                                continue
                            if op == 'sync':
                                req['args'] = [[p.tolist(),q.tolist()] for p,q in targets]
                        value = dispatch(robot, op, req['args'])
                        if op == 'state':
                            value['max_decisions'] = args.max_decisions
                        if checked:
                            value.update(precheck=info, pair_error=residual(targets,public(robot.state())))
                        if isinstance(value, np.ndarray):
                            reply = dict(array=base64.b64encode(value.tobytes()).decode(),
                                         shape=value.shape, dtype=str(value.dtype))
                        else:
                            reply = dict(value=value)
                        if op in ('move', 'gripper', 'sync'):
                            if tracker:
                                value['tracking'] = tracker.after(op, req['args'], value)
                            if zero_shot:
                                value['command_s'] = round(perf_counter()-sent, 3)
                                value['remaining_s'] = round(max(0., end-perf_counter()), 3)
                                group = rejected.observe(op, req['args'], value)
                                if group:
                                    value['rejection_context'] = group
                                    value['message'] += describe(group)
                            if monitor:
                                measured = robot.state()
                                value['grip_step'] = measured.step
                                value['grip'] = monitor.update(op, req['args'], value['status'],
                                                               measured.opening)
                            if level=='D':
                                value['feedback'] = feedback(value)
                            event = dict(op=op, args=req['args'], **value)
                            record(cell=turns, transition=event)
                            recent.append({k:v for k,v in event.items() if k not in (('arrival_by_arm',) if contact else ('arrival_by_arm','message'))})
                    except Exception as exc:
                        if backend.episode_over():
                            return result('native_end')
                        reply = dict(error=str(exc)[:300])
                        record(cell=turns, op=op, **reply)
                    if backend.episode_over():
                        return result('native_end')
                    send(proc.stdin, reply)
    except TimeoutError:
        stop = 'time_limit'
    finally:
        log.close()
        proc.stdin.close()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
    return result(stop)
