"""Offline integration against recorded or synthetic proprioception. No simulation."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness.calibrated_views import View
from simpleharness.real_observations import RealObservations
from simpleharness.rgb import bind_rgb
from tools.aligned import libero, llm4robot
from tools.aligned.episode import loop,core_digest,run
from test_aligned import camera, Source, Stub, fixed_script

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Reading:
    tcp: dict
    joints_rad: dict
    opening: dict
    time_s: float=0.
    step: int=0
    decisions: int=0


@dataclass
class Receipt:
    status: str='completed'
    reached: bool=True
    steps_used: int=1
    message: str=''


class Robot:
    def __init__(self):
        sample = ROOT/'runs/eval/L3-02_idetach01/cells.jsonl'
        if sample.exists():
            with sample.open() as file:
                self.obs = Reading(**json.loads(next(file))['observation']['state'])
        else:
            self.obs = Reading({a:dict(xyz=[x,1.3,1.],quat_wxyz=[1.,0.,0.,0.])
                                for a,x in [('left',.4),('right',-.1)]},
                               dict.fromkeys(('left','right'),[0.]*6),dict(left=.8,right=.8))

    def state(self):
        return self.obs

    def gripper(self,arm,opening):
        self.obs.opening[arm] = max(.4,opening)
        self.obs.step += 1
        self.obs.decisions += 1
        return Receipt()

    def image(self,name):
        return np.zeros((954,1280,3),np.uint8)

    def depth(self,name):
        return np.ones((954,1280),np.float32)


class Shared(unittest.TestCase):
    def test_profile_guard(self):
        from tools.aligned.audit import check_shared
        h = 'a'*64
        row = dict(benchmark='robotwin',backend='simpleharness-aligned',harness_version='shared-v1',
                   skill=False,depth=False,motion='hexashell-v2',replies=40,budget_s=7200,step_limit=520,step=15,
                   camera_source='simulator',guide_sha256=h,worker_sha256=h,core_sha256=h,adapter_sha256=h)
        self.assertEqual(check_shared([row,row]),['robotwin'])
        self.assertEqual(check_shared([dict(row,task='a'),dict(row,task='b',step_limit=280)]),['robotwin'])
        panda = dict(row,benchmark='libero-pro',motion='panda-native',task=1)
        with self.assertRaisesRegex(ValueError,'control step budgets'):
            check_shared([panda,dict(panda,task=2,step_limit=280)])
        for change in [dict(skill=True),dict(depth=True),dict(adapter_sha256='b'*64),
                       dict(step_limit=None),dict(step_limit=280),dict(step=521),dict(horizon=280),
                       dict(step=None),dict(verdict={}),dict(verdict=dict(step=14,step_limit=520)),
                       dict(backend='simpleharness-x5'),dict(replies=80),dict(core_sha256='c'*64)]:
            with self.assertRaises(ValueError):
                check_shared([row,dict(row,**change)])

    def setUp(self):
        fit = ROOT/'runs/r5-precision-20261218/overview_v2.json'
        if not fit.exists():
            # A clean checkout has no private calibration archive.
            meta = dict(intrinsic_matrix=[[900.,0.,640.],[0.,900.,480.],[0.,0.,1.]],
                        extrinsic_matrix=np.diag([1.,-1.,-1.,1.]).tolist(),distortion=[0.]*5)
            fixture = patch('simpleharness.r5_calibration.fitted_meta',return_value=meta)
            fixture.start()
            self.addCleanup(fixture.stop)
        self.env = patch.dict(os.environ,R5_STAGE='I',
                              R5_OVERVIEW=str(fit))
        self.env.start()
        self.addCleanup(self.env.stop)
        self.robot = Robot()
        self.backend = NS(episode_over=lambda:False,cameras=['overview'])

    def test_r5_feedback_and_sync_boundary(self):
        c = llm4robot.R5(self.robot,self.backend,60,False)
        self.assertEqual(c.state()['grip']['left'],'unknown')
        with self.assertRaisesRegex(ValueError,'unknown'):
            c.dispatch('release',['left',False])
        result = c.dispatch('gripper',['right',0.])
        self.assertEqual(result['grip']['right'],'possible_contact')
        denied = c.dispatch('carry',[[.1,1.3,1.],None,False])
        self.assertIn('sync_unavailable',denied['precheck']['reasons'])
        self.assertEqual(self.robot.obs.decisions,1)
        c.dispatch('release',['left',False])
        self.assertEqual(self.robot.obs.decisions,2)

    def test_r5_grip_loss_blocks_raw_release(self):
        c = llm4robot.R5(self.robot,self.backend,60,False)
        for arm in ('left','right'):
            c.dispatch('gripper',[arm,0.])
        self.robot.obs.opening['left'] = .13
        result = c.dispatch('gripper',['right',0.])
        self.assertEqual(result['stopped'],'left_gap_decreased')
        for op,args in [('release',['right',False]),('gripper',['right',1.])]:
            with self.assertRaises(ValueError):
                c.dispatch(op,args)
        self.assertEqual(self.robot.obs.decisions,3)

    def test_camera_crops_are_one_shot_on_both_dual_arm_workers(self):
        import base64
        import io
        from PIL import Image
        from simpleharness.adapters.robotwin.observations import CAMS, check_image_order
        class ThreeCameras(Source):
            def _read(self):
                q, cmd, gap, images, cameras = super()._read()
                return (q, cmd, gap, dict.fromkeys(CAMS, images['head']),
                        dict.fromkeys(CAMS, cameras['head']))

        for bench, camera_name in [('robotwin','head'),('llm4robot','overview')]:
            names = list(CAMS) if bench == 'robotwin' else ['overview']
            initial_step = self.robot.obs.step if bench=='llm4robot' else 0
            def reply(packet, images, end):
                if packet['turn'] == 1:
                    self.assertIn('robo.look',packet['api'])
                    return f"robo.look({camera_name!r},crop=(2,5,7,13),zoom=3,marks=[(2,5)])"
                self.assertEqual(packet['output'],'')
                self.assertFalse(packet['transitions'])
                if packet['turn'] == 3:
                    self.assertNotIn('look_views',packet)
                    self.assertEqual(len(images),len(names))
                    return 'FINISH'
                self.assertEqual(packet['image_order'],[*names,'look_0'])
                self.assertEqual(packet['look_views'][0]['step'],initial_step)
                if bench=='robotwin':
                    crop=images['look_0']
                    check_image_order(packet,len(images),True)
                    with self.assertRaises(ValueError):
                        check_image_order(dict(packet,image_order=[*CAMS,'look_1']),4,True)
                    for count, shared in ((4,False),(5,True)):
                        with self.assertRaises(ValueError):
                            check_image_order(packet,count,shared)
                else:
                    crop=np.asarray(Image.open(io.BytesIO(base64.b64decode(images[1]))))
                self.assertEqual(crop.shape,(15,24,3))
                np.testing.assert_array_equal(crop[0,0],[255,0,0])
                return 'assert not memory'
            if bench=='robotwin':
                row=run(ThreeCameras(),bench,'inspect',reply,lambda r:None,backend=Stub(),spawn=fixed_script)
            else:
                ctrl=llm4robot.R5(self.robot,self.backend,60,False)
                row=loop(ctrl,bench,'inspect',reply,lambda r:None,llm4robot.program(),
                         llm4robot.EXTRA,3,30,dict(depth=True,look=True),'r5-native',spawn=fixed_script)
            self.assertEqual(row['step'],initial_step)
            self.assertEqual(row['turns'],3)

    def test_r5_worker(self):
        c = llm4robot.R5(self.robot,self.backend,60,False)
        def reply(packet,images,end):
            self.assertFalse(packet['sync_available'])
            if packet['turn']==1:
                self.assertIn('api',packet)
                return """
assert robo.state()['grip']['right']=='unknown'
assert robo.locate('overview',(480,640))['xyz'] is not None
try:
    robo.locate('overview',(-1,0))
except ValueError:
    pass
else:
    raise AssertionError('negative pixel wrapped around the sensor')
assert robo.gripper('left',0.).grip['left']=='possible_contact'
assert robo.release('right').ok
for _ in range(6):
    assert robo.release('right').ok
assert len(memory)==1
print('ready')
"""
            self.assertEqual(packet['output'],'ready\n')
            self.assertEqual(packet['transitions'][0]['op'],'gripper')
            self.assertEqual(len(packet['transitions']),1)
            self.assertEqual(packet['instruction'],'echo')
            return 'FINISH'
        row = loop(c,'llm4robot','echo',reply,lambda row:None,llm4robot.program(),
                   llm4robot.EXTRA,2,30,dict(depth=True),'r5-native',spawn=fixed_script)
        self.assertEqual(row['core_sha256'],core_digest())
        self.assertEqual(row['reason'],'finish')

    def test_dojo_and_twin_share_loop(self):
        for name in ('robotwin','robodojo'):
            src = Source(None if name=='robodojo' else .03)
            def reply(packet,images,end):
                self.assertTrue(packet['capabilities']['sync'])
                self.assertEqual(packet['capabilities']['grip_measured'],name=='robotwin')
                return 'FINISH'
            row = run(src,name,'echo',reply,lambda row:None,backend=Stub(),spawn=fixed_script)
            self.assertEqual(row['core_sha256'],core_digest())
            self.assertFalse(row['skill'])

    def test_libero_toolkit_and_command_direction(self):
        from test_rgb import Host
        kit = Host()
        bind_rgb(kit,dual_rgb=True,control_steps=kit.robo._backend.env_steps)
        def reply(packet,images,end):
            self.assertEqual(list(images),['agentview','wrist'])
            self.assertFalse(packet['capabilities']['sync'])
            self.assertNotIn('object_pose',str(packet))
            if packet['turn']==1:
                return """
assert robo.observe('wrist').rgb.ndim == 3
try:
    robo.move('left',[0,0,1])
except ValueError:
    print('unsupported')
print(robo.gripper('arm',0).grip['arm'])
"""
            self.assertEqual(packet['output'],'unsupported\npossible_contact\n')
            return 'FINISH'
        row = libero.run(kit,'echo',reply,lambda row:None,control_budget=30,
                         turns=2,seconds=30,camera_source='fixture',spawn=fixed_script)
        self.assertEqual(kit.robo.calls,[('jaw',1)])
        self.assertEqual(row['step'],5)
        self.assertEqual(row['core_sha256'],core_digest())

    def test_hardware_read_only_unknown_gap_and_timing(self):
        reader = RealObservations(max_age_s=.1,max_skew_s=.02,empty_m=.005,drop_m=.012)
        self.assertFalse(hasattr(reader,'dispatch'))
        views = dict(head=View(camera(),np.zeros((240,320,3),np.uint8),2.,'fixture'))
        arms = {a:dict(xyz=[x,0,1],quat_wxyz=[1,0,0,0],command=0.)
                for a,x in [('left',-.2),('right',.2)]}
        arms['left']['measured_gap_m'] = .03
        for t in (1.,1.96,2.1):
            with self.assertRaises(ValueError):
                reader.read(arms,views,time_s=t,now_s=2.)
        state,frames = reader.read(arms,views,time_s=2.,now_s=2.)
        crop = frames.look('head',crop=(2,5,7,13),zoom=3,marks=[(2,5)])
        self.assertEqual(crop.shape,(15,24,3))
        np.testing.assert_array_equal(crop[0,0],[255,0,0])
        self.assertFalse(views['head'].rgb.any())
        with self.assertRaises(ValueError):
            frames.look('head', crop=(-2,0,1,1))
        self.assertEqual(state['grip'],dict(left='possible_contact',right='unknown'))
        with self.assertRaises(ValueError):
            reader.read(arms,views,time_s=2.,now_s=2.)
        from dataclasses import replace
        for t in (1.999,2.):
            with self.assertRaises(ValueError):
                reader.read(arms,dict(head=replace(views['head'],time_s=t)),time_s=2.01,now_s=2.01)
        reader.read(arms,dict(head=replace(views['head'],time_s=2.01)),time_s=2.01,now_s=2.01)
