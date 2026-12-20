import copy
import os
import unittest
from unittest.mock import patch

import numpy as np

from simpleharness.r5_kinematics import rotation, quaternion
from simpleharness.r5_nut_start import configured, one_turn_layout, start_profile


class NutStartTests(unittest.TestCase):
    def setUp(self):
        root = '/World/L2/anchor_assembly'
        self.layout = dict(task_id='L3-02', name='test', sha256='archive', base_runtime_sha256='base',
                           operations=[dict(roots=[root], translation_world_m=[.012,-.004,0.],
                                            pivot_world_m=[.1,.2,.3], yaw_deg=37.)])
        r = rotation([1.,.4,-.3],1.2)
        self.axis = r[:,2]
        p = np.array([.2,.4,.8])
        self.scene = dict(runtime_sha256='base',tracked={
            'anchor':dict(path=root+'/AnchorBody',pose=[*p,*quaternion(r)]),
            'nut':dict(path=root+'/Nut',pose=[*p+.1095*self.axis,*quaternion(r)])})

    def test_pitch_shift_in_measured_frame(self):
        old = copy.deepcopy(self.layout)
        new = one_turn_layout(self.layout,self.scene)
        self.assertEqual(self.layout, old)
        self.assertNotEqual(new['sha256'],old['sha256'])
        self.assertEqual(new,one_turn_layout(self.layout,self.scene))
        body,nut = new['operations']
        self.assertEqual(body['translation_world_m'],old['operations'][0]['translation_world_m'])
        self.assertEqual(nut['yaw_deg'],body['yaw_deg'])
        self.assertNotEqual(nut['roots'],body['roots'])
        np.testing.assert_allclose(np.subtract(nut['translation_world_m'],body['translation_world_m']),
                                   .009*self.axis,atol=1e-10)
        start = new['nut_start']
        self.assertAlmostEqual(start['shaft_tip_m']-start['initial_bottom_m'],start['pitch_m'])

    def test_original_profiles_and_other_tasks(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(start_profile('L3-02'),'one_turn')
            self.assertEqual(start_profile('L3-03'),'original')
            with patch.dict(os.environ,R5_CONTACT_PROFILE='stock'):
                self.assertEqual(start_profile('L3-02'),'original')
            with patch.dict(os.environ,R5_NUT_START='original'),configured('L3-02',None) as setup:
                self.assertIs(setup(self.layout,None),self.layout)
            with patch.dict(os.environ,R5_NUT_START='bad'),self.assertRaises(ValueError):
                start_profile('L3-02')

    def test_refuse_incompatible_reset(self):
        for layout in [dict(self.layout,task_id='L3-03'),dict(self.layout,operations=[]),
                       dict(self.layout,base_runtime_sha256='other')]:
            with self.assertRaises(ValueError):
                one_turn_layout(layout,self.scene)
        self.scene['tracked']['nut']['pose'][0]+=.005
        with self.assertRaises(ValueError):
            one_turn_layout(self.layout,self.scene)

    def test_setup_lifetime_and_reported_depth(self):
        import sys
        from types import SimpleNamespace
        from dataclasses import make_dataclass
        config = make_dataclass('Config',[('raw',dict)])
        spec = make_dataclass('Spec',[('parameters',dict)])
        old = self.layout
        raw = dict(id='L3-02',initial_layout='test')
        original = lambda task:old
        layouts = SimpleNamespace(layout=original)
        def scene_record(task):
            scene = copy.deepcopy(self.scene)
            shift = layouts.layout(task)['nut_start']['shift_world_m']
            pose = scene['tracked']['nut']['pose']
            pose[:3] = np.add(pose[:3],shift).tolist()
            return scene
        layouts.scene_record = scene_record
        prior = lambda value,task:value
        video = SimpleNamespace(apply_delivery=prior)
        stub = {'robot_tasks.tasks.bench':SimpleNamespace(video_reference=video)}
        template = spec(dict(shaft_tip_z=.120, thread_pitch_m=.0015,initial_nut_bottom_z=.1095))
        with patch.dict(os.environ,{},clear=True),patch.dict(sys.modules,stub):
            with configured('L3-02',layouts) as setup:
                new = setup(config(dict(task=raw)),self.scene).raw['task']
                self.assertIs(layouts.layout(raw),old)
                self.assertEqual(layouts.layout(new)['name'],'test_one_turn')
                self.assertIs(video.apply_delivery(template,raw),template)
                self.assertEqual(video.apply_delivery(template,new).parameters['initial_nut_bottom_z'],.1185)
                template.parameters['thread_pitch_m']=.002
                with self.assertRaises(ValueError):
                    video.apply_delivery(template,new)
        self.assertIs(layouts.layout,original)
        self.assertIs(video.apply_delivery,prior)
